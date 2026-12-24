"""V6 frozen-embedding HWT/HLT MLP experiment (Group CV and LOLO).
Requires existing V3.3/V5 outputs. No held-out labels or held-out edit ratios
are used in training, normalization, or inference. Fixed epochs; no early stopping
on evaluation folds. Outputs are for experiment selection, not a submission.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

LAYERS = (9, 15, 18)
DIM = 1024
VARIANTS = {"binary": (0., 0.), "binary_light": (0., 2.), "paired_light": (0.5, 2.)}
GUARD = 2.0
WEIGHTS = (0.5, 1., 2., 4.)
SEED = 2027


def fixed_base(base):
    labels = base.argmax(1)
    margin = base[:, 2] - base[:, 0]
    gate = (labels != 1) & (np.abs(margin) <= GUARD)
    return labels, margin, gate


def route(labels, margin, gate, correction=0.):
    result = labels.copy()
    new_margin = margin + correction
    result[gate] = np.where(new_margin[gate] > 0., 2, 0)
    return result


def load_features(torch, n, args, device):
    # Per-document L2 normalization: no validation-set statistics.
    # Multiplying by sqrt(DIM) gives the MLP inputs a useful numerical scale.
    result = torch.empty((n, 6 * DIM), dtype=torch.float32, device=device)
    paths = [args.head / f"L{l:02}_mean.npy" for l in LAYERS]
    paths += [args.src / f"tail_L{l:02}.npy" for l in LAYERS]
    for j, path in enumerate(paths):
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.shape != (n, DIM):
            raise ValueError(f"Unexpected feature shape {path}: {a.shape}")
        for lo in range(0, n, 1024):
            hi = min(lo + 1024, n)
            b = torch.from_numpy(np.array(a[lo:hi], dtype=np.float32, copy=True)).to(device)
            if not torch.isfinite(b).all().item():
                raise ValueError(f"Nonfinite embedding {path}")
            b = torch.nn.functional.normalize(b, p=2, dim=1) * (DIM ** 0.5)
            result[lo:hi, j * DIM:(j + 1) * DIM] = b
        print("Loaded", path, flush=True)
    return result


def make_model(torch, dropout):
    nn = torch.nn
    # Residual linear skip permits a linear solution; MLP learns interactions
    # among Head, Tail and different hidden layers.
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(6 * DIM, 1)
            self.mlp = nn.Sequential(
                nn.Linear(6 * DIM, 256), nn.LayerNorm(256), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(256, 64), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(64, 1),
            )

        def forward(self, x):
            return (self.linear(x) + self.mlp(x)).squeeze(-1)

    return Model()


def fit_predict(torch, x, train_groups, valid_groups, edit, variant, args, device, seed):
    F = torch.nn.functional
    pair_coef, extra = VARIANTS[variant]
    torch.manual_seed(seed)
    model = make_model(torch, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tr = torch.as_tensor(train_groups, dtype=torch.long, device=device)
    # Only the training groups' edit ratios are used by the loss.
    w = torch.as_tensor(1. + extra * (edit[train_groups] <= .20),
                        dtype=torch.float32, device=device)
    if not len(tr):
        raise ValueError("Empty training fold")
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr), device=device)
        total = torch.zeros((), device=device)
        for ix in perm.split(args.batch_groups):
            ids = tr[ix]
            # HWT and HLT are always kept together in training minibatches.
            h, r = model(torch.cat((x[3 * ids], x[3 * ids + 2]), dim=0)).chunk(2)
            per = 0.5 * (F.softplus(h) + F.softplus(-r))
            if pair_coef:
                per = per + pair_coef * F.softplus(h - r)
            loss = (w[ix] * per).sum() / w[ix].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.detach() * len(ix)
        schedule.step()
        if not torch.isfinite(total).item():
            raise ValueError("Nonfinite loss")
        if epoch in (0, args.epochs - 1):
            print(f"  epoch {epoch+1}/{args.epochs} train_loss={total.item()/len(tr):.4f}", flush=True)
    model.eval()
    # Independent text predictions at inference, no pair differences.
    rows = (np.asarray(valid_groups)[:, None] * 3 + np.arange(3)).reshape(-1)
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), 2048):
            idx = torch.as_tensor(rows[start:start+2048], device=device)
            logits = model(x[idx])
            # Signed probability: 2*sigmoid(logit)-1 = tanh(logit/2).
            predictions.append(torch.tanh(logits / 2).float().cpu().numpy())
    return rows, np.concatenate(predictions)


def load_v5(args, split, n):
    with np.load(args.v5 / f"specialist_{split}.npz", allow_pickle=False) as z:
        names = list(z["variants"])
        j = names.index("paired_light")
        spec = .65 * z["head"][j] + .35 * z["tail"][j]
    if spec.shape != (n,) or not np.isfinite(spec).all():
        raise ValueError("Invalid V5 OOF scores")
    return 4. * spec


def main(args):
    import torch
    from window_fusion import logits, read_splits

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Activate the CUDA PyTorch venv, or use --device cpu.")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print("GPU:", torch.cuda.get_device_name(device), flush=True)
    else:
        torch.set_num_threads(args.cpu_threads)
        print("CPU mode", flush=True)

    d, a, y, lengths, res, _ = read_splits(args.src, args.train)
    y = np.asarray(y)
    edit = a.edit_R.to_numpy()
    languages = a.language.to_numpy()
    folds = d.fold.to_numpy()[::3]
    n = len(y)
    ng = len(a)
    if n != 3 * ng or not np.array_equal(y, np.tile([0, 1, 2], ng)):
        raise ValueError("Unexpected HWT/LGT/HLT row order")
    if len(folds) != ng or not np.isfinite(edit).all():
        raise ValueError("Invalid group metadata")
    fold_matrix = d.fold.to_numpy().reshape(-1, 3)
    if not np.all(fold_matrix == fold_matrix[:, :1]):
        raise ValueError("A group spans multiple CV folds")
    split_groups = {"oof": folds, "lolo": languages}
    if any(pd.isna(g).any() for g in split_groups.values()):
        raise ValueError("Missing split labels")
    cfg = json.loads((args.src / "fusion" / "fusion_candidate.json").read_text(encoding="utf8"))
    baseline = {}
    v5_table = pd.read_csv(args.v5 / "specialist_scores.csv")
    for split in split_groups:
        style, ridge = res[split]
        base = logits(style, ridge, lengths, cfg["blend"], float(cfg["gamma"]), float(cfg["hlt_bias"]))
        b = f1_score(y, base.argmax(1), average="macro")
        if abs(b - cfg[split]) > 1e-8:
            raise ValueError(f"V3.3 reference mismatch {split}: {b}")
        labels, margin, gate = fixed_base(base)
        corr = load_v5(args, split, n)
        pv5 = route(labels, margin, gate, corr)
        expected = v5_table[(v5_table.split == split) & (v5_table.variant == "paired_light")
                            & (v5_table.window == "both") & (v5_table.weight == 4.)
                            & (v5_table.guard == 2.)]
        if len(expected) != 1 or abs(f1_score(y, pv5, average="macro") - expected.macro.iloc[0]) > 1e-8:
            raise ValueError(f"V5 reference mismatch {split}")
        baseline[split] = (labels, margin, gate, corr, pv5)
    args.out.mkdir(exist_ok=True, parents=True)
    x = load_features(torch, n, args, device)
    variants = list(VARIANTS)
    pred = {}
    for split, g in split_groups.items():
        scores = np.full((len(variants), n), np.nan, dtype=np.float32)
        for k, held in enumerate(np.unique(g)):
            tr = np.flatnonzero(g != held)
            va = np.flatnonzero(g == held)
            for j, variant in enumerate(variants):
                print(split, held, variant, "train_groups", len(tr), "valid_groups", len(va), flush=True)
                rows, p = fit_predict(torch, x, tr, va, edit, variant, args, device, args.seed + k)
                if np.isfinite(scores[j, rows]).any():
                    raise ValueError("Duplicate OOF prediction")
                scores[j, rows] = p
        if not np.isfinite(scores).all():
            raise ValueError("Unfilled/nonfinite OOF prediction")
        pred[split] = scores
        np.savez_compressed(args.out / f"mlp_{split}.npz", variants=variants, scores=scores)

    bins = [edit <= .05, (edit > .05) & (edit <= .20), (edit > .20) & (edit <= .40)]
    lang = languages.repeat(3)
    result, details = [], []

    def record(split, model, base_kind, weight, p):
        labels = baseline[split][0]
        if not np.array_equal(labels == 1, p == 1):
            raise ValueError("LGT routing changed")
        f = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
        recalls = [np.mean(p[2::3][z] == 2) if z.any() else np.nan for z in bins]
        result.append([split, model, base_kind, weight, f.mean(), *f, *recalls, int((p != labels).sum())])
        for l in np.unique(lang):
            z = lang == l
            fl = f1_score(y[z], p[z], labels=[0, 1, 2], average=None, zero_division=0)
            details.append([split, model, base_kind, weight, l, fl.mean(), *fl])

    for split in split_groups:
        labels, margin, gate, corr, pv5 = baseline[split]
        record(split, "v33", "v33", 0., labels)
        record(split, "v5", "v5", 0., pv5)
        for j, name in enumerate(variants):
            for base_kind, extra in [("v33", 0.), ("v5", corr)]:
                for weight in WEIGHTS:
                    p = route(labels, margin, gate, extra + weight * pred[split][j])
                    record(split, name, base_kind, weight, p)
    tab = pd.DataFrame(result, columns=["split", "variant", "base", "weight", "macro",
                       "HWT", "LGT", "HLT", "edit_0_5", "edit_5_20", "edit_20_40", "changed"])
    det = pd.DataFrame(details, columns=["split", "variant", "base", "weight", "language",
                       "macro", "HWT", "LGT", "HLT"])
    tab.to_csv(args.out / "mlp_scores.csv", index=False)
    det.to_csv(args.out / "mlp_details.csv", index=False)
    q = tab.pivot(index=["variant", "base", "weight"], columns="split", values="macro")
    q["rank"] = .4 * q.oof + .6 * q.lolo
    print(q.sort_values("rank", ascending=False).head(15), flush=True)
    print("Share:", args.out / "mlp_scores.csv", args.out / "mlp_details.csv", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("--src", type=Path, default=Path("v32_features"))
    p.add_argument("--head", type=Path, default=Path("v3_features"))
    p.add_argument("--v5", type=Path, default=Path("v5_specialist"))
    p.add_argument("--out", type=Path, default=Path("v6_mlp"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--cpu-threads", type=int, default=3)
    p.add_argument("--batch-groups", type=int, default=256)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=.25)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    if args.batch_groups < 1 or args.epochs < 1 or args.cpu_threads < 1 or args.lr <= 0 or not 0 <= args.dropout < 1:
        p.error("Invalid training parameters")
    main(args)
