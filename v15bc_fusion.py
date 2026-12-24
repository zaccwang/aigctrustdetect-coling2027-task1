"""CPU-only V15B (LGT-preserving) and V15A C + V13A Mean W2 (V15C).
Place in the project root alongside the existing V15A/V13A/V13D scripts.

Local validation:
  python -u v15bc_fusion.py train.json
P1 candidates (after validation, using existing five-fold test caches):
  python -u v15bc_fusion.py train.json --test testp1.json
Add --check to verify without writing results.

No model loading, torch, CUDA, language detection or n-gram fitting.
All weights are fixed; P1 is not used for fitting or model selection.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from v13a_ngram_fusion import read, digest, check
from v13a_p1_word2 import (FOLDS, TAG, TEMP, WEIGHT, sha_file, softmax_t2,
                          fuse_fold, final_labels, json_save, npz_save)
from v13d_language_fusion import (common_args, start, local_task, signal_path,
                                  metric, save_csv, ensure_output, p1_inputs)
import v15a_multiwindow_inference as mw

VERSION = 1
BASE, C, MEAN, GUARD, COMBO = ("V9C", "V15A_C", "V13A_Mean_W2",
                               "V15B_LGT_preserving", "V15C_C_Mean_W2")
ARMS = (BASE, C, MEAN, GUARD, COMBO)
CORE_TASKS = [f"oof_{k}" for k in FOLDS] + ["lolo_de", "lolo_zh", "lolo_ar"]
POLICY = dict(C="0.5 original head-tail logits + 0.5 mean contiguous-window logits",
              mean="(word2 + char34)/2 before clipping to [-2,2]",
              W2=WEIGHT, temperature=TEMP,
              V15B="V9C LGT routing and probability; C conditional HWT/HLT",
              V15C="C LGT routing and probability; C raw margin + W2 Mean")


def guard_fold(base, c):
    """Keep original V9C LGT probability; use C's HWT/HLT logit odds."""
    check(base.shape == c.shape and base.ndim == 2 and base.shape[1] == 3,
          "Invalid guard inputs")
    p = softmax_t2(base)
    mass = p[:, 0] + p[:, 2]
    q = expit((c[:, 2].astype(float) - c[:, 0].astype(float)) / TEMP)
    f = p.copy()
    f[:, 0] = mass * (1 - q)
    f[:, 2] = mass * q
    # Avoid even rounding changes when C exactly equals the original.
    same = np.all(base == c, axis=1)
    f[same] = p[same]
    check(np.isfinite(f).all() and np.allclose(f.sum(1), 1.)
          and np.array_equal(f[:, 1], p[:, 1]), "Guard probability invariant")
    return f


def predict_fold(base, c, s):
    # Local one-fold evaluation is the exact one-fold deployment rule.
    p0, pc = softmax_t2(base), softmax_t2(c)
    pred = {BASE: p0.argmax(1), C: pc.argmax(1),
            MEAN: final_labels(p0, fuse_fold(base, s)),
            GUARD: final_labels(p0, guard_fold(base, c)),
            COMBO: final_labels(pc, fuse_fold(c, s))}
    check(np.array_equal(pred[GUARD] == 1, pred[BASE] == 1), "V15B route changed")
    check(np.array_equal(pred[COMBO] == 1, pred[C] == 1), "V15C route changed")
    return pred


def check_manifest(a, ctx, root, mode, test_sha=None):
    meta = read(root / "manifest.json")
    expected = dict(version=mw.VERSION, mode=mode, train_sha=sha_file(a.train),
                    test_sha=test_sha, audit_sha=sha_file(a.audit), style_sha=sha_file(a.style),
                    v9c_manifest_sha=digest(ctx[0]), dtype="cuda_bf16",
                    width=384, primary=mw.PRIMARY, c_weight=.5, temperature=2.,
                    short_text_rule="exact_original", baseline="historical")
    check(all(meta.get(k) == v for k, v in expected.items()),
          "V15A manifest mismatch (requires original historical V9C 384 caches): " + str(root))
    return meta


def load_c(root, meta, name, item, rows, base):
    path = root / f"task_{name}.npz"
    check(path.is_file(), f"Missing V15A cache: {path}")
    sig = mw.signature(dict(meta, task=name), item, base)
    result = mw.load_result(path, sig, rows, base, meta["width"])
    z = mw.combine(result["base"], result["windows"], result["unique"],
                   result["lengths"], meta["width"])
    return z[mw.PRIMARY], result["lengths"]


def available(a, ctx):
    allowed = [f"oof_{k}" for k in FOLDS] + ["lolo_" + x for x in sorted(set(ctx[2]))]
    def exists(t):
        return all(p.is_file() for p in (a.v9c/f"task_{t}.pt", a.v9c/f"task_{t}.npz",
                                        a.v15a_dir/f"task_{t}.npz", signal_path(a, t)))
    requested = a.tasks or CORE_TASKS
    if requested == ["all"]:
        requested = [t for t in allowed if exists(t)]
    check(len(set(requested)) == len(requested) and set(requested) <= set(allowed),
          "Invalid or duplicate --tasks")
    tasks = [t for t in requested if exists(t)]
    missing = [t for t in requested if t not in tasks]
    if missing:
        check(a.tasks is None, f"Requested task caches missing: {missing}")
        print("WARNING: skipping incomplete default tasks:", missing, flush=True)
    check(bool(tasks), "No common V9C / V15A / V13A Full tasks")
    return tasks


def validation_config(a, ctx, meta, tasks):
    return dict(version=VERSION, mode="validation", tasks=tasks, policy=POLICY,
                train_sha=meta["train_sha"], v9c_manifest_sha=digest(ctx[0]),
                v15a_manifest_sha=digest(meta),
                source_sha={t: dict(v15a=sha_file(a.v15a_dir/f"task_{t}.npz"),
                                    v13a=sha_file(signal_path(a,t)),
                                    v9c=sha_file(a.v9c/f"task_{t}.npz")) for t in tasks})


def validate(a, data, ctx):
    meta = check_manifest(a, ctx, a.v15a_dir, "validation")
    tasks = available(a, ctx)
    items = mw.prepare(a, data, ctx, tasks)
    config = validation_config(a, ctx, meta, tasks)
    blocks = {}
    for t in tasks:
        _, _, rows, base, rep, light, w, ch = local_task(a, data, ctx, t)
        item = items[t]
        check(np.array_equal(rows, item["rows"]) and
              np.array_equal(base.astype(np.float32), item["base"]) and
              np.array_equal(rep, item["rep"]) and np.array_equal(light, item["light"]),
              "V13A / V15A validation alignment mismatch: " + t)
        c, lengths = load_c(a.v15a_dir, meta, t, item, rows, item["base"])
        s = (w+ch)/2.
        pred = predict_fold(base, c, s)
        check(np.array_equal(pred[GUARD][lengths <= 384], pred[BASE][lengths <= 384]),
              "Short text V15B changed unexpectedly")
        blocks[t] = (rows, rep, light, lengths, pred)
        print(t, "representative", int(rep.sum()), "aligned cache OK", flush=True)
    if a.check:
        print("Validation cache check passed. No outputs written.")
        return
    ensure_output(a.out, config)
    details = []
    def report(name, names):
        rows, rep, light, lengths = [np.concatenate([blocks[t][i] for t in names])
                                     for i in range(4)]
        check(len(np.unique(rows)) == len(rows), "Duplicated pooled validation rows")
        preds = {arm: np.concatenate([blocks[t][4][arm] for t in names]) for arm in ARMS}
        y, p0, pc = rows % 3, preds[BASE], preds[C]
        subsets = {"all": np.ones(len(rows), bool), "short": lengths <= 384,
                   "long": lengths > 384, "385_768": (lengths > 384) & (lengths <= 768),
                   "769_1024": (lengths > 768) & (lengths <= 1024),
                   "1025_plus": lengths > 1024}
        for key, sel in subsets.items():
            m = rep & sel
            if not m.any():
                continue
            mc = metric(name, C, rows, pc, p0, rep, light, subset=sel)["macro"]
            for arm, p in preds.items():
                r = metric(name, arm, rows, p, p0, rep, light, subset=sel,
                           extra=dict(subset=key))
                r.update(delta_vs_C=r["macro"]-mc,
                         fixed_vs_C=int((m & (pc != y) & (p == y)).sum()),
                         broken_vs_C=int((m & (pc == y) & (p != y)).sum()),
                         lgt_route_changed_vs_V9C=int((m & ((p == 1) != (p0 == 1))).sum()),
                         lgt_route_changed_vs_C=int((m & ((p == 1) != (pc == 1))).sum()))
                details.append(r)
    for t in tasks:
        report(t, [t])
    for kind in ("oof", "lolo"):
        ts = [t for t in tasks if t.startswith(kind + "_")]
        if len(ts) > 1:
            report(kind + "_pooled_" + "+".join(t.split("_")[1] for t in ts), ts)
    scores = [r for r in details if r["subset"] == "all"]
    save_csv(a.out/"fusion_scores.csv", scores)
    save_csv(a.out/"fusion_details.csv", details)
    df = pd.DataFrame(scores)
    print(df[["task", "model", "n", "macro", "delta", "delta_vs_C",
              "LGT", "fixed_vs_C", "broken_vs_C", "light_recall"]]
          .to_string(index=False, float_format="%.6f"), flush=True)
    print("Saved:", a.out/"fusion_scores.csv", flush=True)


def predict(a, data, ctx):
    val = read(a.out/"manifest.json")
    names = [f"oof_{k}" for k in FOLDS]
    check(set(names) <= set(val["tasks"]) and (a.out/"fusion_scores.csv").is_file(),
          "First complete five-fold local validation")
    val_meta = check_manifest(a, ctx, a.v15a_dir, "validation")
    check(val == validation_config(a, ctx, val_meta, val["tasks"]),
          "Validation input changed; use a new --out and revalidate")
    # Reuse audited P1 cache replay, including exact Word2/Mean prediction checks.
    records, ids, vm, z, p0, w, ch = p1_inputs(a, data, ctx, need_mean=True)
    meta = check_manifest(a, ctx, a.test_v15a, "test", vm["test_sha"])
    items = mw.prepare(a, data, ctx, names)
    cfold, gfold, ffold = [], [], []
    s = (w+ch)/2.
    for k, name in zip(FOLDS, names):
        base = z[k].astype(np.float32)
        c, _ = load_c(a.test_v15a, meta, name, items[name], np.arange(len(ids)), base)
        cfold.append(softmax_t2(c))
        gfold.append(guard_fold(z[k], c))
        ffold.append(fuse_fold(c, s[k]))
        print(name, "P1 caches aligned", flush=True)
    pc = np.mean(cfold, axis=0)
    pg, pf = np.mean(gfold, axis=0), np.mean(ffold, axis=0)
    def labels(y):
        return [dict(id=i, label=int(j)) for i, j in zip(ids, y)]
    check(read(a.test_v15a/f"prediction_v15a_C_ensemble_{TAG}.json") == labels(pc.argmax(1)),
          "Cannot reproduce V15A C P1 prediction or ID order")
    check(np.allclose(pg[:,1], p0[:,1], rtol=0, atol=1e-12) and
          np.array_equal(pf[:,1], pc[:,1]), "Ensemble LGT probability invariant")
    pred = {BASE: p0.argmax(1), C: pc.argmax(1),
            MEAN: final_labels(p0, np.mean([fuse_fold(z[k], s[k]) for k in FOLDS], axis=0)),
            GUARD: final_labels(p0, pg), COMBO: final_labels(pc, pf)}
    check(np.array_equal(pred[GUARD] == 1, pred[BASE] == 1), "V15B LGT route changed")
    check(np.array_equal(pred[COMBO] == 1, pred[C] == 1), "V15C LGT route changed")
    if a.check:
        print("P1 cache check passed. All three historical candidates reproduced; no outputs written.")
        return
    config = dict(version=VERSION, mode="test", policy=POLICY, folds=list(FOLDS),
                  test_sha=vm["test_sha"], validation_manifest_sha=digest(val),
                  v9c_test_manifest_sha=digest(vm), v15a_test_manifest_sha=digest(meta),
                  word2_manifest_sha=digest(read(a.word2_dir/"manifest.json")),
                  mean_manifest_sha=digest(read(a.mean_dir/"manifest.json")),
                  v15a_test_cache_sha={n:sha_file(a.test_v15a/f"task_{n}.npz") for n in names},
                  mean_signal_sha={str(k):[sha_file(a.word2_dir/f"word2_oof_{k}.npz"),
                                           sha_file(a.mean_dir/f"char34_oof_{k}.npz")] for k in FOLDS})
    ensure_output(a.pred_out, config)
    for arm, slug in [(GUARD, "v15b_lgt_preserving"), (COMBO, "v15c_mean_w2")]:
        dest = a.pred_out/f"prediction_{slug}_ensemble_{TAG}.json"
        json_save(dest, labels(pred[arm]))
        print("SUBMISSION CANDIDATE:", dest, flush=True)
    npz_save(a.pred_out/f"ensemble_{TAG}.npz",
             base_prob=p0, c_prob=pc, guard_prob=pg, combo_prob=pf,
             guard_labels=pred[GUARD], combo_labels=pred[COMBO])
    audit = []
    for arm, p in pred.items():
        audit.append(dict(model=arm, n=len(ids),
                          changed_vs_V9C=int((p != pred[BASE]).sum()),
                          changed_vs_C=int((p != pred[C]).sum()),
                          changed_vs_Mean_W2=int((p != pred[MEAN]).sum()),
                          lgt_route_changed_vs_V9C=int(((p==1)!=(pred[BASE]==1)).sum()),
                          lgt_route_changed_vs_C=int(((p==1)!=(pred[C]==1)).sum())))
    save_csv(a.pred_out/"prediction_diagnostics.csv", audit)
    print(pd.DataFrame(audit).to_string(index=False), flush=True)
    print("P1 has no labels: diagnostics are prediction changes, NOT F1 scores.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common_args(p)
    p.add_argument("--v15a-dir", type=Path, default=Path("v15a_multiwindow"))
    p.add_argument("--test-v15a", type=Path, default=Path("test_v15a"))
    p.add_argument("--out", type=Path, default=Path("v15bc_fusion"))
    p.add_argument("--pred-out", type=Path, default=Path("test_v15bc_fusion"))
    a = p.parse_args()
    inputs = {p.resolve() for p in (a.v9c, a.pilot_dir, a.full_dir, a.test_cache,
                                    a.word2_dir, a.mean_dir, a.v15a_dir, a.test_v15a)}
    check(a.out.resolve() not in inputs and a.pred_out.resolve() not in inputs
          and a.out.resolve() != a.pred_out.resolve(), "Use separate output folders")
    check(not a.test or a.tasks is None, "P1 always uses all five OOF folds; omit --tasks")
    t = time.perf_counter()
    data, ctx = start(a)
    if a.test:
        predict(a, data, ctx)
    else:
        validate(a, data, ctx)
    print(f"CPU-only elapsed seconds: {time.perf_counter()-t:.1f}", flush=True)


if __name__ == "__main__":
    main()
