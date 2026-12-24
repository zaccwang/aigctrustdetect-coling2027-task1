"""V11B: 8B NF4 scale on exactly V9B's 4800+light group pool.

Place beside v11a_qlora_resume.py, lora_pilot.py, local_patch.py and
lora_next.py. Uses the existing checkpoint/resume worker without changes.
No new pretrained model, no held-out samples in training.
"""
import argparse
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
import v11a_qlora_resume as core
from lora_next import expanded_pool, expanded_tasks

NAMES = ("oof_0", "lolo_de", "lolo_zh")


def setup(args):
    pilot_cfg, pilot_tasks, rep, light = core.setup(args)
    d = pd.read_csv("style_oof.csv", usecols=["group_id", "label", "fold"])
    a = pd.read_csv("audit.csv")
    sel = np.asarray(pilot_cfg["training_groups"], dtype=int)
    pool = expanded_pool(len(a), rep, light, args.train_groups)
    tasks = {}
    for s, h, tr, va in expanded_tasks(d, a, sel, pool, False):
        name = s + "_" + h
        rows, valid = core.rows_for(tr), core.rows_for(va)
        core.check(np.array_equal(valid, pilot_tasks[name][1]), "Validation changed")
        core.check(np.isin(pilot_tasks[name][0], rows).all(), "Original train pool missing")
        tasks[name] = (rows, valid)
    core.check(set(tasks) == set(NAMES), "Unexpected tasks")
    cfg = dict(pilot_cfg, training_groups=pool.tolist(), pool_target=args.train_groups,
               pool_seed=2028, splits={n: core.digest([t.tolist(), v.tolist()])
                                      for n, (t, v) in tasks.items()})
    return cfg, tasks, rep, light, pilot_cfg


def compatible(cfg, ref, pool):
    return (ref.get("source_manifest_sha") == cfg["source_manifest_sha"]
            and ref.get("training_groups") == pool
            and all(ref.get(k) == cfg[k] for k in ("architecture", "epochs", "max_len", "rank", "lr")))


def scale_reference(args, cfg):
    # Discover the user's actual V9B directory instead of guessing its name.
    candidates = [args.ref_4b_scale] if args.ref_4b_scale else sorted(
        p.parent for p in Path(".").glob("*/manifest.json"))
    matches = []
    for root in candidates:
        if not (root / "manifest.json").is_file():
            continue
        try:
            ref = core.read(root / "manifest.json")
        except (OSError, ValueError):
            if args.ref_4b_scale:
                raise
            continue
        if not isinstance(ref, dict):
            continue
        if ("4b" in str(ref.get("model", "")).lower() and not ref.get("quantization")
            and compatible(cfg, ref, cfg["training_groups"])):
            matches.append((root, ref))
    if args.ref_4b_scale and len(matches) != 1:
        raise ValueError("Explicit --ref-4b-scale does not match V9B pool/config")
    if len(matches) > 1:
        raise ValueError("Multiple V9B references; choose --ref-4b-scale: " + str([str(r) for r, _ in matches]))
    return matches[0] if matches else None


def references(args, cfg, pilot_cfg, tasks):
    refs = []
    ref = scale_reference(args, cfg)
    if ref:
        root, rc = ref
        print("Matched 4B scale reference:", root, flush=True)
        refs.append(("4b_bf16_scale", root, rc))
    else:
        print("No matching V9B manifest found; deterministic V9B pool still used.", flush=True)
    for name, root, pool in [
        ("8b_nf4_pilot", args.ref_8b_pilot, pilot_cfg["training_groups"]),
        ("4b_bf16_pilot", args.ref_4b_pilot, pilot_cfg["training_groups"]),
        ("4b_bf16_full", args.ref_4b_full, list(range(19200))),
    ]:
        if not (root / "manifest.json").is_file():
            continue
        rc = core.read(root / "manifest.json")
        core.check(compatible(cfg, rc, pool), "Reference config/pool mismatch: " + str(root))
        if name == "8b_nf4_pilot":
            core.check(all(rc.get(k) == pilot_cfg[k] for k in
                           ("model_config_sha", "weight_files", "size", "seed", "quantization", "splits"))
                       and int(rc["micro_batch"])*int(rc["accum"]) == args.micro_batch*args.accum,
                       "8B pilot model/splits/effective batch differ")
        refs.append((name, root, rc))
    # Verify reference row alignment before allocating GPU memory.
    for _, root, rc in refs:
        for n, (_, valid) in tasks.items():
            if (root / f"task_{n}.npz").is_file():
                core.load_task(root, n, valid, rc)
    return refs


def score(name, model, ids, lg, rep, light):
    y, p = ids % 3, lg.argmax(1)
    m = np.isin(ids // 3, rep)
    hl = (y == 2) & np.isin(ids // 3, light)
    f = f1_score(y[m], p[m], labels=[0, 1, 2], average=None, zero_division=0)
    b = m & (y != 1)
    return dict(task=name, model=model, n=int(m.sum()), macro=f.mean(),
                HWT=f[0], LGT=f[1], HLT=f[2], light_n=int(hl.sum()),
                light_HLT_recall=float(np.mean(p[hl] == 2)) if hl.any() else np.nan,
                HWT_to_HLT=int((m & (y == 0) & (p == 2)).sum()),
                HLT_to_HWT=int((m & (y == 2) & (p == 0)).sum()),
                auc_HWT_HLT=roc_auc_score(y[b] == 2, (lg[:, 2] - lg[:, 0])[b]))


def report(args, cfg, tasks, rep, light, refs):
    runs, rows = {}, []
    for n, (_, valid) in tasks.items():
        z = core.cached(args, cfg, n, valid)
        if z is None:
            continue
        models = {"8b_nf4_scale": z}
        for tag, root, rc in refs:
            if (root / f"task_{n}.npz").is_file():
                models[tag] = core.load_task(root, n, valid, rc)
        for tag, logits in models.items():
            rows.append(score(n, tag, valid, logits, rep, light))
            runs.setdefault(tag, {})[n] = (valid, logits)
    for tag, blocks in runs.items():
        if {"lolo_de", "lolo_zh"} <= blocks.keys():
            ids, z = [np.concatenate([blocks[n][i] for n in ("lolo_de", "lolo_zh")])
                      for i in (0, 1)]
            rows.append(score("lolo_de+zh", tag, ids, z, rep, light))
    core.check(bool(rows), "No completed scale tasks")
    df = pd.DataFrame(rows)
    tmp = args.output / "scale_scores.csv.tmp"
    df.to_csv(tmp, index=False)
    tmp.replace(args.output / "scale_scores.csv")
    print(df.to_string(index=False, float_format="%.6f"), flush=True)
    print("Saved", args.output / "scale_scores.csv", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("--backbone", type=Path, default=Path(r"D:\kaggle\nlp2c\models\Qwen3-Embedding-8B"))
    p.add_argument("--train-groups", type=int, default=4800)
    p.add_argument("--micro-batch", type=int, choices=[1, 2, 4, 8], default=1)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--pilot-dir", type=Path, default=Path("v8_lora_pilot"))
    p.add_argument("--ref-8b-pilot", type=Path, default=Path("v11a_8b_nf4_pilot_mb1"))
    p.add_argument("--ref-4b-pilot", type=Path, default=Path("v9a_4b_pilot"))
    p.add_argument("--ref-4b-scale", type=Path)
    p.add_argument("--ref-4b-full", type=Path, default=Path("v9c_4b_full"))
    p.add_argument("--output", type=Path, default=Path("v11b_8b_nf4_4800_mb1"))
    p.add_argument("--task", choices=[*NAMES, "all"], default="oof_0")
    p.add_argument("--worker", choices=NAMES, help=argparse.SUPPRESS)
    m = p.add_mutually_exclusive_group()
    for flag in ("check", "smoke", "report-only"):
        m.add_argument("--" + flag, action="store_true")
    args = p.parse_args()
    args.size = 8
    if args.save_every < 1 or not 1200 < args.train_groups <= 19200:
        p.error("Invalid --save-every or --train-groups")
    protected = [args.pilot_dir, args.ref_8b_pilot, args.ref_4b_pilot, args.ref_4b_full]
    if args.ref_4b_scale:
        protected.append(args.ref_4b_scale)
    if args.output.resolve() in {r.resolve() for r in protected}:
        p.error("Use a new scale output directory")
    cfg, tasks, rep, light, pilot_cfg = setup(args)
    if args.worker:
        return core.worker(args, cfg, tasks)
    refs = references(args, cfg, pilot_cfg, tasks)
    print("Pool:", len(cfg["training_groups"]), "groups including light extras", flush=True)
    for n, (t, v) in tasks.items():
        print(n, "train groups", len(t)//3, "held docs", len(v),
              "representative docs", int(np.isin(v//3, rep).sum()), flush=True)
    if args.check:
        print("Check passed; no GPU load or new files.", flush=True)
        return
    if args.report_only:
        return report(args, cfg, tasks, rep, light, refs)
    if not args.smoke:
        core.prepare_output(args, cfg)
    todo = NAMES if args.task == "all" else (args.task,)
    for n in todo:
        if args.smoke or core.cached(args, cfg, n, tasks[n][1]) is None:
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()),
                            *sys.argv[1:], "--worker", n], check=True)
        else:
            print("Reuse", n, flush=True)
        if args.smoke:
            return
        report(args, cfg, tasks, rep, light, refs)


if __name__ == "__main__":
    main()
