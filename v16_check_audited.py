"""V16A: audited, CPU-only incremental equal-probability fusion over V15D.

Run next to the original validated v15d_fusion.py, v15bc_fusion.py,
v15a_multiwindow_inference.py, v13d_language_fusion.py, v13a_*.py.

  python -u v16_check_audited.py train.json --extra v11b_8b_nf4_4800_mb1
  python -u v16_check_audited.py train.json --extra v11c_8b_nf4_full_mb1
  python -u v16_check_audited.py train.json --extra v12a_4b_1024_pilot:last

The baseline is the original *one-fold* V15D Ungated validation rule.
Each extra branch uses its own LGT mass and Mean W2 conditional correction.
Average original anchors and corrected probabilities with fixed equal weights;
LGT routing is preserved relative to the combined anchor, NOT original V9C.
One extra at a time; if several extras are specified, also report the
predefined all-branch equal average. No weight search or test data.

Never imports v15d_p2.py or v15a_analyze.py. No training/inference or GPU.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score
import v15a_multiwindow_inference as mw
import v15bc_fusion as bc
import v15d_fusion as d
from v13a_ngram_fusion import check, read, digest
from v13a_p1_word2 import final_labels, softmax_t2, sha_file, TEMP, WEIGHT
from v13d_language_fusion import start, local_task, signal_path, metric, ensure_output, save_csv

VERSION = 1
BOOTSTRAPS = 10000
BOOTSTRAP_SEED = 2027


def rows_for(groups):
    return (np.asarray(groups, dtype=np.int64)[:, None] * 3 + np.arange(3)).ravel()


def groups(cfg, key, n):
    a = np.asarray(cfg[key])
    check(a.ndim == 1 and np.issubdtype(a.dtype, np.integer)
          and len(np.unique(a)) == len(a) and ((a >= 0) & (a < n)).all(),
          f"Invalid {key}")
    return a.astype(np.int64)


def parse_extra(spec):
    # rpartition and only allow explicit suffixes; supports Windows drive letters.
    if spec.endswith(":last") or spec.endswith(":best"):
        root, tag = spec.rsplit(":", 1)
    else:
        root, tag = spec, "best"
    check(bool(root), "Empty extra directory")
    return Path(root), tag


def load_extra(spec, a, ctx, rows):
    root, tag = parse_extra(spec)
    cfg = read(root / "manifest.json")
    base, folds, langs, _, _, selected = ctx
    check(cfg.get("source_manifest_sha") == base["source_manifest_sha"],
          f"Pilot source mismatch: {root}")
    check(cfg.get("architecture") == base["architecture"],
          f"Head architecture mismatch: {root}")
    kind, held = a.task.split("_", 1)
    split = folds if kind == "oof" else langs
    va = selected[split[selected] == held]
    check(np.array_equal(rows_for(va), rows), f"Holdout mismatch: {root}")
    pool = groups(cfg, "training_groups", len(folds))
    train = pool[split[pool] != held]
    ndev = 0
    if any(k in cfg for k in ("actual_train_groups", "inner_dev_groups", "outer_groups")):
        check(all(k in cfg for k in ("actual_train_groups", "inner_dev_groups", "outer_groups")),
              "Incomplete nested validation metadata")
        check(np.array_equal(groups(cfg, "outer_groups", len(folds)), va),
              f"Outer groups differ: {root}")
        dev = groups(cfg, "inner_dev_groups", len(folds))
        actual = groups(cfg, "actual_train_groups", len(folds))
        check(len(dev) > 0 and not np.intersect1d(dev, actual).size
              and not np.intersect1d(dev, va).size and (split[dev] != held).all(),
              f"Inner-dev leakage: {root}")
        # V12A uses official non-held-out groups outside the pilot pool.
        # Also allow an explicitly carved-out inner dev from the train pool.
        check(np.array_equal(np.sort(actual), np.setdiff1d(train, dev)),
              f"Actual train groups inconsistent with pool/dev: {root}")
        train, ndev = actual, len(dev)
    check(len(train) > 0 and not np.intersect1d(train, va).size and (split[train] != held).all(),
          f"Outer fold leakage: {root}")
    if "splits" in cfg:
        check(cfg["splits"].get(a.task) == digest([rows_for(train).tolist(), rows.tolist()]),
              f"Split signature mismatch: {root}")
    for key, path in (("train_sha", a.train), ("audit_sha", a.audit), ("style_sha", a.style)):
        if key in cfg:
            check(cfg[key] == sha_file(path), f"{key} mismatch: {root}")
    path = root / ("task_" + a.task + ("_last" if tag == "last" else "") + ".npz")
    check(path.is_file(), f"Missing {path}")
    with np.load(path, allow_pickle=False) as f:
        check(str(f["signature"]) == digest(cfg), f"Manifest signature mismatch: {path}")
        r, z = f["rows"], f["logits"].astype(float)
    check(np.array_equal(r, rows) and z.shape == (len(rows), 3) and np.isfinite(z).all(),
          f"Invalid held-out rows/logits: {path}")
    summary = root / "training_summary.json"
    if tag == "last":
        check(ndev > 0 and summary.is_file(), f"Expected completed best/last training: {root}")
        check(read(summary)["signature"] == digest(cfg), f"Training summary signature mismatch: {root}")
    label = root.name + (":last" if tag == "last" else "")
    audit = dict(model=label, path=str(path.resolve()), logits_sha=sha_file(path),
                 manifest_sha=digest(cfg), pool=len(pool), actual_train_groups=len(train),
                 inner_dev_groups=ndev, max_len=cfg.get("max_len"),
                 quantization=cfg.get("quantization", "unquantized/unspecified"), tag=tag)
    return label, z, audit


def baseline(a, data, ctx):
    meta = bc.check_manifest(a, ctx, a.v15a_dir, "validation")
    item = mw.prepare(a, data, ctx, [a.task])[a.task]
    _, _, rows, z, rep, light, w, ch = local_task(a, data, ctx, a.task)
    check(np.array_equal(rows, item["rows"]) and np.array_equal(z.astype(np.float32), item["base"])
          and np.array_equal(rep, item["rep"]) and np.array_equal(light, item["light"]),
          "V9C/V15A/Mean W2 alignment mismatch")
    c, lengths = bc.load_c(a.v15a_dir, meta, a.task, item, rows, item["base"])
    val = read(a.v15d_dir / "manifest.json")
    ref = bc.validation_config(a, ctx, meta, [a.task])
    check(val.get("version") == d.VERSION and val.get("mode") == "validation"
          and val.get("policy") == d.POLICY, "Saved V15D policy mismatch")
    vsrc = val["source"]
    check(a.task in vsrc["tasks"]
          and all(vsrc.get(k) == v for k, v in ref.items() if k not in ("tasks", "source_sha"))
          and vsrc["source_sha"].get(a.task) == ref["source_sha"][a.task],
          "Saved V15D baseline source mismatch")
    return rows, z, c, rep, light, lengths, (w + ch) / 2., ref


def probabilities(z, c, s):
    p = softmax_t2(z)
    q = d.guarded_fusion(z, c, s, np.ones(len(s)))
    check(np.array_equal(p[:, 1], q[:, 1]), "Branch changed LGT probability")
    return p, q


def ensemble(branches):
    p = np.mean([b[0] for b in branches], axis=0)
    q = np.mean([b[1] for b in branches], axis=0)
    check(np.array_equal(p[:, 1], q[:, 1]), "Ensemble changed LGT probability")
    return final_labels(p, q)


def check_baseline(a, rows, rep, light, pred, raw):
    f = metric(a.task, d.D, rows, pred, raw, rep, light)
    t = pd.read_csv(a.v15d_dir / "fusion_scores.csv")
    match = t[(t.task == a.task) & (t.model == d.D)]
    cols = ["n", "macro", "HWT", "LGT", "HLT", "light_n", "light_recall",
            "fixed", "broken", "changed", "HWT_to_HLT", "HLT_to_HWT"]
    check(len(match) == 1 and np.allclose(match.iloc[0][cols].to_numpy(float),
          np.asarray([f[k] for k in cols], dtype=float), rtol=0, atol=1e-10, equal_nan=True),
          "V15D baseline failed exact score replay; stop and audit inputs")
    print(f"V15D baseline replay passed: {f['macro']:.9f} n={f['n']} light={f['light_recall']:.6f}",
          flush=True)


def grouped_confusions(y, q, group):
    g, inv = np.unique(group, return_inverse=True)
    cm = np.zeros((len(g), 3, 3), dtype=np.int64)
    np.add.at(cm, (inv, y, q), 1)
    return g, cm


def macro_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.divide(2 * tp, den, out=np.zeros(tp.shape, dtype=float), where=den != 0).mean(axis=-1)


def paired_interval(y, p0, p1, group, group_lang):
    g, c0 = grouped_confusions(y, p0, group)
    g1, c1 = grouped_confusions(y, p1, group)
    check(np.array_equal(g, g1), "Bootstrap group mismatch")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    b0 = np.zeros((BOOTSTRAPS, 3, 3), np.int64)
    b1 = np.zeros_like(b0)
    lang = group_lang[g]
    for l in np.unique(lang):
        ix = np.flatnonzero(lang == l)
        # Resample complete document triplets, stratified by official language.
        samp = rng.choice(ix, (BOOTSTRAPS, len(ix)), replace=True)
        b0 += c0[samp].sum(axis=1)
        b1 += c1[samp].sum(axis=1)
    return np.quantile(macro_cm(b1) - macro_cm(b0), [.025, .975])


def report(a, data, ctx, b, extras):
    rows, z, c, rep, light, lengths, s, source = b
    check_baseline(a, rows, rep, light, ensemble([probabilities(z,c,s)]), z.argmax(1))
    branches = {"V15D": probabilities(z,c,s)}
    pred = {"V9C_raw": z.argmax(1), "V15D": ensemble([branches["V15D"]])}
    audits = []
    for name, x, audit in extras:
        check(name not in branches, f"Duplicate extra name {name}")
        branches[name] = probabilities(x,x,s)
        pred[name + "_raw"] = x.argmax(1)
        pred[name + "_MeanW2"] = ensemble([branches[name]])
        pred["V15D + " + name] = ensemble([branches["V15D"],branches[name]])
        audits.append(audit)
    if len(extras)>1:
        pred["V15D + all extras"] = ensemble(list(branches.values()))
    p0 = pred["V15D"]
    y = rows % 3
    group = rows // 3
    lang = ctx[2][group]
    hl = light & (y == 2)
    masks = {"all": np.ones(len(y),bool), "short_384": lengths<=384, "long_384": lengths>384,
             "385_768": (lengths>384)&(lengths<=768), "769_1024": (lengths>768)&(lengths<=1024),
             "1025_plus": lengths>1024}
    masks.update({"lang_"+l: lang==l for l in np.unique(lang)})
    scores, paired, overlaps = [], [], []
    for name, p in pred.items():
        if name in ("V9C_raw","V15D") or name.startswith("V15D + "): continue
        ac=(p0==y); ec=(p==y); m=rep
        both=int((m&~ac&~ec).sum()); a_only=int((m&ac&~ec).sum()); e_only=int((m&~ac&ec).sum())
        overlaps.append(dict(model=name,both_correct=int((m&ac&ec).sum()),
                    V15D_only_correct=a_only,extra_only_correct=e_only,both_wrong=both,
                    error_jaccard=both/(both+a_only+e_only) if both+a_only+e_only else np.nan))
    for name, p in pred.items():
        for subset, sel in masks.items():
            m = rep & sel
            if not m.any(): continue
            result = metric(a.task,name,rows,p,p0,rep,light,subset=sel)
            result.update(subset=subset,errors=int((m&(p!=y)).sum()),
                          lgt_route_changed=int((m&((p==1)!=(p0==1))).sum()),
                          light_correct=int((hl&sel&(p==2)).sum()))
            scores.append(result)
        if name.startswith("V15D + "):
            m=rep; ac=p0==y; bcorr=p==y
            fixed=int((m&~ac&bcorr).sum()); broken=int((m&ac&~bcorr).sum())
            lo,hi = paired_interval(y[m],p0[m],p[m],group[m],ctx[2])
            baseline_macro=f1_score(y[m],p0[m],labels=[0,1,2],average="macro",zero_division=0)
            new_macro=f1_score(y[m],p[m],labels=[0,1,2],average="macro",zero_division=0)
            route=m&((p==1)!=(p0==1))
            paired.append(dict(model=name,fixed=fixed,broken=broken,net=fixed-broken,
                          delta_macro=new_macro-baseline_macro,ci_low=lo,ci_high=hi,
                          sign_p=binomtest(fixed,fixed+broken,.5).pvalue if fixed+broken else 1.,
                          lgt_route_changed=int(route.sum()),lgt_route_fixed=int((route&~ac&bcorr).sum()),
                          lgt_route_broken=int((route&ac&~bcorr).sum()),
                          light_n=int(hl.sum()),light_correct_before=int((hl&(p0==2)).sum()),
                          light_correct_after=int((hl&(p==2)).sum())))
    print(pd.DataFrame(scores).query("subset == 'all'")[["model","n","macro","HWT","LGT","HLT","errors",
            "light_n","light_correct","light_recall","lgt_route_changed"]].to_string(index=False,float_format="%.6f"))
    print("\nAgainst V15D alone (paired language-stratified group bootstrap; nominal intervals):")
    print(pd.DataFrame(paired).to_string(index=False,float_format="%.6f"))
    print("\nError overlap: extra model standalone vs V15D")
    print(pd.DataFrame(overlaps).to_string(index=False,float_format="%.6f"))
    if a.check:
        print("Checks passed; no files written.")
        return
    suffix = "__".join(re.sub(r"[^A-Za-z0-9_.-]","_",name) for name,_,_ in extras)
    out = a.out or Path("v16_checks") / (a.task+"__"+suffix)
    input_dirs = [a.v9c,a.pilot_dir,a.full_dir,a.v15a_dir,a.v15d_dir]
    input_dirs.extend(parse_extra(x)[0] for x in a.extra)
    check(out.resolve() not in {p.resolve() for p in input_dirs}, "Choose a separate output directory")
    config=dict(version=VERSION,task=a.task,formula="equal branch corrected probabilities and equal raw anchors",
                temp=TEMP,weight=WEIGHT,source=source,baseline_validation_sha=sha_file(a.v15d_dir/"fusion_scores.csv"),
                extra=audits,bootstraps=BOOTSTRAPS,seed=BOOTSTRAP_SEED,
                script_sha=sha_file(Path(__file__).resolve()),
                fusion_code_sha=sha_file(Path(d.__file__).resolve()))
    ensure_output(out,config)
    save_csv(out/"fusion_scores.csv",scores)
    save_csv(out/"paired_comparison.csv",paired)
    save_csv(out/"error_overlap.csv",overlaps)
    save_csv(out/"config_audit.csv",audits)
    details=[]
    for i,r in enumerate(rows):
        details.append(dict(row=int(r),group_id=data[group[i]]["group_id"],language=lang[i],
                            label=int(y[i]),representative=bool(rep[i]),light_HLT=bool(hl[i]),
                            tokens=int(lengths[i]),**{k:int(v[i]) for k,v in pred.items()}))
    save_csv(out/"fusion_details.csv",details)
    print("Saved",out,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("train",type=Path)
    p.add_argument("--extra",nargs="+",required=True)
    p.add_argument("--task",default="oof_0")
    for flag,default in (("v9c","v9c_4b_full"),("pilot-dir","v8_lora_pilot"),("audit","audit.csv"),
                         ("style","style_oof.csv"),("full-dir","v13a_full"),("v15d-dir","v15d_fusion")):
        p.add_argument("--"+flag,type=Path,default=Path(default))
    p.add_argument("--v15a-dir","--v15",dest="v15a_dir",type=Path,default=Path("v15a_multiwindow"))
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    check(len(a.extra)==len(set(a.extra)),"Duplicate extras")
    data,ctx=start(a)
    check(a.task in ["oof_"+str(i) for i in range(5)]+["lolo_"+l for l in np.unique(ctx[2])],
          "Invalid task")
    b=baseline(a,data,ctx)
    extras=[load_extra(spec,a,ctx,b[0]) for spec in a.extra]
    report(a,data,ctx,b,extras)


if __name__=="__main__":
    main()
