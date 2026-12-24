"""Audit-focused V15D Ungated inference, using the frozen V15D U formula.

Place beside the existing v15a_multiwindow_inference.py, v15d_fusion.py,
v15bc_fusion.py, v13d_language_fusion.py, v13a_* and lora_pilot.py.

GPU stage (fresh V9C logits and windows, no test aggregate diagnostics):
  python -u v15d_p2.py train.json --test testp2.json --stage gpu --batch 8
CPU stage (official-train-only n-gram fitting + unchanged Ungated formula):
  python -u v15d_p2.py train.json --test testp2.json --stage cpu

Use distinct --test-v15a, --ngram-cache, --pred-out for a P1 rehearsal.
No test labels or test-fitted vocabulary, IDF, SVM, language detector,
language gate, cross-record matching, corpus-based prediction adjustment,
or candidate selection. Batch processing is independent per document;
averaging axes are windows/models of the SAME record, not test records.
The SHA-256 and record count are provenance/format metadata only.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import importlib.metadata
import importlib.util
import platform
import time
from pathlib import Path
import numpy as np
import v15a_multiwindow_inference as mw
import v15d_fusion as d
import v15bc_fusion as bc
from v13a_ngram_fusion import check, digest, read
from v13a_p1_word2 import FOLDS, TAG, TEMP, WEIGHT, BITS, sha_file, softmax_t2, final_labels, json_save, npz_save
from v13d_language_fusion import common_args, start, ensure_output

VERSION=1
NAMES=[f"oof_{k}" for k in FOLDS]
FORMULA=dict(candidate="V15D_ungated",folds=list(FOLDS),window_weight=.5,
             ngram_mean="(word2+char34)/2",ngram_weight=WEIGHT,clip=[-2.,2.],
             temperature=TEMP,LGT="exact original V9C ensemble route and probability",
             language_gate=False,language_detection=False)
CODE_MODULES=("v15a_multiwindow_inference","v15d_fusion","v15bc_fusion",
              "v13a_ngram_fusion","v13a_p1_word2","v13a_p1_mean",
              "v13d_language_fusion","lora_pilot")


def version(name):
    try:return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:return "not_installed"


def sources():
    out={Path(__file__).name:sha_file(Path(__file__).resolve())}
    for name in CODE_MODULES:
        spec=importlib.util.find_spec(name)
        check(spec is not None and spec.origin is not None and Path(spec.origin).is_file(),
              f"Missing required local source module: {name}")
        out[name+".py"]=sha_file(Path(spec.origin))
    return out


def runtime():
    return dict(python=platform.python_version(),packages={p:version(p) for p in
                ("numpy","pandas","scipy","scikit-learn","torch","transformers","tokenizers","langdetect")})


def gpu_config(a,ctx,items,meta):
    return dict(version=VERSION,stage="gpu",formula=FORMULA,
        gpu_manifest_sha=digest(meta),sources=sources(),runtime=runtime(),
        official_train_sha=sha_file(a.train),test_sha=sha_file(a.test),
        checkpoint_sha={t:items[t]["ck_sha"] for t in NAMES},
        held_train_reference_sha={t:items[t]["ref_sha"] for t in NAMES},
        model=meta["model"],batch=a.batch,
        note="Test hash is identity only; no test corpus diagnostics or fitting.")


def check_or_write_json(path,expected):
    if path.exists():
        check(read(path)==expected,f"Audit manifest differs: {path}; use a new output folder")
    else:json_save(path,expected)


def gpu_stage(a,data,ctx,records,items):
    a.fresh_baseline=True
    meta=mw.cache_context(a,ctx,records)
    width=int(meta["width"])
    provenance=gpu_config(a,ctx,items,meta)
    out=a.test_v15a
    rows=np.arange(len(records))
    if a.check:
        if (out/"manifest.json").exists():
            check(read(out/"manifest.json")==meta,"GPU manifest differs")
            check(read(out/"audit_gpu.json")==provenance,"GPU audit differs")
            for t in NAMES:
                p=out/f"task_{t}.npz"
                if p.exists():mw.load_result(p,mw.signature(dict(meta,task=t),items[t],None),rows,None,width)
        print("GPU preflight passed; no model loading or output.")
        return
    # A strict GPU run must never silently adopt an older, unaudited cache.
    prior=(out/"manifest.json").exists()
    if prior:check((out/"audit_gpu.json").is_file(),
                   "No strict GPU audit manifest; choose a new --test-v15a")
    mw.ensure_manifest(out,meta)
    check_or_write_json(out/"audit_gpu.json",provenance)
    gpu=None; tokens=None
    for name in NAMES:
        item=items[name]
        sig=mw.signature(dict(meta,task=name),item,None)
        dst=out/f"task_{name}.npz"
        if dst.exists():
            mw.load_result(dst,sig,rows,None,width)
            print("Verified cached fold:",name,flush=True)
            continue
        if gpu is None:gpu=mw.make_gpu(a,ctx[0])
        err=gpu.load(name,item,data)  # checkpoint replay uses official TRAIN holdout
        if tokens is None:tokens=gpu.tokenize([r["text"] for r in records])
        base=gpu.original(tokens)
        windows,unique,lengths=gpu.windows(tokens,base)
        mw.combine(base,windows,unique,lengths,width)
        npz_save(dst,signature=sig,rows=rows,base=base,windows=windows,
                 unique=unique,lengths=lengths,replay_error=np.asarray(err))
        print("Saved independent-text inference cache:",name,flush=True)
    print("GPU stage completed. No test-corpus prediction diagnostics calculated.")


def ungated(z,c,w,ch):
    """Identical to the V15D U entry point; never run the language detector."""
    check(w.shape==ch.shape and w.ndim==2 and w.shape[0]==len(FOLDS),"Bad n-gram score arrays")
    n=w.shape[1]
    check(all(z[k].shape==c[k].shape==(n,3) for k in FOLDS),"Fold row mismatch")
    s=(w+ch)/2.
    p0=np.mean([softmax_t2(z[k]) for k in FOLDS],axis=0)
    pu=np.mean([d.guarded_fusion(z[k],c[k],s[k],np.ones(n)) for k in FOLDS],axis=0)
    y=final_labels(p0,pu)
    check(np.array_equal(y==1,p0.argmax(1)==1),"LGT route changed")
    check(np.allclose(pu[:,1],p0[:,1]),"LGT probability changed")
    return y,p0,pu


def cpu_stage(a,data,ctx,records,items):
    meta=d.fresh_meta(a,ctx)
    gpu_audit=read(a.test_v15a/"audit_gpu.json")
    check(gpu_audit["version"]==VERSION and gpu_audit["stage"]=="gpu"
          and gpu_audit["formula"]==FORMULA and gpu_audit["gpu_manifest_sha"]==digest(meta)
          and gpu_audit["official_train_sha"]==meta["train_sha"]
          and gpu_audit["test_sha"]==meta["test_sha"]
          and gpu_audit["checkpoint_sha"]=={t:items[t]["ck_sha"] for t in NAMES}
          and gpu_audit["sources"]==sources(),
          "GPU audit metadata or code changed; use matching audited GPU cache")
    val=read(a.out/"manifest.json")
    vmeta=bc.check_manifest(a,ctx,a.v15a_dir,"validation")
    tasks=val["source"]["tasks"]
    # Validation used a language-gate ablation; verify its stored version
    # string, without importing or running that language ID model here.
    check(set(bc.CORE_TASKS)<=set(tasks) and val==d.config(a,ctx,vmeta,tasks,val["detector_version"])
          and (a.out/"fusion_scores.csv").is_file(),"Frozen V15D validation provenance mismatch")
    z,c=d.fresh_inputs(a,data,ctx,records,meta,items)
    if a.check:
        print("CPU preflight passed: strict GPU provenance and validation caches verified. No fitting.")
        return
    # Explicitly bind the n-gram cache to the audited fit code. This sidecar
    # does not change the legacy manifest nor the fitted algorithm.
    cache=a.ngram_cache
    fit_sources={k:v for k,v in sources().items() if k in
                 ("v13a_ngram_fusion.py","v13a_p1_word2.py","v13a_p1_mean.py",
                  "v13d_language_fusion.py","v15d_fusion.py")}
    fit_audit=dict(version=VERSION,official_train_sha=meta["train_sha"],test_sha=meta["test_sha"],
                   fit_sources=fit_sources,packages={p:version(p) for p in ("numpy","scipy","scikit-learn")},
                   groups="official train.json only; each OOF fold excludes its held-out groups",
                   vocabulary="fixed hashing",classifier="LinearSVC C=2, seed=2027",
                   label_columns=["human_written_text","llm_refined_text"],bits=BITS,
                   language_detection=False)
    prior=(cache/"manifest.json").exists()
    if prior:
        check((cache/"audit_ngram.json").is_file(),"No strict n-gram audit; use a fresh --ngram-cache")
        check(read(cache/"audit_ngram.json")==fit_audit,"N-gram audit mismatch")
    else:
        # new_scores' manifest uses exactly these fixed keys; set it before
        # fitting so interrupted fits can be resumed with the audit intact.
        import sklearn
        cfg=dict(version=d.VERSION,mode="new_test_ngram",train_sha=meta["train_sha"],
                 test_sha=meta["test_sha"],v9c_manifest_sha=meta["v9c_manifest_sha"],
                 sklearn=sklearn.__version__,numpy=np.__version__,bits=BITS,
                 features=["word2","char34"],seed=2027,svm_C=2)
        ensure_output(cache,cfg)
        check_or_write_json(cache/"audit_ngram.json",fit_audit)
    # These two original fit paths use fit_transform ONLY on train rows,
    # validate/replay using held-out official train rows, and transform
    # the test documents using that frozen model (never fit on them).
    w,ch=d.new_scores(a,data,ctx,records,meta)
    y,p0,pu=ungated(z,c,w,ch)
    cfg=dict(version=VERSION,stage="cpu",formula=FORMULA,sources=sources(),runtime=runtime(),
             official_train_sha=meta["train_sha"],test_sha=meta["test_sha"],n=len(records),
             gpu_audit_sha=sha_file(a.test_v15a/"audit_gpu.json"),
             gpu_cache_sha={t:sha_file(a.test_v15a/f"task_{t}.npz") for t in NAMES},
             validation_sha=digest(val),ngram_audit_sha=sha_file(cache/"audit_ngram.json"),
             ngram_cache_sha={f"{feature}_oof_{k}":sha_file(cache/f"{feature}_oof_{k}.npz")
                              for feature in ("word2","char34") for k in FOLDS},
             note="No language ID, alternate candidates, test aggregate diagnostics or fit.")
    out=a.pred_out
    ensure_output(out,cfg)
    stem=f"prediction_v15d_ungated_ensemble_{TAG}"
    path=out/(stem+".json")
    json_save(path,[dict(id=r["id"],label=int(k)) for r,k in zip(records,y)])
    d.write_zip(out/(stem+".zip"),path)
    # Per-record probabilities for the frozen predictor; no aggregation over records.
    npz_save(out/f"ensemble_{TAG}.npz",base_prob=p0,guard_ungated=pu,ungated_labels=y)
    print("Verified submission:",out/(stem+".zip"),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    common_args(p)
    p.add_argument("--stage",required=True,choices=["gpu","cpu"])
    p.add_argument("--backbone",type=Path)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--v15a-dir",type=Path,default=Path("v15a_multiwindow"))
    p.add_argument("--test-v15a",type=Path,default=Path("test_v15a_p2_audited"))
    p.add_argument("--out",type=Path,default=Path("v15d_fusion"),help="Frozen validation directory")
    p.add_argument("--ngram-cache",type=Path,default=Path("v15d_p2_audited_ngram"))
    p.add_argument("--pred-out",type=Path,default=Path("test_v15d_p2_audited"))
    a=p.parse_args()
    check(a.test is not None and a.tasks is None and a.batch>0,"Require --test; all five folds fixed")
    check(a.train.resolve()!=a.test.resolve(),"Training and test files must differ")
    inputs=[a.v9c,a.pilot_dir,a.full_dir,a.test_cache,a.word2_dir,a.mean_dir,a.v15a_dir,a.out]
    outs=[a.test_v15a,a.ngram_cache,a.pred_out]
    check(len({q.resolve() for q in outs})==len(outs) and
          not {q.resolve() for q in inputs}.intersection(q.resolve() for q in outs),
          "Use distinct output directories; do not overwrite original caches")
    now=time.perf_counter()
    data,ctx=start(a)
    records=d.test_records(a)
    items=mw.prepare(a,data,ctx,NAMES)
    if a.stage=="gpu":gpu_stage(a,data,ctx,records,items)
    else:cpu_stage(a,data,ctx,records,items)
    print(f"Elapsed seconds: {time.perf_counter()-now:.1f}",flush=True)


if __name__=="__main__":main()
