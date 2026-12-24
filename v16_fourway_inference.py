"""V16 four-way audited CPU inference from existing test caches.
Uses the fixed V15D/V11C/V12B/V12C family-equal formula from v16_check_audited.py.
No model loading, test-fitted parameters, test corpus statistics, language
gate or alternate-candidate selection. Requires completed strict v15d_p2.py
GPU/CPU caches and each extra model's OOF0 test inference cache.
"""
import argparse
from pathlib import Path
import numpy as np
import v15d_p2 as base
import v15d_fusion as d
import v15a_multiwindow_inference as mw
from v13a_ngram_fusion import read, digest, check
from v13a_p1_word2 import FOLDS, TAG, sha_file, json_save, npz_save, softmax_t2, final_labels
from v13d_language_fusion import ensure_output

VERSION=1
FORMULA=dict(families=["V15D_U_fivefold","V11C_NF4_384_OOF0","V12B_BF16_1024_OOF0","V12C_NF4_1024_OOF0"],
             weights=[.25]*4,extra_ngram="fold0 mean Word2/Char34",policy="v16 fixed T2 W2")

def labels(ids,y):
    return [dict(id=i,label=int(k)) for i,k in zip(ids,y)]

def probcheck(p,q,n):
    check(p.shape==q.shape==(n,3) and np.isfinite(p).all() and np.isfinite(q).all()
          and np.all(p>=0) and np.all(q>=0)
          and np.allclose(p.sum(1),1.,rtol=0,atol=1e-10)
          and np.allclose(q.sum(1),1.,rtol=0,atol=1e-10)
          and np.array_equal(p[:,1],q[:,1]),"Invalid probabilities/LGT mass")

def verified_hash(path,expected):
    check(sha_file(path)==expected,f"Cache/audit hash mismatch: {path}")

def baseline(a,trainsha,testsha,ids):
    manifest=read(a.base_pred/"manifest.json")
    check(manifest.get("version")==base.VERSION and manifest.get("stage")=="cpu"
          and manifest.get("formula")==base.FORMULA and manifest.get("official_train_sha")==trainsha
          and manifest.get("test_sha")==testsha and manifest.get("n")==len(ids)
          and manifest.get("sources")==base.sources(),"Need matching strict v15d_p2 CPU cache")
    verified_hash(a.test_v15a/"audit_gpu.json",manifest["gpu_audit_sha"])
    verified_hash(a.ngram_cache/"audit_ngram.json",manifest["ngram_audit_sha"])
    for folder,audit in [(a.test_v15a,"audit_gpu.json"),(a.ngram_cache,"audit_ngram.json")]:
        m=read(folder/audit)
        check(m["official_train_sha"]==trainsha and m["test_sha"]==testsha,"Audit data mismatch")
    z={}; c={}; w=[]; ch=[]
    for k in FOLDS:
        name=f"oof_{k}"; p=a.test_v15a/f"task_{name}.npz"
        verified_hash(p,manifest["gpu_cache_sha"][name])
        with np.load(p,allow_pickle=False) as f:
            check(np.array_equal(f["rows"],np.arange(len(ids))),"GPU row order mismatch")
            z[k]=f["base"]
            c[k]=mw.combine(z[k],f["windows"],f["unique"],f["lengths"],384)[mw.PRIMARY]
        for feature,dst in [("word2",w),("char34",ch)]:
            p=a.ngram_cache/f"{feature}_{name}.npz"
            verified_hash(p,manifest["ngram_cache_sha"][f"{feature}_{name}"])
            with np.load(p,allow_pickle=False) as f:
                score=f["scores"]
                check(score.shape==(len(ids),) and np.isfinite(score).all()
                      and 0<=float(f["replay_error"])<1e-4,"Invalid ngram cache")
                dst.append(score)
    w,ch=np.stack(w),np.stack(ch)
    y,p,q=base.ungated(z,c,w,ch)
    probcheck(p,q,len(ids))
    # Recompute, rather than blindly trust a saved ensemble tensor.
    path=a.base_pred/f"ensemble_{TAG}.npz"
    with np.load(path,allow_pickle=False) as f:
        check(np.array_equal(f["base_prob"],p) and np.array_equal(f["guard_ungated"],q)
              and np.array_equal(f["ungated_labels"],y),"V15D probability replay failed")
    check(read(a.base_pred/f"prediction_v15d_ungated_ensemble_{TAG}.json")==labels(ids,y),
          "V15D prediction/ID replay failed")
    return p,q,(w[0]+ch[0])/2.,dict(base_manifest_sha=sha_file(a.base_pred/"manifest.json"),
                                   base_prob_sha=sha_file(path))

def extra(root,cache,kind,trainsha,testsha,ids,pilot):
    cfg=read(root/"manifest.json"); ck=root/"task_oof_0.pt"
    check(cfg.get("source_manifest_sha")==digest(pilot)
          and cfg.get("architecture")=="qvo_lora_mean9_18_last"
          and sorted(cfg.get("training_groups",[]))==list(range(19200)),"Extra model training pool/architecture mismatch")
    if kind=="12c":
        summary=read(root/"training_summary.json")
        check(cfg.get("size")==8 and cfg.get("model_type")=="8B_NF4" and cfg.get("max_len")==1024
              and cfg.get("rank")==8 and cfg.get("quantization")=="nf4_double_quant_bfloat16"
              and cfg.get("train_sha")==trainsha and summary["signature"]==digest(cfg),
              "Expected completed V12C 8B NF4 1024")
        meta=read(cache/"manifest.json")
        context={k:v for k,v in meta.items() if k not in ("n","prediction_file","class_counts")}
        check(context.get("branch")=="v12c" and context.get("selection")=="best"
              and context.get("task")=="oof_0" and context.get("max_len")==1024
              and context.get("precision")==cfg["quantization"] and context.get("train_sha")==trainsha
              and context.get("checkpoint_sha")==sha_file(ck) and context.get("best_step")==summary["best_step"]
              and context.get("summary_sha")==sha_file(root/"training_summary.json"),"Wrong V12C cache/selection")
        sig=digest(context)
    elif kind=="8b":
        check(cfg.get("size")==8 and cfg.get("max_len")==384
              and cfg.get("quantization")=="nf4_double_quant_bfloat16","Expected V11C 8B NF4 384")
        meta=read(cache/"manifest.json")
        context={k:v for k,v in meta.items() if k not in ("n","prediction_file","class_counts")}
        check(context.get("task")=="oof_0" and context.get("precision")==cfg["quantization"]
              and context.get("checkpoint_sha")==sha_file(ck),"8B test checkpoint mismatch")
        sig=digest(context)
    else:
        check(cfg.get("size")==4 and cfg.get("model_type")=="4B_BF16" and cfg.get("max_len")==1024
              and cfg.get("train_sha")==trainsha and len(cfg.get("actual_train_groups",[]))==15160
              and len(cfg.get("inner_dev_groups",[]))==200 and not cfg.get("quantization"),
              "Expected V12B 4B BF16 1024 inner-best")
        summary=read(root/"training_summary.json")
        check(summary.get("signature")==digest(cfg),"V12B training not completed")
        meta=read(cache/"ensemble_0_manifest.json")
        context={k:v for k,v in meta.items() if k not in ("n","prediction_file","folds","fold_signatures")}
        check(meta.get("folds")==[0] and context.get("temperature")==2.0,"Expected 4B OOF0 only")
        sig=digest(dict(context,fold=0,ckpt_sha=sha_file(ck)))
        check(meta.get("fold_signatures")=={"0":sig},"4B checkpoint/cache mismatch")
    check(meta.get("n")==len(ids) and context.get("test_sha")==testsha
          and context.get("manifest_sha")==digest(cfg),"Extra manifest/test mismatch")
    path=cache/"logits_oof_0.npz"
    with np.load(path,allow_pickle=False) as f:
        check(str(f["signature"])==sig,"Extra prediction cache signature mismatch")
        logits=f["logits"]
        if kind=="12c":
            import hashlib
            check(str(f["content_sha"])==hashlib.sha256(logits.tobytes()).hexdigest(),"V12C logits damaged")
    check(logits.shape==(len(ids),3) and np.isfinite(logits).all(),"Invalid extra logits")
    check(read(cache/meta["prediction_file"])==labels(ids,logits.argmax(1)),
          "Extra inference prediction/ID replay failed")
    return logits,dict(manifest_sha=digest(cfg),checkpoint_sha=sha_file(ck),
                       logits_sha=sha_file(path),test_manifest_sha=digest(meta))

def combine(p0,q0,z8,z4,s,z12=None):
    n=len(s)
    branches=[(p0,q0)]
    for x in ((z8,z4) if z12 is None else (z8,z4,z12)):
        branches.append((softmax_t2(x),d.guarded_fusion(x,x,s,np.ones(n))))
    for p,q in branches:probcheck(p,q,n)
    p=np.mean([b[0] for b in branches],axis=0)
    q=np.mean([b[1] for b in branches],axis=0)
    probcheck(p,q,n)
    return final_labels(p,q),p,q

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path); p.add_argument("test",type=Path)
    for flag,default in [
        ("base-pred","rehearsal_v15d_audited"),("test-v15a","rehearsal_v15a_audited"),
        ("ngram-cache","rehearsal_ngram_audited"),("v11c","v11c_8b_nf4_full_mb1"),
        ("v12b","v12b_4b_1024_full"),("v11c-pred","test_v11c_oof0"),
        ("v12b-pred","test_v12b_oof0"),("pilot-dir","v8_lora_pilot"),
        ("v12c","v12c_8b_nf4_1024_full"),("v12c-pred","test_v12c_oof0"),("out","test_v16_fourway")]:
        p.add_argument("--"+flag,type=Path,default=Path(default))
    p.add_argument("--threeway",type=Path,help="Optional original V16 folder for exact label replay")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    protect=[a.v12c,a.v12c_pred,a.base_pred,a.test_v15a,a.ngram_cache,a.v11c,a.v12b,a.v11c_pred,a.v12b_pred,a.pilot_dir]
    check(a.out.resolve() not in {p.resolve() for p in protect},"Use separate output directory")
    check(a.train.resolve()!=a.test.resolve(),"Train/test files must differ")
    trainsha=sha_file(a.train);testsha=sha_file(a.test);pilot=read(a.pilot_dir/"manifest.json")
    check(pilot["patch_manifest"]["train_sha256"]==trainsha,"Official train SHA mismatch")
    rows=read(a.test)
    check(isinstance(rows,list) and bool(rows) and all(isinstance(r,dict) and
          type(r.get("id")) in (str,int) and isinstance(r.get("text"),str) for r in rows),"Invalid test records")
    ids=[r["id"] for r in rows];check(len(set(ids))==len(ids),"Duplicate test IDs")
    p0,q0,s,base_audit=baseline(a,trainsha,testsha,ids)
    z8,a8=extra(a.v11c,a.v11c_pred,"8b",trainsha,testsha,ids,pilot)
    z4,a4=extra(a.v12b,a.v12b_pred,"4b",trainsha,testsha,ids,pilot)
    z12,a12=extra(a.v12c,a.v12c_pred,"12c",trainsha,testsha,ids,pilot)
    m4,m8=[read(r/"manifest.json") for r in (a.v12b,a.v12c)]
    for key in ("actual_train_groups","inner_dev_groups","outer_groups","audit_sha","style_sha"):
        check(m4[key]==m8[key],"V12B/C split mismatch: "+key)
    y3,_,_=combine(p0,q0,z8,z4,s)
    y,p,q=combine(p0,q0,z8,z4,s,z12)
    check(np.array_equal(y==1,p.argmax(1)==1),"LGT route mismatch")
    print("Changed vs replayed three-way:",int((y3!=y).sum()),"/",len(y)," (unlabeled)")
    if a.threeway:
        check(read(a.threeway/"prediction_v16_threeway.json")==labels(ids,y3),"Original V16 mismatch")
    if a.check:
        print("Four-way replay / provenance / probability checks passed; no output.")
        return
    cfg=dict(version=VERSION,formula=FORMULA,script_sha=sha_file(Path(__file__)),
             official_train_sha=trainsha,test_sha=testsha,n=len(ids),
             baseline=base_audit,v11c=a8,v12b=a4,v12c=a12)
    ensure_output(a.out,cfg)
    dst=a.out/"prediction_v16_fourway.json"
    json_save(dst,labels(ids,y))
    d.write_zip(dst.with_suffix(".zip"),dst)
    npz_save(a.out/"ensemble_fourway.npz",base_prob=p,guard_ungated=q,labels=y)
    print("Verified submission:",dst.with_suffix(".zip"),flush=True)

if __name__=="__main__":
    main()
