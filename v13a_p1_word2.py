"""V13A Full Word2 W2, CPU-only P1 inference with cached V9C logits.

Place beside v13a_ngram_fusion.py. No GPU or new backbone needed.
python -u v13a_p1_word2.py train.json testp1.json --check
python -u v13a_p1_word2.py train.json testp1.json
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import sklearn
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.svm import LinearSVC
from v13a_ngram_fusion import context,split,texts,read,digest,check

FOLDS=tuple(range(5))
TAG="0-1-2-3-4"
BITS=21
WEIGHT=2.0
TEMP=2.0
PATTERN=r"(?u)[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+|[^\w\s]"
BASE_CONTEXT=("version","test_sha","model","manifest_sha","device","batch",
              "torch","transformers","temperature")
VERSION=1

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def json_save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)

def npz_save(path,**fields):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,**fields)
    tmp.replace(path)

def softmax_t2(x):
    p=np.asarray(x,dtype=np.float64)/TEMP
    p-=p.max(axis=1,keepdims=True)
    p=np.exp(p)
    return p/p.sum(axis=1,keepdims=True)

def fuse_fold(z,s):
    # Adjust RAW logit margin first, then temperature-scale the conditional
    # HLT probability. Keep the original LGT probability and HWT+HLT mass.
    z=np.asarray(z,dtype=np.float64)
    s=np.asarray(s,dtype=np.float64)
    check(z.shape==(len(s),3) and np.isfinite(s).all(),"Invalid fusion scores")
    p=softmax_t2(z)
    mass=p[:,0]+p[:,2]
    m=z[:,2]-z[:,0]+WEIGHT*np.clip(s,-2.,2.)
    q=expit(m/TEMP)
    out=p.copy()
    out[:,0]=mass*(1.-q)
    out[:,2]=mass*q
    check(np.allclose(out.sum(1),1.) and np.array_equal(out[:,1],p[:,1]),
          "Probability invariant failed")
    return out

def final_labels(base,fused):
    # Match the held-out experiment: only HWT/HLT classifications can change.
    y0=base.argmax(1)
    y=np.where(y0==1,1,np.where(fused[:,2]>fused[:,0],2,0))
    check(np.array_equal(y==1,y0==1),"LGT labels changed")
    return y

def load_test_cache(args,ctx,records):
    cfg=ctx[0]
    m=read(args.test_cache/f"ensemble_{TAG}_manifest.json")
    check(m["folds"]==list(FOLDS),"Need the complete V9C five-fold ensemble")
    check(m["n"]==len(records) and m["test_sha"]==sha_file(args.test),
          "Test JSON differs from the one used for V9C")
    check(m["manifest_sha"]==digest(cfg),"V9C manifest changed")
    check(float(m["temperature"])==TEMP,"Expected V9C temperature 2")
    meta={k:m[k] for k in BASE_CONTEXT}
    logits={}
    for k in FOLDS:
        ck=args.v9c/f"task_oof_{k}.pt"
        sig=digest(dict(meta,fold=k,ckpt_sha=sha_file(ck)))
        check(m["fold_signatures"][str(k)]==sig,"Checkpoint hash mismatch for fold "+str(k))
        with np.load(args.test_cache/f"logits_oof_{k}.npz",allow_pickle=False) as f:
            check(str(f["signature"])==sig,"Test cache signature mismatch")
            z=f["logits"]
        check(z.shape==(len(records),3) and np.isfinite(z).all(),"Invalid test logits")
        logits[k]=z
    base=np.mean([softmax_t2(logits[k]) for k in FOLDS],axis=0)
    ids=[r["id"] for r in records]
    expected=[dict(id=i,label=int(y)) for i,y in zip(ids,base.argmax(1))]
    check(read(args.test_cache/f"prediction_ensemble_{TAG}.json")==expected,
          "Cannot reproduce the V9C baseline prediction or ID order")
    print("V9C five-fold baseline reproduced exactly.",flush=True)
    return m,logits,base

def fit_word2(data,tr,va,test_texts,replay):
    # Same fit, same order, same tokenizer and hashing as V13A Full.
    vec=HashingVectorizer(n_features=2**BITS,alternate_sign=False,norm=None,
                        dtype=np.float32,analyzer="word",token_pattern=PATTERN,
                        ngram_range=(2,2))
    tf=TfidfTransformer(sublinear_tf=True)
    x=tf.fit_transform(vec.transform(texts(data,tr,(0,2))))
    clf=LinearSVC(C=2,dual=True,random_state=2027,max_iter=3000)
    clf.fit(x,np.tile([0,1],len(tr)))
    del x
    gc.collect()
    error=None
    if replay is not None:
        v=clf.decision_function(tf.transform(vec.transform(texts(data,va,(0,1,2)))))
        error=float(np.max(np.abs(v-replay)))
        check(error<1e-4,"Word2 validation replay mismatch: "+str(error))
        print(f"Validation replay max_abs_diff={error:.8f}",flush=True)
    return clf.decision_function(tf.transform(vec.transform(test_texts))),error

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("test",type=Path)
    p.add_argument("--v9c",type=Path,default=Path("v9c_4b_full"))
    p.add_argument("--pilot-dir",type=Path,default=Path("v8_lora_pilot"))
    p.add_argument("--audit",type=Path,default=Path("audit.csv"))
    p.add_argument("--style",type=Path,default=Path("style_oof.csv"))
    p.add_argument("--test-cache",type=Path,default=Path("test_v9c"))
    p.add_argument("--full-dir",type=Path,default=Path("v13a_full"))
    p.add_argument("--out",type=Path,default=Path("test_v13a_full"))
    p.add_argument("--check",action="store_true",help="Verify all data and caches, no fitting")
    a=p.parse_args()
    a.standalone=False
    data=read(a.train)
    ctx=context(a,data)
    records=read(a.test)
    check(isinstance(records,list) and len(records)==3000,"Expected 3000 P1 records")
    check(all(isinstance(r,dict) and "id" in r and isinstance(r.get("text"),str)
              and isinstance(r["id"],(str,int)) for r in records),"Invalid P1 record")
    ids=[r["id"] for r in records]
    check(len(set(ids))==len(ids),"Duplicate test IDs")
    tt=[r["text"] for r in records]
    vm,logits,base=load_test_cache(a,ctx,records)
    tasks={}
    for k in FOLDS:
        t=f"oof_{k}"
        tr,va,*_=split(a,ctx,t,len(data))
        tr=np.random.default_rng(2027).permutation(tr)
        check(not np.intersect1d(tr,va).size,"Group leakage")
        # Validate the exact Full training groups and replay original held scores
        # where the optional local V13A Full signals are available.
        cache=a.full_dir/f"{t}_g0_b21_word2-char34"/"signals.npz"
        replay=None
        if cache.is_file():
            with np.load(cache,allow_pickle=False) as z:
                check(np.array_equal(z["train_groups"],tr),"V13A training order mismatch")
                check(np.array_equal(z["rows"],(va[:,None]*3+np.arange(3)).ravel()),"V13A held rows mismatch")
                replay=z["word2"]
            check(replay.shape==(3*len(va),) and np.isfinite(replay).all(),"Invalid validation replay")
        print(t,"train groups",len(tr),"validation replay available",replay is not None,flush=True)
        tasks[k]=(tr,va,replay)
    if a.check:
        print("Check passed; no fitting or prediction output.",flush=True)
        return
    config=dict(version=VERSION,mode="full_word2_w2",bits=BITS,weight=WEIGHT,
                temperature=TEMP,sklearn=sklearn.__version__,numpy=np.__version__,
                train_sha=sha_file(a.train),test_sha=vm["test_sha"],v9c_manifest_sha=vm["manifest_sha"],
                fold_signatures=vm["fold_signatures"],folds=list(FOLDS))
    a.out.mkdir(parents=True,exist_ok=True)
    mp=a.out/"manifest.json"
    if mp.exists():check(read(mp)==config,"Output configuration changed; choose a new --out")
    else:
        check(not list(a.out.glob("word2_oof_*.npz")),"Output cache lacks manifest")
        json_save(mp,config)
    fused=[]
    signals=[]
    diag=[]
    for k,(tr,va,replay) in tasks.items():
        start=time.perf_counter()
        sig=digest(dict(config,fold=k,train_groups=tr.tolist(),
                          replay_sha=None if replay is None else hashlib.sha256(replay.tobytes()).hexdigest()))
        path=a.out/f"word2_oof_{k}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                check(str(f["signature"])==sig,"Word2 cache mismatch: "+str(path))
                s=f["scores"]
                err=float(f["replay_error"])
            print("Reuse",path,flush=True)
        else:
            s,err0=fit_word2(data,tr,va,tt,replay)
            err=np.nan if err0 is None else err0
            npz_save(path,signature=sig,scores=s,replay_error=err)
        check(s.shape==(len(records),) and np.isfinite(s).all(),"Invalid test Word2 scores")
        z=logits[k]
        f=fuse_fold(z,s)
        fused.append(f);signals.append(s)
        b=softmax_t2(z)
        n_changed=int(np.sum(final_labels(b,f)!=b.argmax(1)))
        diag.append(dict(fold=k,train_groups=int(len(tr)),changed=n_changed,
                         replay_max_abs_diff=None if not np.isfinite(err) else err))
        print(f"Fold {k}: changed={n_changed}, elapsed={time.perf_counter()-start:.1f}s",flush=True)
        gc.collect()
    avg=np.mean(fused,axis=0)
    y=final_labels(base,avg)
    y0=base.argmax(1)
    output=a.out/f"prediction_v13a_full_word2_w2_ensemble_{TAG}.json"
    json_save(output,[dict(id=i,label=int(label)) for i,label in zip(ids,y)])
    npz_save(a.out/"fusion_probabilities.npz",base=base,fused=avg,word2_scores=np.stack(signals),labels=y)
    report=dict(n=len(ids),changed=int((y!=y0).sum()),HWT_to_HLT=int(((y0==0)&(y==2)).sum()),
                HLT_to_HWT=int(((y0==2)&(y==0)).sum()),LGT_changed=0,
                baseline_counts=np.bincount(y0,minlength=3).tolist(),
                fused_counts=np.bincount(y,minlength=3).tolist(),folds=diag)
    json_save(a.out/"diagnostics.json",report)
    print(json.dumps(report,indent=2),flush=True)
    print("SUBMIT:",output,flush=True)

if __name__=="__main__":main()
