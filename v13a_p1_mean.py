"""V13A Full Mean W2: reuse Word2 P1 caches; fit only Char34, CPU only.
Requires v13a_p1_word2.py + v13a_ngram_fusion.py in the same folder.
python -u v13a_p1_mean.py train.json testp1.json --check
python -u v13a_p1_mean.py train.json testp1.json
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse
import gc
import hashlib
import time
from pathlib import Path
import numpy as np
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.svm import LinearSVC
from v13a_ngram_fusion import context,split,texts,read,digest,check
from v13a_p1_word2 import (FOLDS,TAG,BITS,WEIGHT,TEMP,VERSION,
    sha_file,json_save,npz_save,softmax_t2,fuse_fold,final_labels,load_test_cache)

def array_sha(a):
    return None if a is None else hashlib.sha256(a.tobytes()).hexdigest()

def fit_char34(data,tr,va,test_texts,replay):
    # Exact V13A Full char34 configuration.
    vec=HashingVectorizer(analyzer="char",ngram_range=(3,4),lowercase=False,
        n_features=2**BITS,alternate_sign=False,norm=None,dtype=np.float32)
    tf=TfidfTransformer(sublinear_tf=True)
    x=tf.fit_transform(vec.transform(texts(data,tr,(0,2))))
    clf=LinearSVC(C=2,dual=True,random_state=2027,max_iter=3000)
    clf.fit(x,np.tile([0,1],len(tr)))
    del x
    gc.collect()
    err=None
    if replay is not None:
        v=clf.decision_function(tf.transform(vec.transform(texts(data,va,(0,1,2)))))
        err=float(np.max(np.abs(v-replay)))
        check(err<1e-4,"Char34 validation replay mismatch: "+str(err))
        print(f"Char34 validation replay max_abs_diff={err:.8f}",flush=True)
    return clf.decision_function(tf.transform(vec.transform(test_texts))),err

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("test",type=Path)
    for flag,default in [("v9c","v9c_4b_full"),("pilot-dir","v8_lora_pilot"),
        ("audit","audit.csv"),("style","style_oof.csv"),("test-cache","test_v9c"),
        ("full-dir","v13a_full"),("word2-dir","test_v13a_full"),("out","test_v13a_mean")]:
        p.add_argument("--"+flag,type=Path,default=Path(default))
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    check(a.word2_dir.resolve()!=a.out.resolve(),"Use a new output directory to preserve Word2")
    a.standalone=False
    data=read(a.train)
    ctx=context(a,data)
    records=read(a.test)
    check(isinstance(records,list) and len(records)==3000,"Expected 3000 P1 records")
    check(all(isinstance(r,dict) and isinstance(r.get("text"),str)
              and isinstance(r.get("id"),(str,int)) for r in records),"Invalid test records")
    ids=[r["id"] for r in records]
    check(len(set(ids))==len(ids),"Duplicate IDs")
    tt=[r["text"] for r in records]
    vm,logits,base=load_test_cache(a,ctx,records)
    old=read(a.word2_dir/"manifest.json")
    expected=dict(version=VERSION,mode="full_word2_w2",bits=BITS,weight=WEIGHT,
        temperature=TEMP,sklearn=sklearn.__version__,numpy=np.__version__,
        train_sha=sha_file(a.train),test_sha=vm["test_sha"],v9c_manifest_sha=vm["manifest_sha"],
        fold_signatures=vm["fold_signatures"],folds=list(FOLDS))
    check(old==expected,"Word2 cache configuration differs from current environment/data")
    tasks={}
    word_fused=[]
    for k in FOLDS:
        t=f"oof_{k}"
        tr,va,*_=split(a,ctx,t,len(data))
        tr=np.random.default_rng(2027).permutation(tr)
        check(not np.intersect1d(tr,va).size,"Group leakage")
        rp=a.full_dir/f"{t}_g0_b21_word2-char34"/"signals.npz"
        wr=cr=None
        if rp.is_file():
            with np.load(rp,allow_pickle=False) as z:
                check(np.array_equal(z["train_groups"],tr),"V13A training group mismatch")
                check(np.array_equal(z["rows"],(va[:,None]*3+np.arange(3)).ravel()),"V13A held rows mismatch")
                wr=z["word2"]
                cr=z["char34"]
            check(all(x.shape==(3*len(va),) and np.isfinite(x).all() for x in (wr,cr)),"Invalid validation replay")
        word_sig=digest(dict(old,fold=k,train_groups=tr.tolist(),replay_sha=array_sha(wr)))
        wp=a.word2_dir/f"word2_oof_{k}.npz"
        with np.load(wp,allow_pickle=False) as z:
            check(str(z["signature"])==word_sig,"Word2 cache signature mismatch: "+str(wp))
            ws=z["scores"]
        check(ws.shape==(len(records),) and np.isfinite(ws).all(),"Invalid Word2 scores")
        word_fused.append(fuse_fold(logits[k],ws))
        tasks[k]=(tr,va,ws,word_sig,cr)
        print(t,"train groups",len(tr),"Word2 reused; Char34 replay",cr is not None,flush=True)
    word_y=final_labels(base,np.mean(word_fused,axis=0))
    check(read(a.word2_dir/f"prediction_v13a_full_word2_w2_ensemble_{TAG}.json")==
          [dict(id=i,label=int(y)) for i,y in zip(ids,word_y)],"Cannot reproduce Word2 W2 prediction")
    print("Five-fold Word2 W2 prediction reproduced exactly.",flush=True)
    if a.check:
        print("Check passed; no fitting or output.",flush=True)
        return
    cfg=dict(old,mode="full_mean_w2",mean_features=["word2","char34"],
             word2_manifest_sha=digest(old))
    a.out.mkdir(parents=True,exist_ok=True)
    mp=a.out/"manifest.json"
    if mp.exists():check(read(mp)==cfg,"Mean output configuration changed; use a new --out")
    else:
        check(not list(a.out.glob("char34_oof_*.npz")),"Char34 cache missing manifest")
        json_save(mp,cfg)
    fused=[]
    word=[]
    char=[]
    diag=[]
    for k,(tr,va,ws,word_sig,cr) in tasks.items():
        start=time.perf_counter()
        sig=digest(dict(cfg,fold=k,train_groups=tr.tolist(),
            word2_signature=word_sig,word2_scores_sha=array_sha(ws),replay_sha=array_sha(cr)))
        cp=a.out/f"char34_oof_{k}.npz"
        if cp.exists():
            with np.load(cp,allow_pickle=False) as z:
                check(str(z["signature"])==sig,"Char34 cache mismatch: "+str(cp))
                cs=z["scores"]
                er=float(z["replay_error"])
            print("Reuse",cp,flush=True)
        else:
            cs,error=fit_char34(data,tr,va,tt,cr)
            er=np.nan if error is None else error
            npz_save(cp,signature=sig,scores=cs,replay_error=er)
        check(cs.shape==(len(records),) and np.isfinite(cs).all(),"Invalid Char34 scores")
        # Equal average of RAW signed SVM scores, followed by W2 and clipping.
        mean=(ws+cs)/2.
        fused.append(fuse_fold(logits[k],mean))
        word.append(ws);char.append(cs)
        diag.append(dict(fold=k,train_groups=int(len(tr)),
            replay_max_abs_diff=None if not np.isfinite(er) else er))
        print(f"Fold {k} complete, elapsed={time.perf_counter()-start:.1f}s",flush=True)
        gc.collect()
    avg=np.mean(fused,axis=0)
    y=final_labels(base,avg)
    y0=base.argmax(1)
    dest=a.out/f"prediction_v13a_full_mean_w2_ensemble_{TAG}.json"
    json_save(dest,[dict(id=i,label=int(v)) for i,v in zip(ids,y)])
    npz_save(a.out/"fusion_probabilities.npz",base=base,fused=avg,word2_scores=np.stack(word),
             char34_scores=np.stack(char),labels=y)
    json_save(a.out/"diagnostics.json",dict(n=len(ids),changed_vs_v9c=int((y!=y0).sum()),
        changed_vs_word2=int((y!=word_y).sum()),HWT_to_HLT=int(((word_y==0)&(y==2)).sum()),
        HLT_to_HWT=int(((word_y==2)&(y==0)).sum()),LGT_changed=0,
        baseline_counts=np.bincount(y0,minlength=3).tolist(),word2_counts=np.bincount(word_y,minlength=3).tolist(),
        mean_counts=np.bincount(y,minlength=3).tolist(),folds=diag))
    print("Changed vs Word2:",int((y!=word_y).sum()),flush=True)
    print("SUBMIT:",dest,flush=True)
if __name__=="__main__":main()
