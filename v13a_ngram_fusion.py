"""V13A. CPU-only binary n-gram probe and V9C cached-logit evaluation.
python -u v13a_ngram_fusion.py train.json
python -u v13a_ngram_fusion.py train.json --tasks oof_0 lolo_de lolo_zh
python -u v13a_ngram_fusion.py train.json --standalone
Use --groups 0 for all eligible training groups. No P1 or GPU access.
Requires numpy, pandas, scipy, scikit-learn. No project imports.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse, json, hashlib, time, gc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, roc_auc_score

FIELDS=("human_written_text","llm_generated_text","llm_refined_text")
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def context(a,data):
    pilot=read(a.pilot_dir/"manifest.json")
    patch=pilot["patch_manifest"]
    cfg=read(a.v9c/"manifest.json")
    check(digest(pilot)==cfg["source_manifest_sha"],"V9C and V8 manifests disagree")
    check(hashlib.sha256(a.train.read_bytes()).hexdigest()==patch["train_sha256"],"train.json differs from pilot")
    audit=pd.read_csv(a.audit)
    style=pd.read_csv(a.style,usecols=["group_id","label","fold"])
    ids=[r["group_id"] for r in data]
    check(ids==list(audit.group_id) and np.array_equal(style.group_id,np.repeat(ids,3)),"group order mismatch")
    check(np.array_equal(style.label,np.arange(len(data)*3)%3),"label order mismatch")
    folds=style.fold.to_numpy()[::3]
    check(set(folds)==set(range(5)) and np.array_equal(style.fold,folds.repeat(3)),"invalid folds")
    check(audit.language.notna().all() and np.isfinite(audit.edit_R).all(),"invalid audit")
    rep=np.sort(np.random.default_rng(patch["seed"]).choice(len(data),patch["pilot"],replace=False))
    light=np.flatnonzero(audit.edit_R.to_numpy()<=.05)
    selected=np.union1d(rep,light)
    check(selected.tolist()==patch["selected"],"pilot sample mismatch")
    check(sorted(cfg["training_groups"])==list(range(len(data))),"expected full V9C manifest")
    return cfg,folds.astype(str),audit.language.astype(str).to_numpy(),rep,light,selected

def split(a,ctx,task,n):
    if a.standalone:
        idx=np.random.default_rng(2027).permutation(n)
        va=idx[:min(600,n//5)]
        return idx[len(va):],va,None,None,None
    cfg,folds,langs,rep,light,sel=ctx
    kind,h=task.split("_",1)
    check(kind in ("oof","lolo"),"expected oof_N or lolo_LANG")
    group=folds if kind=="oof" else langs
    check(h in group,"unknown split "+task)
    va=sel[group[sel]==h]
    tr=np.flatnonzero(group!=h)
    rows=(va[:,None]*3+np.arange(3)).ravel()
    with np.load(a.v9c/("task_"+task+".npz"),allow_pickle=False) as z:
        check(str(z["signature"])==digest(cfg),"V9C signature mismatch")
        check(np.array_equal(z["rows"],rows),"V9C held rows mismatch")
        logits=z["logits"].astype(float)
    check(logits.shape==(len(rows),3) and np.isfinite(logits).all(),"invalid logits")
    return tr,va,logits,np.isin(va,rep).repeat(3),np.isin(va,light).repeat(3)

def texts(data,groups,cols):
    for i in groups:
        for c in cols: yield data[i][FIELDS[c]]

def fit(data,tr,va,cols,mode,bits):
    opts=dict(analyzer="char",ngram_range=(3,4),lowercase=False)
    if mode=="char2": opts["ngram_range"]=(2,2)
    if mode in ("word2","lex2"):
        pattern=r"(?u)[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+"
        if mode=="word2": pattern+=r"|[^\w\s]"
        opts=dict(analyzer="word",token_pattern=pattern,ngram_range=(2,2))
    vec=HashingVectorizer(n_features=2**bits,alternate_sign=False,norm=None,dtype=np.float32,**opts)
    tf=TfidfTransformer(sublinear_tf=True)
    x=tf.fit_transform(vec.transform(texts(data,tr,(0,2))))
    model=LinearSVC(C=2,dual=True,random_state=2027,max_iter=3000)
    model.fit(x,np.tile([0,1],len(tr)))
    del x
    return model.decision_function(tf.transform(vec.transform(texts(data,va,cols))))

def report(task,va,logits,main,light,signals):
    y=np.tile([0,1,2],len(va))
    base=logits.argmax(1)
    margin=logits[:,2]-logits[:,0]
    results=[]
    def add(mode,w,s):
        # V9C decides LGT. Modify only the binary HLT-HWT logit margin.
        m=margin+w*np.clip(s,-2.,2.)
        pred=np.where(base==1,1,np.where(m>0,2,0))
        check(np.array_equal(pred[main]==1,base[main]==1),"LGT changed")
        f=f1_score(y[main],pred[main],labels=[0,1,2],average=None,zero_division=0)
        hl=light&(y==2)
        pair=main&(y!=1)
        fixed=int((main&(base!=y)&(pred==y)).sum())
        broken=int((main&(base==y)&(pred!=y)).sum())
        results.append(dict(task=task,model=mode,weight=w,n=int(main.sum()),macro=f.mean(),
            delta=f.mean()-results[0]["macro"] if results else 0.,fixed=fixed,broken=broken,
            changed=int((main&(base!=pred)).sum()),HWT=f[0],LGT=f[1],HLT=f[2],
            HWT_to_HLT=int((main&(y==0)&(pred==2)).sum()),
            HLT_to_HWT=int((main&(y==2)&(pred==0)).sum()),
            light_n=int(hl.sum()),light_recall=float((pred[hl]==2).mean()) if hl.any() else np.nan,
            auc=roc_auc_score(y[pair]==2,m[pair]),
            ngram_auc=roc_auc_score(y[pair]==2,s[pair]) if w else np.nan))
    add("V9C",0,np.zeros(len(y)))
    for mode,s in signals.items():
        for w in (.5,1.,2.): add(mode,w,s)
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("--v9c",type=Path,default=Path("v9c_4b_full"))
    p.add_argument("--pilot-dir",type=Path,default=Path("v8_lora_pilot"))
    p.add_argument("--style",type=Path,default=Path("style_oof.csv"))
    p.add_argument("--audit",type=Path,default=Path("audit.csv"))
    p.add_argument("--out",type=Path,default=Path("v13a_ngram"))
    p.add_argument("--tasks",nargs="+",default=["oof_0"])
    p.add_argument("--features",nargs="+",choices=["word2","lex2","char2","char34"],default=["word2","char34"])
    p.add_argument("--groups",type=int,default=2400)
    p.add_argument("--bits",type=int,choices=range(16,24),default=21)
    p.add_argument("--standalone",action="store_true")
    a=p.parse_args()
    check(a.groups>=0,"groups must be nonnegative")
    data=read(a.train)
    check(len(data)>=10 and len(set(r["group_id"] for r in data))==len(data),"invalid groups")
    ctx=None if a.standalone else context(a,data)
    tasks=["random"] if a.standalone else a.tasks
    cols=(0,2) if a.standalone else (0,1,2)
    saved=[]
    pooled={}
    for task in tasks:
        t=time.time()
        tr,va,lg,mainmask,light=split(a,ctx,task,len(data))
        tr=np.random.default_rng(2027).permutation(tr)[:a.groups or None]
        check(len(tr)>0 and len(va)>0 and not np.intersect1d(tr,va).size,"invalid held groups")
        out=a.out/("%s_g%d_b%d_%s"%(task,a.groups,a.bits,"-".join(a.features)))
        out.mkdir(parents=True,exist_ok=True)
        print(task,"train groups",len(tr),"valid groups",len(va),flush=True)
        signals={}
        for mode in a.features:
            signals[mode]=fit(data,tr,va,cols,mode,a.bits)
            gc.collect()
            print(mode,"done, elapsed %.1fs"%(time.time()-t),flush=True)
        if len(signals)>1: signals["mean"]=np.mean(list(signals.values()),axis=0)
        rows=(va[:,None]*3+np.array(cols)).ravel()
        np.savez_compressed(out/"signals.npz",rows=rows,train_groups=tr,**signals)
        if a.standalone:
            y=np.tile([0,1],len(va))
            res=[dict(model=k,binary_macro=f1_score(y,s>0,average="macro"),auc=roc_auc_score(y,s),
                hwt_fp=(s[::2]>0).mean(),hlt_recall=(s[1::2]>0).mean()) for k,s in signals.items()]
        else:
            res=report(task,va,lg,mainmask,light,signals)
            pooled.setdefault(task.split("_")[0],[]).append((va,lg,mainmask,light,signals))
        df=pd.DataFrame(res)
        df.to_csv(out/"scores.csv",index=False)
        print(df.to_string(index=False,float_format="%.6f"),flush=True)
        saved.extend(res)
    for kind,parts in pooled.items():
        if len(parts)<2:continue
        v,z,m,l=[np.concatenate([q[i] for q in parts]) for i in range(4)]
        check(len(np.unique(v))==len(v),"duplicate validation groups")
        s={k:np.concatenate([q[4][k] for q in parts]) for k in parts[0][4]}
        saved.extend(report(kind+"_pooled",v,z,m,l,s))
    name="standalone.csv" if a.standalone else "fusion_scores.csv"
    pd.DataFrame(saved).to_csv(a.out/name,index=False)
    print("Saved",a.out/name)
if __name__=="__main__":
    main()
