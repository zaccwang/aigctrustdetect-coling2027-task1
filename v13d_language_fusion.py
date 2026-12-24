"""V13D: independent-text language gating of V13A Mean W2, CPU only.
Requires v13a_ngram_fusion.py, v13a_p1_word2.py, v13a_p1_mean.py.
Validation: python -u v13d_language_fusion.py train.json
P1 (only after reviewing validation): add --test testp1.json --variant hard|soft
Language ID: pip install langdetect (offline pretrained language profiles).
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.metrics import f1_score
from v13a_ngram_fusion import context, split, read, digest, check, FIELDS
from v13a_p1_word2 import (FOLDS,TAG,BITS,WEIGHT,TEMP,VERSION,sha_file,json_save,
                           softmax_t2,fuse_fold,final_labels,load_test_cache)
from v13a_p1_mean import array_sha

V=1
KNOWN={"ar","de","en","fr","pt","zh","es","ru"}
LATIN={"de","en","fr","pt","es"}
TRAIN_LANGS={"ar","de","en","fr","pt","zh"}
POLICY={"hard":"seen language with confidence >= .9: W2, otherwise 0",
        "soft":"same, except confidently identified held-out Latin language: W1"}
DEFAULTS={"v9c":"v9c_4b_full","pilot-dir":"v8_lora_pilot","audit":"audit.csv",
          "style":"style_oof.csv","full-dir":"v13a_full","test-cache":"test_v9c",
          "word2-dir":"test_v13a_full","mean-dir":"test_v13a_mean"}

def common_args(p):
    p.add_argument("train",type=Path)
    for k,v in DEFAULTS.items():
        p.add_argument("--"+k,type=Path,default=Path(v))
    p.add_argument("--tasks",nargs="+",default=None,
                   help="Default: all common completed OOF/LOLO V9C and Full n-gram caches")
    p.add_argument("--test",type=Path)
    p.add_argument("--check",action="store_true")

def start(a):
    a.standalone=False
    data=read(a.train)
    ctx=context(a,data)
    return data,ctx

def tasks_available(a,ctx):
    all_tasks=[f"oof_{k}" for k in FOLDS]+["lolo_"+x for x in sorted(set(ctx[2]))]
    def exists(t):
        return (a.v9c/f"task_{t}.npz").is_file() and signal_path(a,t).is_file()
    tasks=a.tasks if a.tasks else [t for t in all_tasks if exists(t)]
    check(bool(tasks) and len(tasks)==len(set(tasks)) and all(t in all_tasks and exists(t) for t in tasks),
          "Missing/misaligned requested V9C or V13A Full tasks")
    return tasks

def signal_path(a,t):
    return a.full_dir/f"{t}_g0_b21_word2-char34"/"signals.npz"

def local_task(a,data,ctx,t):
    tr,va,z,main,light=split(a,ctx,t,len(data))
    tr=np.random.default_rng(2027).permutation(tr)
    rows=(va[:,None]*3+np.arange(3)).ravel()
    with np.load(signal_path(a,t),allow_pickle=False) as q:
        check(np.array_equal(q["rows"],rows) and np.array_equal(q["train_groups"],tr),
              "N-gram cache mismatch: "+t)
        ws,cs=q["word2"],q["char34"]
        mean=q["mean"] if "mean" in q else (ws+cs)/2.
    check(all(x.shape==(len(rows),) and np.isfinite(x).all() for x in (ws,cs,mean)), "Bad scores: "+t)
    check(np.allclose(mean,(ws+cs)/2.,rtol=1e-6,atol=1e-7),"Mean score mismatch")
    return tr,va,rows,z,main,light,ws,cs

def local_pred(z,s,g=1.):
    base=z.argmax(1)
    m=z[:,2]-z[:,0]+WEIGHT*np.clip(s,-2.,2.)*g
    return np.where(base==1,1,np.where(m>0,2,0))

def fused_prob(z,s,g):
    p=softmax_t2(z)
    mass=p[:,0]+p[:,2]
    m=z[:,2]-z[:,0]+WEIGHT*np.clip(s,-2.,2.)*g
    q=expit(m/TEMP)
    f=p.copy()
    f[:,0]=mass*(1-q)
    f[:,2]=mass*q
    check(np.isfinite(f).all() and np.allclose(f.sum(1),1.) and np.array_equal(p[:,1],f[:,1]),
          "Fusion invariant failed")
    return f

def metric(task,model,rows,pred,base,rep,light,extra=None,subset=None):
    y=rows%3
    main=np.asarray(rep,dtype=bool)
    l=np.asarray(light,dtype=bool)&(y==2)
    if subset is not None:
        main=main&subset;l=l&subset
    if not main.any():return None
    f=f1_score(y[main],pred[main],labels=[0,1,2],average=None,zero_division=0)
    b=f1_score(y[main],base[main],labels=[0,1,2],average="macro",zero_division=0)
    return dict(task=task,model=model,n=int(main.sum()),macro=float(f.mean()),delta=float(f.mean()-b),
                HWT=f[0],LGT=f[1],HLT=f[2],fixed=int((main&(base!=y)&(pred==y)).sum()),
                broken=int((main&(base==y)&(pred!=y)).sum()),
                changed=int((main&(pred!=base)).sum()),light_n=int(l.sum()),
                light_recall=float((pred[l]==2).mean()) if l.any() else np.nan,
                HWT_to_HLT=int((main&(y==0)&(pred==2)).sum()),
                HLT_to_HWT=int((main&(y==2)&(pred==0)).sum()),
                **(extra or {}))

def save_csv(path,rows):
    tmp=path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(path)

def ensure_output(out,config):
    out.mkdir(parents=True,exist_ok=True)
    m=out/"manifest.json"
    if m.exists():check(read(m)==config,"Changed configuration; use new output folder")
    else:
        check(not any(out.iterdir()),"Nonempty output folder without manifest")
        json_save(m,config)

def lang_detector():
    from langdetect import DetectorFactory,detect_langs,LangDetectException
    DetectorFactory.seed=2027
    version=importlib.metadata.version("langdetect")
    def lang(text):
        # Independent fixed character sampling. No corpus statistics or labels.
        s=text if len(text)<=3000 else text[:2000]+ "\n" + text[-1000:]
        try:r=detect_langs(s)
        except LangDetectException:return "unk",0.
        if not r:return "unk",0.
        x=max(r,key=lambda q:q.prob)
        name=x.lang.split("-")[0]
        return (name if name in KNOWN else "unk"),float(x.prob)
    return lang,version

def weights(lang,conf,seen,variant):
    lang=np.asarray(lang)
    conf=np.asarray(conf)
    eligible=(conf>=.9)&np.isin(lang,list(seen))
    g=eligible.astype(float)
    if variant=="soft":
        g[(~eligible)&(conf>=.9)&np.isin(lang,list(LATIN))]=.5
    else:check(variant=="hard","Unknown gate policy")
    # Russian and other unseen scripts never receive an n-gram correction.
    return g

def language_config(a,ctx,version,tasks):
    return dict(version=V,mode="language_gate_validation",v9c_manifest_sha=digest(ctx[0]),
                train_sha=sha_file(a.train),tasks=tasks,detector="langdetect",detector_version=version,
                seed=2027,confidence=.9,policies=POLICY)

def validate(a,data,ctx,lang,version):
    tasks=tasks_available(a,ctx)
    cfg=language_config(a,ctx,version,tasks)
    if a.check:
        for t in tasks:local_task(a,data,ctx,t)
        print("Check passed; tasks:",tasks,flush=True);return
    ensure_output(a.out,cfg)
    cache={};res=[];details=[];audit=[];pooled={}
    for t in tasks:
        tr,va,rows,z,m,l,ws,cs=local_task(a,data,ctx,t)
        seen=set(ctx[2][tr])&TRAIN_LANGS
        for r in rows:
            if int(r) not in cache:cache[int(r)]=lang(data[int(r)//3][FIELDS[int(r)%3]])
        detected,conf=zip(*(cache[int(r)] for r in rows))
        detected=np.asarray(detected);conf=np.asarray(conf)
        assigned=ctx[2][rows//3]
        yh=z.argmax(1);s=(ws+cs)/2.
        pred={"V9C":yh,"word2_w2":local_pred(z,ws),"mean_w2":local_pred(z,s)}
        for v in POLICY:
            g=weights(detected,conf,seen,v)
            pred[v]=local_pred(z,s,g)
            for k in sorted(set(assigned)):
                q=(assigned==k)&m
                if q.any():
                    audit.append(dict(task=t,group_language=k,n=int(q.sum()),policy=v,
                        language_match=float((detected[q]==assigned[q]).mean()),
                        mean_weight=float(g[q].mean()),off=int((g[q]==0).sum()),
                        low=int((g[q]==.5).sum()),full=int((g[q]==1).sum())))
        for v,p in pred.items():
            res.append(metric(t,v,rows,p,yh,m,l))
            for k in sorted(set(assigned)):
                row=metric(t,v,rows,p,yh,m,l,extra={"group_language":k},subset=assigned==k)
                if row:details.append(row)
        pooled.setdefault(t.split("_")[0],[]).append((rows,yh,m,l,pred,assigned))
        print(t,"seen",sorted(seen),"representative",int(m.sum()),flush=True)
    for kind,parts in pooled.items():
        rows,yh,m,l=[np.concatenate([q[i] for q in parts]) for i in range(4)]
        assigned=np.concatenate([q[5] for q in parts])
        check(len(np.unique(rows))==len(rows),"Duplicate pooled held rows")
        for v in parts[0][4]:
            p=np.concatenate([q[4][v] for q in parts])
            res.append(metric(kind+"_pooled",v,rows,p,yh,m,l))
            for k in sorted(set(assigned)):
                row=metric(kind+"_pooled",v,rows,p,yh,m,l,extra={"group_language":k},subset=assigned==k)
                if row:details.append(row)
    save_csv(a.out/"language_scores.csv",res)
    save_csv(a.out/"language_details.csv",details)
    save_csv(a.out/"language_id_audit.csv",audit)
    print(pd.DataFrame(res).to_string(index=False,float_format="%.6f"),flush=True)

def p1_inputs(a,data,ctx,need_mean=True):
    records=read(a.test)
    check(isinstance(records,list) and len(records)==3000 and all(isinstance(r,dict)
          and type(r.get("id")) in (str,int) and isinstance(r.get("text"),str) for r in records),"Expected 3000 P1 id/text")
    ids=[r["id"] for r in records]
    check(len(set(ids))==len(ids),"Duplicate P1 ID")
    vm,logits,base=load_test_cache(a,ctx,records)
    if not need_mean:return records,ids,vm,logits,base,None,None
    old=read(a.word2_dir/"manifest.json")
    exp=dict(version=VERSION,mode="full_word2_w2",bits=BITS,weight=WEIGHT,temperature=TEMP,
             sklearn=sklearn.__version__,numpy=np.__version__,train_sha=sha_file(a.train),
             test_sha=vm["test_sha"],v9c_manifest_sha=vm["manifest_sha"],
             fold_signatures=vm["fold_signatures"],folds=list(FOLDS))
    check(old==exp,"Word2 manifest mismatch")
    mc=dict(old,mode="full_mean_w2",mean_features=["word2","char34"],word2_manifest_sha=digest(old))
    check(read(a.mean_dir/"manifest.json")==mc,"Mean manifest mismatch")
    words=[];chars=[]
    for k in FOLDS:
        tr,va,rows,_,_,_,wr,cr=local_task(a,data,ctx,f"oof_{k}")
        wsig=digest(dict(old,fold=k,train_groups=tr.tolist(),replay_sha=array_sha(wr)))
        wp=a.word2_dir/f"word2_oof_{k}.npz"
        with np.load(wp,allow_pickle=False) as q:
            check(str(q["signature"])==wsig,"Word2 signature mismatch")
            ws=q["scores"]
        csig=digest(dict(mc,fold=k,train_groups=tr.tolist(),word2_signature=wsig,
                         word2_scores_sha=array_sha(ws),replay_sha=array_sha(cr)))
        with np.load(a.mean_dir/f"char34_oof_{k}.npz",allow_pickle=False) as q:
            check(str(q["signature"])==csig,"Char34 signature mismatch")
            cs=q["scores"]
        check(all(x.shape==(len(ids),) and np.isfinite(x).all() for x in (ws,cs)),"Invalid test signals")
        words.append(ws);chars.append(cs)
    words=np.stack(words);chars=np.stack(chars)
    for mode,s,root in [("word2",words,a.word2_dir),("mean",(words+chars)/2.,a.mean_dir)]:
        prob=np.mean([fuse_fold(logits[k],s[k]) for k in FOLDS],axis=0)
        pred=final_labels(base,prob)
        expected=[dict(id=i,label=int(y)) for i,y in zip(ids,pred)]
        check(read(root/f"prediction_v13a_full_{mode}_w2_ensemble_{TAG}.json")==expected,
              "Cannot reproduce "+mode+" P1 prediction")
    print("V9C / Word2 / Mean P1 predictions exactly reproduced.",flush=True)
    return records,ids,vm,logits,base,words,chars

def predict(a,data,ctx,lang,version):
    check(a.variant in POLICY,"Choose --variant hard or soft after local validation")
    vcfg=read(a.out/"manifest.json")
    check(vcfg==language_config(a,ctx,version,vcfg["tasks"]) and (a.out/"language_scores.csv").is_file(),
          "First complete matching local validation")
    records,ids,vm,z,base,w,c=p1_inputs(a,data,ctx)
    if a.check:print("P1 cache check passed.");return
    # The train set defines the seen languages. No test statistics used.
    seen=set(ctx[2])&TRAIN_LANGS
    detection=[lang(r["text"]) for r in records]
    detected,conf=zip(*detection)
    g=weights(detected,conf,seen,a.variant)
    s=(w+c)/2.
    f=np.mean([fused_prob(z[k],s[k],g) for k in FOLDS],axis=0)
    # Guarantee exact fallback even for numerical ties.
    f[g==0]=base[g==0]
    y=final_labels(base,f)
    original=final_labels(base,np.mean([fuse_fold(z[k],s[k]) for k in FOLDS],axis=0))
    # Must match V9C exactly on all zero-weight docs and preserve the LGT label.
    check(np.array_equal(y[g==0],base.argmax(1)[g==0]),"Zero gate invariant failed")
    out=a.pred_out
    cfg=dict(version=V,mode="language_gate_p1",variant=a.variant,validation_manifest_sha=digest(vcfg),
             test_sha=vm["test_sha"],v9c_manifest_sha=vm["manifest_sha"],fold_signatures=vm["fold_signatures"],
             seen=sorted(seen),mean_manifest_sha=digest(read(a.mean_dir/"manifest.json")))
    ensure_output(out,cfg)
    dest=out/f"prediction_v13d_{a.variant}_ensemble_{TAG}.json"
    json_save(dest,[dict(id=i,label=int(j)) for i,j in zip(ids,y)])
    # No per-language test statistics used to fit/select a rule.
    json_save(out/"diagnostics.json",dict(n=len(ids),changed_vs_v9c=int((y!=base.argmax(1)).sum()),
              changed_vs_mean=int((y!=original).sum()),lgt_changed=0))
    print("SUBMIT:",dest,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    common_args(p)
    p.add_argument("--out",type=Path,default=Path("v13d_language"))
    p.add_argument("--pred-out",type=Path,default=None)
    p.add_argument("--variant",choices=list(POLICY))
    a=p.parse_args()
    if a.pred_out is None:a.pred_out=Path("test_v13d_"+str(a.variant))
    data,ctx=start(a)
    lang,version=lang_detector()
    if a.test:predict(a,data,ctx,lang,version)
    else:validate(a,data,ctx,lang,version)
if __name__=="__main__":main()
