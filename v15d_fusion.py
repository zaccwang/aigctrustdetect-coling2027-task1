"""V15D: preserve V9C LGT routing and combine V15A C + V13A Mean W2.
Two fixed ablations: ungated and hard language gate (confidence >= 0.9,
language present in the corresponding training fold). CPU only.

python -m pip install langdetect
python -u v15d_fusion.py train.json
python -u v15d_fusion.py train.json --test testp1.json
For a new test set, first run the existing GPU V15A --fresh-baseline into a
separate directory, then use:
python -u v15d_fusion.py train.json --test testp2.json --new-test --test-v15a test_v15a_p2
No P1 labels, no test-derived fit, no cross-document test statistics for gating.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
import v15bc_fusion as bc
import v15a_multiwindow_inference as mw
from v13d_language_fusion import (common_args, start, local_task, metric, save_csv,
                                  ensure_output, p1_inputs, lang_detector, weights, TRAIN_LANGS)
from v13a_ngram_fusion import check, read, digest
from v13a_p1_word2 import (FOLDS, TAG, TEMP, WEIGHT, BITS, sha_file, softmax_t2,
                           final_labels, json_save, npz_save, fit_word2)
from v13a_p1_mean import fit_char34, array_sha

VERSION = 1
D = "V15D_ungated"
G = "V15D_language_hard"
ARMS = (*bc.ARMS, D, G)
POLICY = dict(bc.POLICY, V15D="V9C LGT route/probability; C HLT-HWT raw margin + W2 Mean",
              gate="hard: detected language in training-fold languages and probability >= 0.9",
              gate_fallback="V15B", detector_seed=2027)


def guarded_fusion(base, c, s, g):
    """Use original LGT mass; convert conditional HWT/HLT margin at T=2."""
    base, c, s, g = map(np.asarray, (base,c,s,g))
    check(base.shape == c.shape == (len(s),3) and s.shape == g.shape == (len(base),)
          and np.isfinite(s).all() and np.isin(g,[0.,1.]).all(), "Invalid V15D inputs")
    original = softmax_t2(base)
    fallback = bc.guard_fold(base,c)
    m = c[:,2].astype(float) - c[:,0].astype(float) + WEIGHT*np.clip(s,-2.,2.)*g
    q = expit(m/TEMP)
    mass = original[:,0] + original[:,2]
    f = original.copy()
    f[:,0] = mass*(1-q)
    f[:,2] = mass*q
    f[g==0] = fallback[g==0]  # exactly V15B when gate is off
    check(np.array_equal(f[:,1],original[:,1]) and np.allclose(f.sum(1),1.)
          and np.isfinite(f).all(), "V15D probability invariant failed")
    return f


def detection_values(detector, texts):
    found = [detector(t) for t in texts]
    langs, conf = zip(*found)
    return np.asarray(langs), np.asarray(conf, dtype=float)


def fold_preds(base,c,s,g):
    p = bc.predict_fold(base,c,s)
    p0 = softmax_t2(base)
    p[D] = final_labels(p0,guarded_fusion(base,c,s,np.ones_like(g)))
    p[G] = final_labels(p0,guarded_fusion(base,c,s,g))
    check(np.array_equal(p[D]==1,p[bc.BASE]==1) and np.array_equal(p[G]==1,p[bc.BASE]==1),
          "V15D LGT routing changed")
    check(np.array_equal(p[G][g==0],p[bc.GUARD][g==0]),"Gate fallback differs from V15B")
    return p


def config(a,ctx,meta,tasks,version):
    return dict(version=VERSION,mode="validation",policy=POLICY,detector="langdetect",
                detector_version=version,
                source=bc.validation_config(a,ctx,meta,tasks))


def verify_controls(a,scores):
    refpath=a.bc_dir/"fusion_scores.csv"
    check(refpath.is_file(),"Run V15BC five-fold validation first: missing "+str(refpath))
    old=pd.read_csv(refpath)
    df=pd.DataFrame(scores)
    cols=["macro","HWT","LGT","HLT","n","light_n","light_recall",
          "fixed","broken","changed","HWT_to_HLT","HLT_to_HWT"]
    for r in df[df.model.isin(bc.ARMS)].to_dict("records"):
        match=old[(old.task==r["task"])&(old.model==r["model"])]
        check(len(match)==1,"Missing V15BC reference: "+r["task"]+" "+r["model"])
        check(np.allclose(match.iloc[0][cols].to_numpy(dtype=float),
                           np.asarray([r[k] for k in cols],dtype=float),
                           rtol=0,atol=1e-10,equal_nan=True),
                "V15BC control mismatch: "+r["task"]+" "+r["model"])
    print("V9C/V13A/V15A/V15B/V15C local control scores reproduced exactly.",flush=True)


def validate(a,data,ctx,detect,version):
    meta=bc.check_manifest(a,ctx,a.v15a_dir,"validation")
    tasks=bc.available(a,ctx)
    check(set(bc.CORE_TASKS)<=set(tasks),"V15D requires all five OOF and three LOLO caches")
    items=mw.prepare(a,data,ctx,tasks)
    cfg=config(a,ctx,meta,tasks,version)
    blocks={}; audit=[]; detections={}
    for t in tasks:
        tr,va,rows,z,m,l,w,ch=local_task(a,data,ctx,t)
        item=items[t]
        check(np.array_equal(rows,item["rows"]) and np.array_equal(z.astype(np.float32),item["base"])
              and np.array_equal(m,item["rep"]) and np.array_equal(l,item["light"]),
              "Validation cache alignment mismatch: "+t)
        c,lengths=bc.load_c(a.v15a_dir,meta,t,item,rows,item["base"])
        seen=set(ctx[2][tr])&TRAIN_LANGS
        missing=[int(r) for r in rows if int(r) not in detections]
        if missing:
            detections.update(zip(missing,[detect(t) for t in mw.text_rows(data,missing)]))
        lang,conf=zip(*(detections[int(r)] for r in rows))
        lang=np.asarray(lang);conf=np.asarray(conf)
        g=weights(lang,conf,seen,"hard")
        pred=fold_preds(z,c,(w+ch)/2.,g)
        assigned=ctx[2][rows//3]
        for k in sorted(set(assigned)):
            q=(assigned==k)&m
            if q.any():
                audit.append(dict(task=t,group_language=k,n=int(q.sum()),
                    language_match=float((lang[q]==assigned[q]).mean()),
                    gate_on=int(g[q].sum()),gate_off=int((1-g[q]).sum()),
                    gate_on_rate=float(g[q].mean()),in_training=k in seen))
        blocks[t]=(rows,m,l,lengths,pred)
        print(t,"representative",int(m.sum()),"gate_on",int(g[m].sum()),flush=True)
    details=[]
    def report(name,names):
        rows,m,l,lengths=[np.concatenate([blocks[t][i] for t in names]) for i in range(4)]
        check(len(np.unique(rows))==len(rows),"Duplicate pooled rows")
        p={k:np.concatenate([blocks[t][4][k] for t in names]) for k in ARMS}
        y=rows%3;p0=p[bc.BASE];pb=p[bc.GUARD];pc=p[bc.COMBO]
        for subset,sel in {"all":np.ones(len(rows),bool),"short":lengths<=384,
                           "long":lengths>384,"385_768":(lengths>384)&(lengths<=768),
                           "769_1024":(lengths>768)&(lengths<=1024),"1025_plus":lengths>1024}.items():
            keep=m&sel
            if not keep.any():continue
            b=metric(name,bc.GUARD,rows,pb,p0,m,l,subset=sel)["macro"]
            c=metric(name,bc.COMBO,rows,pc,p0,m,l,subset=sel)["macro"]
            for arm,pred in p.items():
                out=metric(name,arm,rows,pred,p0,m,l,subset=sel,extra={"subset":subset})
                out.update(delta_vs_B=out["macro"]-b,delta_vs_C=out["macro"]-c,
                           fixed_vs_B=int((keep&(pb!=y)&(pred==y)).sum()),
                           broken_vs_B=int((keep&(pb==y)&(pred!=y)).sum()),
                           fixed_vs_C=int((keep&(pc!=y)&(pred==y)).sum()),
                           broken_vs_C=int((keep&(pc==y)&(pred!=y)).sum()),
                           lgt_route_changed_vs_V9C=int((keep&((pred==1)!=(p0==1))).sum()))
                details.append(out)
    for t in tasks:report(t,[t])
    for kind in ("oof","lolo"):
        ts=[t for t in tasks if t.startswith(kind+"_")]
        if len(ts)>1:report(kind+"_pooled_"+"+".join(t.split("_")[1] for t in ts),ts)
    scores=[r for r in details if r["subset"]=="all"]
    verify_controls(a,scores)
    if a.check:
        print("Validation checks passed; no files written.");return
    ensure_output(a.out,cfg)
    save_csv(a.out/"fusion_scores.csv",scores)
    save_csv(a.out/"fusion_details.csv",details)
    save_csv(a.out/"language_id_audit.csv",audit)
    print(pd.DataFrame(scores)[["task","model","n","macro","HWT","LGT","HLT",
        "delta_vs_B","delta_vs_C","fixed_vs_B","broken_vs_B","light_recall"]]
        .to_string(index=False,float_format="%.6f"),flush=True)


def test_records(a):
    records=read(a.test)
    check(isinstance(records,list) and bool(records) and all(isinstance(r,dict) and
          type(r.get("id")) in (str,int) and isinstance(r.get("text"),str) for r in records),
          "Expected nonempty JSON array with id/text")
    check(len({r["id"] for r in records})==len(records),"Duplicate test ID")
    return records


def fresh_meta(a,ctx):
    meta=read(a.test_v15a/"manifest.json")
    expected=dict(version=mw.VERSION,mode="test",train_sha=sha_file(a.train),
        test_sha=sha_file(a.test),audit_sha=sha_file(a.audit),style_sha=sha_file(a.style),
        v9c_manifest_sha=digest(ctx[0]),dtype="cuda_bf16",width=384,primary=mw.PRIMARY,
        c_weight=.5,temperature=2.,short_text_rule="exact_original",baseline="fresh")
    check(all(meta.get(k)==v for k,v in expected.items()),
          "Fresh V15A cache mismatch; use --fresh-baseline with matching test file and --output")
    return meta


def fresh_inputs(a,data,ctx,records,meta,items):
    """Read V15A fresh caches with no dependency on historical P1 logits."""
    all_z={};all_c={}
    for k in FOLDS:
        name=f"oof_{k}";item=items[name]
        result=mw.load_result(a.test_v15a/f"task_{name}.npz",
            mw.signature(dict(meta,task=name),item,None),np.arange(len(records)),None,384)
        all_z[k]=result["base"]
        all_c[k]=mw.combine(result["base"],result["windows"],result["unique"],
                             result["lengths"],384)[mw.PRIMARY]
    return all_z,all_c


def new_scores(a,data,ctx,records,meta):
    """Fit only official training split; replay previously cached held-out SVM scores.
    New test set may have any size. Write each fold/feature cache once.
    """
    cache=a.ngram_cache
    cfg=dict(version=VERSION,mode="new_test_ngram",train_sha=meta["train_sha"],
             test_sha=meta["test_sha"],v9c_manifest_sha=meta["v9c_manifest_sha"],
             sklearn=sklearn.__version__,numpy=np.__version__,bits=BITS,
             features=["word2","char34"],seed=2027,svm_C=2)
    ensure_output(cache,cfg)
    texts=[r["text"] for r in records]
    scores={"word2":[],"char34":[]}
    for k in FOLDS:
        tr,va,_,_,_,_,wr,cr=local_task(a,data,ctx,f"oof_{k}")
        check(not np.intersect1d(tr,va).size,"Group leakage")
        for feature,replay,fit in (("word2",wr,fit_word2),("char34",cr,fit_char34)):
            dest=cache/f"{feature}_oof_{k}.npz"
            sig=digest(dict(cfg,fold=k,feature=feature,train_groups=tr.tolist(),
                            replay_sha=array_sha(replay)))
            if dest.exists():
                with np.load(dest,allow_pickle=False) as q:
                    check(str(q["signature"])==sig,"N-gram cache signature mismatch: "+str(dest))
                    score=q["scores"];err=float(q["replay_error"])
            else:
                print("Fit official train only:",feature,k,"groups",len(tr),flush=True)
                score,err=fit(data,tr,va,texts,replay)
                check(err is not None and np.isfinite(err) and err<1e-4,"N-gram replay failed")
                check(score.shape==(len(records),) and np.isfinite(score).all(),"Bad score shape")
                npz_save(dest,signature=sig,scores=score,replay_error=np.asarray(err))
            check(score.shape==(len(records),) and np.isfinite(score).all() and
                  np.isfinite(err) and err<1e-4,"Invalid cached n-gram scores/replay")
            scores[feature].append(score)
    return np.stack(scores["word2"]),np.stack(scores["char34"])


def write_zip(dest,path):
    tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.write(path,arcname="prediction.json")
    with zipfile.ZipFile(tmp) as z:
        check(z.namelist()==["prediction.json"] and z.read("prediction.json")==path.read_bytes(),
              "ZIP contents mismatch")
    tmp.replace(dest)


def predict(a,data,ctx,detect,version):
    val=read(a.out/"manifest.json")
    meta_val=bc.check_manifest(a,ctx,a.v15a_dir,"validation")
    tasks=val["source"]["tasks"]
    check(set(bc.CORE_TASKS)<=set(tasks) and val==config(a,ctx,meta_val,tasks,version)
          and (a.out/"fusion_scores.csv").is_file(),
          "Complete matching V15D validation first")
    names=[f"oof_{k}" for k in FOLDS]
    items=mw.prepare(a,data,ctx,names)
    records=test_records(a)
    ids=[r["id"] for r in records]
    if a.new_test:
        meta=fresh_meta(a,ctx)
        z,c=fresh_inputs(a,data,ctx,records,meta,items)
        p0=np.mean([softmax_t2(z[k]) for k in FOLDS],axis=0)
    else:
        records,ids,vm,z,p0,w,ch=p1_inputs(a,data,ctx,need_mean=True)
        meta=bc.check_manifest(a,ctx,a.test_v15a,"test",vm["test_sha"])
        c={k:bc.load_c(a.test_v15a,meta,n,items[n],np.arange(len(ids)),
                      z[k].astype(np.float32))[0] for k,n in zip(FOLDS,names)}
    pc=np.mean([softmax_t2(c[k]) for k in FOLDS],axis=0)
    def labels(y):return [dict(id=i,label=int(j)) for i,j in zip(ids,y)]
    check(read(a.test_v15a/f"prediction_v15a_C_ensemble_{TAG}.json")==labels(pc.argmax(1)),
          "Cannot reproduce V15A C prediction or ID order")
    if a.check:
        print("All five V15A test caches verified; no fitting or prediction output.")
        if a.new_test:print("New-test n-gram caches will be fitted/replayed when run without --check.")
        return
    if a.new_test:w,ch=new_scores(a,data,ctx,records,meta)
    s=(w+ch)/2.
    lang,conf=detection_values(detect,[r["text"] for r in records])
    # Gate separately against each fold's actual training languages.
    gs=[]
    for k in FOLDS:
        tr,*_=local_task(a,data,ctx,f"oof_{k}")
        gs.append(weights(lang,conf,set(ctx[2][tr])&TRAIN_LANGS,"hard"))
    gs=np.stack(gs)
    pg=np.mean([bc.guard_fold(z[k],c[k]) for k in FOLDS],axis=0)
    pf=np.mean([bc.fuse_fold(c[k],s[k]) for k in FOLDS],axis=0)
    pu=np.mean([guarded_fusion(z[k],c[k],s[k],np.ones(len(ids))) for k in FOLDS],axis=0)
    ph=np.mean([guarded_fusion(z[k],c[k],s[k],gs[k]) for k in FOLDS],axis=0)
    yb=final_labels(p0,pg);yc=final_labels(pc,pf)
    yu=final_labels(p0,pu);yh=final_labels(p0,ph)
    off=(gs==0).all(0)
    check(np.array_equal(yh[off],yb[off]) and np.array_equal(yh==1,p0.argmax(1)==1)
          and np.array_equal(yu==1,p0.argmax(1)==1),"Ensemble guard/fallback invariant")
    check(np.allclose(pu[:,1],p0[:,1]) and np.allclose(ph[:,1],p0[:,1]),"LGT mass changed")
    cfg=dict(version=VERSION,mode="new_test" if a.new_test else "historical_p1",policy=POLICY,
             validation_sha=digest(val),detector_version=version,
             test_sha=meta["test_sha"],v15a_meta_sha=digest(meta),folds=list(FOLDS),
             v15a_cache_sha={n:sha_file(a.test_v15a/f"task_{n}.npz") for n in names},
             word2_sha=array_sha(w),char34_sha=array_sha(ch))
    ensure_output(a.pred_out,cfg)
    for slug,y in (("ungated",yu),("language_hard",yh)):
        stem=f"prediction_v15d_{slug}_ensemble_{TAG}"
        path=a.pred_out/(stem+".json")
        json_save(path,labels(y))
        write_zip(a.pred_out/(stem+".zip"),path)
        print("Candidate:",path,flush=True)
    npz_save(a.pred_out/f"ensemble_{TAG}.npz",base_prob=p0,guard_ungated=pu,guard_language=ph,
             gate=gs,ungated_labels=yu,language_hard_labels=yh)
    diag=[]
    for slug,y in (("V15B",yb),("V15C",yc),(D,yu),(G,yh)):
        diag.append(dict(model=slug,n=len(ids),changed_vs_V15B=int((y!=yb).sum()),
                         changed_vs_V15C=int((y!=yc).sum()),
                         lgt_route_changed_vs_V9C=int(((y==1)!=(p0.argmax(1)==1)).sum()),
                         all_folds_gate_off=int(off.sum())))
    save_csv(a.pred_out/"prediction_diagnostics.csv",diag)
    print(pd.DataFrame(diag).to_string(index=False),flush=True)
    print("Test diagnostics are changes only, not Macro-F1. No test-based tuning.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    common_args(p)
    p.add_argument("--v15a-dir",type=Path,default=Path("v15a_multiwindow"))
    p.add_argument("--test-v15a",type=Path)
    p.add_argument("--bc-dir",type=Path,default=Path("v15bc_fusion"))
    p.add_argument("--out",type=Path,default=Path("v15d_fusion"))
    p.add_argument("--pred-out",type=Path)
    p.add_argument("--ngram-cache",type=Path)
    p.add_argument("--new-test",action="store_true")
    a=p.parse_args()
    a.test_v15a=a.test_v15a or Path("test_v15a_p2" if a.new_test else "test_v15a")
    a.pred_out=a.pred_out or Path("test_v15d_p2" if a.new_test else "test_v15d")
    a.ngram_cache=a.ngram_cache or Path("v15d_new_test_ngram")
    check(not a.new_test or a.test is not None,"--new-test requires --test")
    check(not a.test or a.tasks is None,"Test requires all five folds; omit --tasks")
    inputs={p.resolve() for p in (a.v9c,a.pilot_dir,a.full_dir,a.test_cache,a.word2_dir,
                                  a.mean_dir,a.v15a_dir,a.test_v15a,a.bc_dir)}
    outputs=[p.resolve() for p in (a.out,a.pred_out,a.ngram_cache)]
    check(len(set(outputs))==len(outputs) and not inputs.intersection(outputs),
          "Use distinct output directories; never overwrite input caches")
    try:detect,version=lang_detector()
    except ImportError as e:raise SystemExit("Install langdetect: python -m pip install langdetect") from e
    now=time.perf_counter()
    data,ctx=start(a)
    if a.test:predict(a,data,ctx,detect,version)
    else:validate(a,data,ctx,detect,version)
    print(f"CPU elapsed: {time.perf_counter()-now:.1f}s",flush=True)


if __name__=="__main__":
    main()
