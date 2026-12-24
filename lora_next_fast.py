"""V8 follow-up: configurable micro-batch, resumable full-pool LoRA.
Keeps EXACT V8 validation groups and excludes the entire corresponding
CV fold / language from the expanded training pool. Reuses lora_pilot.py.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from scipy.special import softmax
from local_patch import get_context, frozen_base
from lora_pilot import rows_for, tasks_for, encode_texts, train_task, evaluate_tasks, fusion, SEED

VERSION=1
WEIGHTS=(2.,4.,8.)


def digest(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()


def context(args):
    patch=json.loads((args.patch_dir/"manifest.json").read_text(encoding="utf8"))
    args.out=args.patch_dir
    args.pilot=int(patch["pilot"])
    args.seed=int(patch["seed"])
    args.group_chunk=int(patch["group_chunk"])
    args.model=patch["model"]
    args.command="evaluate"
    ctx=get_context(args)
    old=json.loads((args.pilot_dir/"manifest.json").read_text(encoding="utf8"))
    if old["patch_manifest"]!=patch or old["model"]!=ctx[-1]:
        raise ValueError("V8 pilot and V7 manifest mismatch")
    return ctx,frozen_base(args,ctx),old


def load_task(path,valid,signature):
    with np.load(path,allow_pickle=False) as z:
        if str(z["signature"])!=signature or not np.array_equal(z["rows"],valid):
            raise ValueError(f"Cache mismatch {path}")
        pred=z["logits"]
    if pred.shape!=(len(valid),3) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid logits {path}")
    return pred


def expanded_pool(n,rep,light,count,seed=2028):
    if not len(rep)<=count<=n:
        raise ValueError("Training pool must contain at least the original random groups")
    remaining=np.setdiff1d(np.arange(n),rep)
    added=np.random.default_rng(seed).choice(remaining,count-len(rep),replace=False)
    return np.union1d(np.union1d(rep,added),light)


def expanded_tasks(d,a,selected,pool,all_splits):
    groups={"oof":d.fold.to_numpy()[::3],"lolo":a.language.to_numpy()}
    tasks=[]
    for split,held,old_train,valid in tasks_for(d,a,selected,all_splits):
        g=groups[split].astype(str)
        train=pool[g[pool]!=held]
        if not np.isin(old_train,train).all() or np.intersect1d(train,valid).size:
            raise ValueError("Expanded training pool failed group isolation")
        if np.any(g[train]==held) or not np.all(g[valid]==held):
            raise ValueError("Held-out fold/language appeared in training")
        tasks.append((split,held,train,valid))
    return tasks


def reconstruct_v6_logits(raw,baseline):
    # Preserve V6's HWT/HLT margin and original max(HWT,HLT)-LGT margin.
    # This gives V6 a 3-class score vector without fitting a calibrator.
    labels,margin,gate,corr,pred=baseline
    effective=margin+np.where(gate,corr,0.)
    high=np.maximum(raw[:,0],raw[:,2])
    s=np.column_stack((high-np.maximum(effective,0.),raw[:,1],
                      high-np.maximum(-effective,0.)))
    mismatch=s.argmax(1)!=pred
    # Resolve exact floating-point score ties without substantial logit shifts.
    if mismatch.any():
        rows=np.flatnonzero(mismatch)
        if np.any(s[rows,pred[rows]] < s[rows].max(1)-1e-10):
            raise ValueError("V6 3-class reconstruction failed")
        s[rows,pred[rows]]=np.nextafter(s[rows].max(1),np.inf)
    if not np.array_equal(s.argmax(1),pred):
        raise ValueError("V6 reconstruction mismatch")
    return s,effective


def metrics(y,ids,p,rep,light,edit):
    m=np.isin(ids,rows_for(rep))
    f=f1_score(y[ids][m],p[m],labels=[0,1,2],average=None,zero_division=0)
    recalls=[]
    for lo,hi in ((0.,.05),(.05,.2),(.2,.4)):
        if lo==0:
            z=np.isin(ids,3*light+2)
        else:
            z=m&(ids%3==2)&(edit[ids//3]>lo)&(edit[ids//3]<=hi)
        recalls.append(np.mean(p[z]==2) if z.any() else np.nan)
    return [int(m.sum()),float(f.mean()),*f,*recalls]


def run_fusion(args,ctx,baseline,old):
    from window_fusion import logits
    d,a,y,lengths,res,cfg,selected,rep,light,_=ctx
    edit=a.edit_R.to_numpy()
    tasks=tasks_for(d,a,selected,True)
    out=args.fusion_dir;out.mkdir(parents=True,exist_ok=True)
    details=[];summary=[]
    for split in ("oof","lolo"):
        style,ridge=res[split]
        raw=logits(style,ridge,lengths,cfg["blend"],float(cfg["gamma"]),float(cfg["hlt_bias"]))
        reconstructed,effective=reconstruct_v6_logits(raw,baseline[split])
        pred=baseline[split][-1]
        runs=[]
        for s,held,_,valid in tasks:
            if s!=split:continue
            ids=rows_for(valid)
            lg=load_task(args.pilot_dir/f"task_{s}_{held}.npz",ids,digest(old))
            runs.append((held,ids,lg))
        def record(held,ids,lg,dest):
            ref=pred[ids]
            psoft=softmax(lg,axis=1)
            variants=[("v6",0.,ref),("v8_binary",4.,fusion(ref,effective[ids],lg,4.)),
                      ("lora_only",0.,lg.argmax(1))]
            for w in WEIGHTS:
                variants.append(("three_class",w,(reconstructed[ids]+w*psoft).argmax(1)))
            m=np.isin(ids,rows_for(rep))
            for name,w,p in variants:
                old_lgt=ref[m]==1; new_lgt=p[m]==1
                dest.append([split,held,name,w,*metrics(y,ids,p,rep,light,edit),
                             int((p[m]!=ref[m]).sum()),int((old_lgt!=new_lgt).sum())])
        for held,ids,lg in runs:
            record(held,ids,lg,details)
        record("+".join(r[0] for r in runs),np.concatenate([r[1] for r in runs]),
               np.concatenate([r[2] for r in runs]),summary)
    cols=["split","held","model","weight","n","macro","HWT","LGT","HLT","recall_0_5_all",
          "recall_5_20","recall_20_40","changed","lgt_routing_changed"]
    scores=pd.DataFrame(summary,columns=cols)
    # Compare exact previously reported V8 binary fusion as a cache integrity check.
    old_scores=pd.read_csv(args.pilot_dir/"lora_scores.csv")
    for split in ("oof","lolo"):
        expected=old_scores[(old_scores.split==split)&(old_scores.model=="v6_lora")&
                            (old_scores.weight==4.)]
        actual=scores[(scores.split==split)&(scores.model=="v8_binary")]
        if len(expected)!=1 or abs(expected.macro.iloc[0]-actual.macro.iloc[0])>1e-8:
            raise ValueError(f"V8 score reference mismatch: {split}")
    scores.to_csv(out/"fusion_scores.csv",index=False)
    pd.DataFrame(details,columns=cols).to_csv(out/"fusion_details.csv",index=False)
    print(scores.to_string(index=False),flush=True)
    print("Share",out/"fusion_scores.csv",out/"fusion_details.csv",flush=True)


def compare_scale(args,ctx,baseline,old,completed,out):
    d,a,y,_,_,_,_,rep,light,_=ctx
    edit=a.edit_R.to_numpy()
    rows=[]
    def record(split,held,ids,small,big):
        _,margin,gate,corr,pred=baseline[split]
        effective=(margin+np.where(gate,corr,0.))[ids]
        ref=pred[ids]
        configs=[("v6",ref),("v8_small_only",small.argmax(1)),
                 ("v8_scaled_only",big.argmax(1)),
                 ("v8_small_fusion4",fusion(ref,effective,small,4.)),
                 ("v8_scaled_fusion4",fusion(ref,effective,big,4.))]
        for model,p in configs:
            rows.append([split,held,model,*metrics(y,ids,p,rep,light,edit)])
    small_runs=[]
    for split,held,ids,big in completed:
        small=load_task(args.pilot_dir/f"task_{split}_{held}.npz",ids,digest(old))
        record(split,held,ids,small,big)
        small_runs.append((split,held,ids,small,big))
    for split in ("oof","lolo"):
        runs=[r for r in small_runs if r[0]==split]
        if not runs:continue
        record(split,"all:"+ "+".join(r[1] for r in runs),
               np.concatenate([r[2] for r in runs]),np.concatenate([r[3] for r in runs]),
               np.concatenate([r[4] for r in runs]))
    tab=pd.DataFrame(rows,columns=["split","held","model","n","macro","HWT","LGT","HLT",
                                  "recall_0_5_all","recall_5_20","recall_20_40"])
    tab.to_csv(out/"scale_comparison.csv",index=False)
    print(tab[tab.held.str.startswith("all:")].to_string(index=False),flush=True)


def run_scale(args,ctx,baseline,old):
    import torch
    import transformers
    from transformers import AutoModel,AutoTokenizer
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    d,a,y,_,_,_,selected,rep,light,model=ctx
    # Inherit actual original V8 settings (including micro-batch/accumulation).
    # Allow execution-only overrides; keep the original effective batch size.
    requested_micro=args.micro_batch
    requested_accum=args.accum
    requested_no_checkpoint=args.no_checkpoint
    for k in ("epochs","max_len","rank","lr","micro_batch","accum"):
        setattr(args,k,old[k])
    args.no_checkpoint=not old["checkpoint"]
    if requested_micro is not None:
        args.micro_batch=requested_micro
    if requested_accum is not None:
        args.accum=requested_accum
    if requested_no_checkpoint is not None:
        args.no_checkpoint=requested_no_checkpoint
    if args.micro_batch<=0 or args.accum<=0:
        raise ValueError("Micro-batch and accumulation must be positive")
    if args.micro_batch*args.accum!=old["micro_batch"]*old["accum"]:
        raise ValueError("Keep the original effective batch size")
    execution=dict(micro_batch=args.micro_batch,accum=args.accum,
                   checkpoint=not args.no_checkpoint)
    original={k:old[k] for k in execution}
    changed=execution!=original
    if changed and args.scale_dir==Path("v82_lora_scale"):
        raise ValueError("Use a new --scale-dir for changed execution settings")
    print("Execution config:",execution,"effective batch:",
          args.micro_batch*args.accum,flush=True)
    pool=expanded_pool(len(a),rep,light,args.train_groups)
    tasks=expanded_tasks(d,a,selected,pool,args.all_splits)
    # First complete the three directly comparable prior pilot tasks.
    priority={("oof","0"):0,("lolo","de"):1,("lolo","zh"):2}
    tasks.sort(key=lambda t:priority.get((t[0],t[1]),3))
    print("Expanded training pool:",len(pool),"original validation groups:",len(selected),
          "tasks:",[(s,h,len(t),len(v)) for s,h,t,v in tasks],flush=True)
    torch.set_float32_matmul_precision("high")
    cfg=dict(version=VERSION,source_manifest_sha=digest(old),training_groups=pool.tolist(),
             torch=str(torch.__version__),transformers=str(transformers.__version__))
    # Legacy manifests remain compatible when no execution setting changes.
    # Different micro-batches/checkpoint flags carry a separate cache signature.
    if changed:
        cfg["training_execution"]=execution
    signature=digest(cfg)
    out=args.scale_dir
    if not args.smoke:
        out.mkdir(parents=True,exist_ok=True)
        manifest=out/"manifest.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf8"))!=cfg:
            if list(out.glob("task_*.npz")) or list(out.glob("task_*.pt")):
                raise ValueError("Scaled configuration changed; choose a new --scale-dir")
        tmp=manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg),encoding="utf8")
        tmp.replace(manifest)
    token_cache=None;completed=[]
    for split,held,tr,va in tasks:
        name=f"{split}_{held}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+",name):
            raise ValueError("Unexpected split identifier")
        train=rows_for(tr);valid=rows_for(va)
        # Validate existing small-pilot logit file before spending GPU time.
        load_task(args.pilot_dir/f"task_{name}.npz",valid,digest(old))
        path=out/f"task_{name}.npz"
        if not args.smoke and path.exists():
            pred=load_task(path,valid,signature)
            print("Reuse",path,flush=True)
        else:
            if token_cache is None:
                tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
                token_cache=encode_texts(tok,args.train,pool,args.max_len)
                pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                if pad is None:raise ValueError("No padding token")
            task_seed=SEED+int(hashlib.sha256(name.encode()).hexdigest()[:7],16)
            torch.cuda.reset_peak_memory_stats()
            print("Training",name,"train docs",len(train),"held-out docs",len(valid),flush=True)
            if args.smoke:
                # train_task uses two optimizer steps only; force them to contain
                # the longest cached sequences to stress-test peak memory.
                n=args.micro_batch*args.accum*2
                train=np.asarray(sorted(train,key=lambda r:len(token_cache[int(r)]),
                                        reverse=True)[:n],dtype=train.dtype)
                valid=np.asarray(sorted(valid,key=lambda r:len(token_cache[int(r)]),
                                        reverse=True)[:max(12,args.micro_batch*2)],dtype=valid.dtype)
                print("Worst-length smoke: train",len(train),
                      "max tokens",max(len(token_cache[int(r)]) for r in train),flush=True)
            pred,state=train_task(torch,AutoModel,model,token_cache,pad,train,valid,args,
                                  task_seed,smoke=args.smoke)
            if args.smoke:
                print("Smoke test passed, no cache saved.",flush=True)
                return
            ckpt=out/f"task_{name}.pt";tmp=ckpt.with_suffix(".tmp")
            torch.save({"state":state,"config":cfg,"architecture":old,"task":name},tmp)
            tmp.replace(ckpt)
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f,rows=valid,logits=pred,signature=signature)
            tmp.replace(path)
        completed.append((split,held,valid,pred))
        evaluate_tasks(ctx,baseline,completed,out)
        compare_scale(args,ctx,baseline,old,completed,out)
    print("Share",out/"scale_comparison.csv",out/"lora_scores.csv",
          out/"lora_details.csv",out/"lora_signal.csv",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["fusion","scale"])
    p.add_argument("train",type=Path)
    p.add_argument("--src",type=Path,default=Path("v32_features"))
    p.add_argument("--v5",type=Path,default=Path("v5_specialist"))
    p.add_argument("--v6",type=Path,default=Path("v6_mlp"))
    p.add_argument("--patch-dir",type=Path,default=Path("v7_patch_pilot"))
    p.add_argument("--pilot-dir",type=Path,default=Path("v8_lora_pilot"))
    p.add_argument("--fusion-dir",type=Path,default=Path("v8_threeclass_fusion"))
    p.add_argument("--scale-dir",type=Path,default=Path("v82_lora_scale"))
    p.add_argument("--train-groups",type=int,default=4800)
    p.add_argument("--all-splits",action="store_true")
    p.add_argument("--micro-batch",type=int,default=None)
    p.add_argument("--accum",type=int,default=None)
    ck=p.add_mutually_exclusive_group()
    ck.add_argument("--no-checkpoint",dest="no_checkpoint",action="store_true")
    ck.add_argument("--checkpoint",dest="no_checkpoint",action="store_false")
    p.set_defaults(no_checkpoint=None)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    ctx,baseline,old=context(args)
    if args.mode=="fusion":
        run_fusion(args,ctx,baseline,old)
    else:
        run_scale(args,ctx,baseline,old)
