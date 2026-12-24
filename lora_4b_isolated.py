"""V9B: process-isolated 4B Qwen3 LoRA scale study on the original holdouts.

Uses the existing q/v/o adapter architecture (layers 9,18,last mean pooling),
cross-entropy, 384-token head/tail and effective batch inherited from V8.
BF16 + gradient checkpointing; no quantization or PEFT dependency. No
external examples, no paired inference or fitting on held-out labels.
"""
import argparse
import hashlib
import json
import re
import time
import sys
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from lora_next import (context,digest,rows_for,expanded_pool,expanded_tasks,
                       load_task,reconstruct_v6_logits,metrics)
from lora_pilot import encode_texts,train_task,evaluate_tasks,SEED

MODEL="Qwen/Qwen3-Embedding-4B"

def evaluate(args,ctx,base,old,completed,full_manifest):
    from window_fusion import logits
    d,a,y,lengths,res,cfg,selected,rep,light,_=ctx
    edit=a.edit_R.to_numpy()
    details=[];summary=[]
    for split in ("oof","lolo"):
        style,ridge=res[split]
        raw=logits(style,ridge,lengths,cfg["blend"],float(cfg["gamma"]),float(cfg["hlt_bias"]))
        frozen,_=reconstruct_v6_logits(raw,base[split])
        ref=base[split][-1]
        runs=[]
        for s,h,ids,big in completed:
            if s!=split:continue
            small=load_task(args.pilot_dir/f"task_{s}_{h}.npz",ids,digest(old))
            full=load_task(args.full_dir/f"task_{s}_{h}.npz",ids,digest(full_manifest))
            runs.append((h,ids,small,full,big))
        if not runs:continue
        def record(held,ids,small,full,big,dest):
            pf=softmax(full/2.,axis=1)
            pb=softmax(big/2.,axis=1)
            variants=[
                ("v6",ref[ids]),
                ("06b_pilot_only",small.argmax(1)),
                ("06b_pilot_three4",(frozen[ids]+4.*softmax(small,axis=1)).argmax(1)),
                ("06b_full_only",full.argmax(1)),
                ("v85_06b_full",(frozen[ids]+8.*pf).argmax(1)),
                ("4b_only",big.argmax(1)),
                ("4b_three4",(frozen[ids]+4.*softmax(big,axis=1)).argmax(1)),
                ("4b_three8_t2",(frozen[ids]+8.*pb).argmax(1)),
                ("v85_4b_ensemble",(frozen[ids]+4.*(pf+pb)).argmax(1)),
            ]
            for model,p in variants:
                dest.append([split,held,model,*metrics(y,ids,p,rep,light,edit)])
        for h,ids,small,full,big in runs:
            record(h,ids,small,full,big,details)
        record("+".join(r[0] for r in runs),
               *[np.concatenate([r[j] for r in runs]) for j in range(1,5)],summary)
    cols=["split","held","model","n","macro","HWT","LGT","HLT",
          "recall_0_5_all","recall_5_20","recall_20_40"]
    scores=pd.DataFrame(summary,columns=cols)
    scores.to_csv(args.output/"backbone_scores.csv",index=False)
    pd.DataFrame(details,columns=cols).to_csv(args.output/"backbone_details.csv",index=False)
    print(scores.to_string(index=False),flush=True)

def run(args,ctx,base,old):
    import torch,transformers
    from transformers import AutoConfig,AutoModel,AutoTokenizer
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    d,a,y,_,_,_,selected,rep,light,_=ctx
    for k in ("epochs","max_len","rank","lr"):
        setattr(args,k,old[k])
    effective=int(old["micro_batch"])*int(old["accum"])
    if args.micro_batch<1 or effective%args.micro_batch:
        raise ValueError("micro-batch must divide original effective batch")
    args.accum=effective//args.micro_batch
    args.no_checkpoint=False
    conf=AutoConfig.from_pretrained(args.backbone,local_files_only=True)
    if (conf.num_hidden_layers,conf.hidden_size)!=(36,2560):
        raise ValueError("Expected Qwen3-Embedding-4B config: 36 layers, hidden 2560")
    pool=expanded_pool(len(a),rep,light,args.train_groups)
    tasks=expanded_tasks(d,a,selected,pool,args.all_splits)
    if args.worker_task:
        tasks=[task for task in tasks if f"{task[0]}_{task[1]}"==args.worker_task]
        if len(tasks)!=1:
            raise ValueError("Unknown worker task")
    full=json.loads((args.full_dir/"manifest.json").read_text(encoding="utf8"))
    if full["source_manifest_sha"]!=digest(old) or not np.array_equal(np.sort(full["training_groups"]),np.arange(len(a))):
        raise ValueError("V8.4 full manifest mismatch")
    config=dict(version=1,source_manifest_sha=digest(old),
                full_manifest_sha=digest(full),model=args.backbone,
                model_commit=getattr(conf,"_commit_hash",None),
                model_config_sha=digest(conf.to_dict()),
                training_groups=pool.tolist(),architecture=old["architecture"],
                epochs=args.epochs,max_len=args.max_len,rank=args.rank,lr=args.lr,
                micro_batch=args.micro_batch,accum=args.accum,checkpoint=True,
                torch=str(torch.__version__),transformers=str(transformers.__version__))
    sig=digest(config)
    print("GPU:",torch.cuda.get_device_name(0),"Backbone:",args.backbone,flush=True)
    print("Pool groups:",len(pool),"micro-batch:",args.micro_batch,"accum:",args.accum,
          "tasks:",[(s,h,len(tr),len(va)) for s,h,tr,va in tasks],flush=True)
    if not args.smoke:
        args.output.mkdir(parents=True,exist_ok=True)
        p=args.output/"manifest.json"
        if p.exists() and json.loads(p.read_text(encoding="utf8"))!=config:
            raise ValueError("Configuration changed; choose new --output")
        if not p.exists() and list(args.output.glob("task_*")):
            raise ValueError("Existing tasks without manifest")
        tmp=p.with_suffix(".tmp")
        tmp.write_text(json.dumps(config,indent=2),encoding="utf8")
        tmp.replace(p)
    torch.set_float32_matmul_precision("high")
    token_cache=None;completed=[]
    for s,h,tr,va in tasks:
        name=f"{s}_{h}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+",name):
            raise ValueError("Invalid task identifier")
        train,valid=rows_for(tr),rows_for(va)
        # Verify exact alignment with both historical comparison models.
        load_task(args.pilot_dir/f"task_{name}.npz",valid,digest(old))
        load_task(args.full_dir/f"task_{name}.npz",valid,digest(full))
        path=args.output/f"task_{name}.npz"
        if path.exists() and not args.smoke:
            pred=load_task(path,valid,sig)
            print("Reuse",path,flush=True)
        else:
            if token_cache is None:
                tok=AutoTokenizer.from_pretrained(args.backbone,local_files_only=True)
                pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                if pad is None:raise ValueError("No pad/eos token")
                token_cache=encode_texts(tok,args.train,pool,args.max_len)
            if args.smoke:
                train=np.array(sorted(train,key=lambda r:len(token_cache[int(r)]),reverse=True)[:effective*2],dtype=int)
                valid=np.array(sorted(valid,key=lambda r:len(token_cache[int(r)]),reverse=True)[:12],dtype=int)
                print("Longest sequence smoke:",max(len(token_cache[int(i)]) for i in train),flush=True)
            seed=SEED+int(hashlib.sha256(name.encode()).hexdigest()[:7],16)
            print("Before model load: allocated",
                  round(torch.cuda.memory_allocated()/2**30,2),"GiB; reserved",
                  round(torch.cuda.memory_reserved()/2**30,2),"GiB",flush=True)
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            print("Training",name,"docs",len(train),"held docs",len(valid),flush=True)
            pred,state=train_task(torch,AutoModel,args.backbone,token_cache,pad,train,valid,args,seed,smoke=args.smoke)
            print("Elapsed seconds:",round(time.perf_counter()-start,1),flush=True)
            if args.smoke:
                print("Smoke passed; no checkpoint or logits saved.",flush=True)
                return
            ck=args.output/f"task_{name}.pt";tmp=ck.with_suffix(".tmp")
            torch.save(dict(state=state,config=config,task=name),tmp)
            tmp.replace(ck)
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f,rows=valid,logits=pred,signature=sig)
            tmp.replace(path)
        completed.append((s,h,valid,pred))
        # The worker saves only its own model/logits and exits immediately.
        # The CPU parent aggregates all completed tasks without loading CUDA.
        if not args.worker_task:
            evaluate_tasks(ctx,base,completed,args.output)
            evaluate(args,ctx,base,old,completed,full)


def read_report(args,ctx,base,old,tasks,require_all=False):
    manifest=args.output/"manifest.json"
    if not manifest.exists():
        raise ValueError("No completed run manifest")
    cfg=json.loads(manifest.read_text(encoding="utf8"))
    full=json.loads((args.full_dir/"manifest.json").read_text(encoding="utf8"))
    pool=expanded_pool(len(ctx[1]),ctx[7],ctx[8],args.train_groups)
    if (cfg["source_manifest_sha"]!=digest(old)
        or cfg["full_manifest_sha"]!=digest(full)
        or cfg["training_groups"]!=pool.tolist()
        or cfg["model"]!=args.backbone
        or cfg["micro_batch"]!=args.micro_batch):
        raise ValueError("Report configuration mismatch")
    complete=[]
    for split,held,_,va in tasks:
        name=f"{split}_{held}"
        path=args.output/f"task_{name}.npz"
        if not path.exists():
            if require_all:raise ValueError(f"Missing task: {path}")
            continue
        if not (args.output/f"task_{name}.pt").exists():
            raise ValueError(f"Missing checkpoint: {name}")
        ids=rows_for(va)
        pred=load_task(path,ids,digest(cfg))
        complete.append((split,held,ids,pred))
    if not complete:raise ValueError("No completed tasks")
    evaluate_tasks(ctx,base,complete,args.output)
    evaluate(args,ctx,base,old,complete,full)
    learning_curve(args,ctx,old,complete)
    print("Completed tasks:",[(s,h) for s,h,_,_ in complete],flush=True)
    print("Share backbone_scores.csv, backbone_details.csv, lora_signal.csv, learning_curve.csv",flush=True)


def learning_curve(args,ctx,old,complete):
    # Optional previous 0.6B/4B scale points; exact cached validation rows only.
    d,a,y,_,_,_,_,rep,light,_=ctx
    edit=a.edit_R.to_numpy()
    rows=[]
    references=[]
    for name,directory in [("06b_4800",args.mid_dir),("4b_1200",args.reference_4b_dir)]:
        p=directory/"manifest.json"
        if p.exists():
            cfg=json.loads(p.read_text(encoding="utf8"))
            count=4800 if name=="06b_4800" else 1200
            expected=expanded_pool(len(a),rep,light,count)
            if (cfg["source_manifest_sha"]!=digest(old) or
                cfg["training_groups"]!=expected.tolist()):
                raise ValueError(f"Reference training pool mismatch: {name}")
            references.append((name,directory,cfg))
    for split,held,ids,pred in complete:
        name=f"{split}_{held}"
        rows.append([split,held,"4b_current",*metrics(y,ids,pred.argmax(1),rep,light,edit)])
        for tag,directory,cfg in references:
            path=directory/f"task_{name}.npz"
            if path.exists():
                lg=load_task(path,ids,digest(cfg))
                rows.append([split,held,tag,*metrics(y,ids,lg.argmax(1),rep,light,edit)])
    pd.DataFrame(rows,columns=["split","held","model","n","macro","HWT","LGT","HLT",
                              "recall_0_5_all","recall_5_20","recall_20_40"]).to_csv(
                                  args.output/"learning_curve.csv",index=False)


def orchestrate(args,ctx,base,old):
    d,a,_,_,_,_,selected,rep,light,_=ctx
    pool=expanded_pool(len(a),rep,light,args.train_groups)
    tasks=expanded_tasks(d,a,selected,pool,args.all_splits)
    todo=tasks
    if args.task:
        todo=[t for t in tasks if f"{t[0]}_{t[1]}"==args.task]
        if len(todo)!=1:raise ValueError("Unknown --task; use oof_0, lolo_de, lolo_zh or --all-splits")
    if args.report_only:
        read_report(args,ctx,base,old,tasks)
        return
    if args.smoke:
        args.worker_task=f"{todo[0][0]}_{todo[0][1]}"
        run(args,ctx,base,old)
        return
    # Start a separate process sequentially, never load multiple GPU models.
    # Use the original command arguments, preserving Windows paths and cache signatures.
    for s,h,_,_ in todo:
        name=f"{s}_{h}"
        print("Launching isolated worker:",name,flush=True)
        cmd=[sys.executable,"-u",str(Path(__file__).resolve()),*sys.argv[1:],"--worker-task",name]
        subprocess.run(cmd,check=True)
        read_report(args,ctx,base,old,tasks,require_all=False)
    if not args.task:
        read_report(args,ctx,base,old,tasks,require_all=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("--src",type=Path,default=Path("v32_features"))
    p.add_argument("--v5",type=Path,default=Path("v5_specialist"))
    p.add_argument("--v6",type=Path,default=Path("v6_mlp"))
    p.add_argument("--patch-dir",type=Path,default=Path("v7_patch_pilot"))
    p.add_argument("--pilot-dir",type=Path,default=Path("v8_lora_pilot"))
    p.add_argument("--full-dir",type=Path,default=Path("v84_lora_full_fast"))
    p.add_argument("--output",type=Path,default=Path("v9a_4b_pilot"))
    p.add_argument("--backbone",default=MODEL)
    p.add_argument("--train-groups",type=int,default=1200)
    p.add_argument("--micro-batch",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--all-splits",action="store_true")
    p.add_argument("--task",default=None,help="Optional single task, e.g. lolo_zh")
    p.add_argument("--report-only",action="store_true",help="Aggregate existing completed logits without GPU")
    p.add_argument("--mid-dir",type=Path,default=Path("v82_lora_scale"))
    p.add_argument("--reference-4b-dir",type=Path,default=Path("v9a_4b_pilot"))
    p.add_argument("--worker-task",default=None,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.report_only and args.smoke:p.error("Report-only and smoke are mutually exclusive")
    ctx,base,old=context(args)
    if args.worker_task:
        run(args,ctx,base,old)
    else:
        orchestrate(args,ctx,base,old)
