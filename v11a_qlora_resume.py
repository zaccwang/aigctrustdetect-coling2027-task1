"""V11A: Qwen3-Embedding-8B NF4 QLoRA matched pilot.
Requires existing lora_pilot.py, local_patch.py, audit.csv, style_oof.csv,
v8_lora_pilot/manifest.json and task logits. No external training data.
Run --check, --smoke, then --task oof_0 or all default three tasks.
--size 4 with a 4B local backbone and unique --output is the NF4 control.
Each completed split stores trainable weights and held-out logits.
Saves a resumable checkpoint every --save-every optimizer updates and at epoch end.
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from lora_pilot import SEED, rows_for, encode_texts, make_model, make_batch, tasks_for
from local_patch import select_groups

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def check(condition,msg):
    if not condition:
        raise ValueError(msg)

def load_task(root, name, rows, cfg):
    with np.load(root/f"task_{name}.npz",allow_pickle=False) as z:
        check(str(z["signature"])==digest(cfg),"Cache signature mismatch: "+name)
        check(np.array_equal(z["rows"],rows),"Cache row alignment mismatch: "+name)
        lg=z["logits"].astype(np.float32)
    check(lg.shape==(len(rows),3) and np.isfinite(lg).all(),"Invalid logits: "+name)
    return lg

def setup(args):
    old=read(args.pilot_dir/"manifest.json")
    patch=old["patch_manifest"]
    check(hashlib.sha256(args.train.read_bytes()).hexdigest()==patch["train_sha256"],
          "train.json differs from original V8 manifest")
    a=pd.read_csv("audit.csv")
    d=pd.read_csv("style_oof.csv",usecols=["group_id","label","fold"])
    check(len(a)==19200 and len(d)==3*len(a) and a.group_id.is_unique
          and np.array_equal(d.group_id,a.group_id.to_numpy().repeat(3))
          and np.array_equal(d.label,np.arange(len(d))%3)
          and np.array_equal(d.fold,d.fold.to_numpy()[::3].repeat(3))
          and set(d.fold)==set(range(5)) and a.language.notna().all()
          and np.isfinite(a.edit_R).all(),"Training metadata mismatch")
    sel,rep,light=select_groups(a,patch["pilot"],patch["seed"])
    check(sel.tolist()==patch["selected"] and len(rep)==1200,"Pilot selection mismatch")
    for k in ("epochs","max_len","rank","lr"):
        setattr(args,k,old[k])
    effective=int(old["micro_batch"])*int(old["accum"])
    check(effective%args.micro_batch==0,"micro-batch must divide effective batch")
    args.accum=effective//args.micro_batch
    args.no_checkpoint=False
    tasks={}
    for split,h,tr,va in tasks_for(d,a,sel,False):
        name=split+"_"+h
        train,valid=rows_for(tr),rows_for(va)
        check(not np.intersect1d(tr,va).size,"Split overlap")
        load_task(args.pilot_dir,name,valid,old)
        tasks[name]=(train,valid)
    check(set(tasks)=={"oof_0","lolo_de","lolo_zh"},"Unexpected pilot tasks")
    config_file=args.backbone/"config.json"
    check(config_file.is_file(),"Local backbone not found. Download it before training.")
    conf=read(config_file)
    hidden={4:2560,8:4096}[args.size]
    check(conf["model_type"]=="qwen3" and (conf["num_hidden_layers"],conf["hidden_size"])==(36,hidden),
          "Wrong Qwen3 model size/config")
    weight_files=sorted(args.backbone.glob("*.safetensors"))
    check(bool(weight_files),"No safetensors model weights")
    cfg=dict(version=1,model=str(args.backbone.resolve()),size=args.size,
        model_config_sha=hashlib.sha256(config_file.read_bytes()).hexdigest(),
        weight_files=[(f.name,f.stat().st_size) for f in weight_files],
        source_manifest_sha=digest(old),architecture=old["architecture"],
        training_groups=sel.tolist(),seed=SEED,epochs=args.epochs,max_len=args.max_len,
        rank=args.rank,lr=args.lr,micro_batch=args.micro_batch,accum=args.accum,
        checkpoint=True,quantization="nf4_double_quant_bfloat16",optimizer="adamw",
        splits={n:digest([t.tolist(),v.tolist()]) for n,(t,v) in tasks.items()})
    # JSON round-trip makes tuples safe for equality on resume.
    return json.loads(json.dumps(cfg)),tasks,rep,light

def cached(args,cfg,name,valid):
    path=args.output/f"task_{name}.npz"
    if not path.exists(): return None
    check((args.output/f"task_{name}.pt").is_file(),"Missing adapter checkpoint")
    check(read(args.output/"manifest.json")==cfg,"Changed run configuration")
    return load_task(args.output,name,valid,cfg)

def prepare_output(args,cfg):
    args.output.mkdir(parents=True,exist_ok=True)
    mp=args.output/"manifest.json"
    if mp.exists():
        check(read(mp)==cfg,"Changed configuration. Use a separate --output directory.")
    else:
        check(not list(args.output.glob("task_*")),"Output has tasks but no manifest")
        tmp=mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg,indent=2),encoding="utf8")
        tmp.replace(mp)

def report(args,cfg,tasks,rep,light):
    rows=[]
    runs={}
    def score(name,model,ids,lg):
        y=ids%3
        p=lg.argmax(1)
        m=np.isin(ids//3,rep)
        hl=(y==2)&np.isin(ids//3,light)
        f=f1_score(y[m],p[m],labels=[0,1,2],average=None,zero_division=0)
        binary=m&(y!=1)
        rows.append(dict(task=name,model=model,n=int(m.sum()),macro=f.mean(),
            HWT=f[0],LGT=f[1],HLT=f[2],light_n=int(hl.sum()),
            light_HLT_recall=float(np.mean(p[hl]==2)) if hl.any() else np.nan,
            HWT_to_HLT=int((m&(y==0)&(p==2)).sum()),
            HLT_to_HWT=int((m&(y==2)&(p==0)).sum()),
            auc_HWT_HLT=roc_auc_score(y[binary]==2,(lg[:,2]-lg[:,0])[binary])))
    refs=[("4b_bf16_pilot",args.ref_4b),("4b_bf16_full",args.ref_full)]
    name=f"{args.size}b_nf4"
    for task,(_,v) in tasks.items():
        z=cached(args,cfg,task,v)
        if z is None:continue
        models={name:z}
        for model,root in refs:
            if not (root/f"task_{task}.npz").is_file():continue
            rc=read(root/"manifest.json")
            check(rc["source_manifest_sha"]==cfg["source_manifest_sha"],"Reference source manifest mismatch")
            if model=="4b_bf16_pilot":
                check(sorted(rc["training_groups"])==sorted(cfg["training_groups"]),"V9A training groups differ")
            models[model]=load_task(root,task,v,rc)
        for model,lg in models.items():
            score(task,model,v,lg)
            runs.setdefault(model,{})[task]=(v,lg)
    for model,blocks in runs.items():
        if {"lolo_de","lolo_zh"} <= blocks.keys():
            ids,z=[np.concatenate([blocks[t][i] for t in ("lolo_de","lolo_zh")]) for i in (0,1)]
            score("lolo_de+zh",model,ids,z)
    if rows:
        df=pd.DataFrame(rows)
        print(df.to_string(index=False,float_format="%.6f"),flush=True)
        tmp=args.output/"pilot_scores.tmp"
        df.to_csv(tmp,index=False)
        tmp.replace(args.output/"pilot_scores.csv")
        print("Saved",args.output/"pilot_scores.csv",flush=True)

def load_model(torch,backbone_path,args):
    import bitsandbytes as bnb
    from transformers import AutoModel,BitsAndBytesConfig
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    backbone=AutoModel.from_pretrained(str(backbone_path),local_files_only=True,
        torch_dtype=torch.bfloat16,quantization_config=quant,device_map={"":0},
        low_cpu_mem_usage=True)
    # Verify installation actually used CUDA NF4. Never silently offload.
    check(getattr(backbone,"is_loaded_in_4bit",False),"4-bit load failed")
    check(all(p.device.type=="cuda" for p in backbone.parameters()),"Unexpected CPU offload")
    targets=[m for n,m in backbone.named_modules()
             if n.rsplit(".",1)[-1] in ("q_proj","v_proj","o_proj")]
    check(len(targets)==108 and all(isinstance(m,bnb.nn.Linear4bit) for m in targets),
          "Expected 108 quantized Q/V/O projections")
    check(all(isinstance(m,torch.nn.Linear) for m in targets),
          "Installed Linear4bit incompatible with existing LoRA wrapper")
    model,count=make_model(torch,backbone,args)
    check(count==108,"Unexpected LoRA module count")
    # Quantized backbone is already on CUDA: move ONLY new FP32 trainable modules.
    # Do not call model.to() on the entire quantized model.
    model.head.to("cuda")
    for m in model.backbone.modules():
        if hasattr(m,"base") and isinstance(m.base,bnb.nn.Linear4bit) and hasattr(m,"a") and hasattr(m,"b"):
            m.a.to("cuda")
            m.b.to("cuda")
    check(all(p.device.type=="cuda" for p in model.parameters()),"Adapter placement mismatch")
    check(all(not m.weight.requires_grad for m in targets),"Quantized weights must be frozen")
    return model,count

def cpu_tree(torch,obj):
    if isinstance(obj,torch.Tensor): return obj.detach().cpu()
    if isinstance(obj,dict): return {k:cpu_tree(torch,v) for k,v in obj.items()}
    if isinstance(obj,list): return [cpu_tree(torch,v) for v in obj]
    if isinstance(obj,tuple): return tuple(cpu_tree(torch,v) for v in obj)
    return obj

def save_progress(torch,path,cfg,model,opt,sched,step,total,nseen):
    # The checkpoint is committed only after a complete optimizer update.
    torch.cuda.synchronize()
    blob=dict(signature=digest(cfg),step=step,epoch_loss=total.item(),epoch_seen=nseen,
        state={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
        optimizer=cpu_tree(torch,opt.state_dict()),scheduler=sched.state_dict(),
        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    tmp=path.with_suffix(".tmp")
    torch.save(blob,tmp)
    tmp.replace(path)
    print("Saved progress",step,path,flush=True)

def load_progress(torch,path,cfg,model,opt,sched,steps,steps_per_epoch,n_train,batch_size):
    z=torch.load(path,map_location="cpu",weights_only=True)
    check(z["signature"]==digest(cfg),"Resume checkpoint configuration mismatch")
    step=int(z["step"])
    check(0<step<=steps,"Invalid resume step")
    named={n:p for n,p in model.named_parameters() if p.requires_grad}
    check(set(named)==set(z["state"]),"Resume parameter mismatch")
    with torch.no_grad():
        for n,p in named.items():
            check(z["state"][n].shape==p.shape,"Resume tensor shape mismatch")
            p.copy_(z["state"][n])
    opt.load_state_dict(z["optimizer"])
    sched.load_state_dict(z["scheduler"])
    check(sched.last_epoch==step,"Resume scheduler step mismatch")
    seen=min(((step-1)%steps_per_epoch+1)*batch_size,n_train)
    check(int(z["epoch_seen"])==seen and math.isfinite(z["epoch_loss"]),"Invalid resume accounting")
    torch.set_rng_state(z["cpu_rng"])
    torch.cuda.set_rng_state(z["cuda_rng"])
    print("Resumed after optimizer step",step,flush=True)
    return step,float(z["epoch_loss"]),seen

def train_task(torch, model_name, token_cache, pad, train_rows,
               valid_rows, args, task_seed, cfg, progress, smoke=False):
    F=torch.nn.functional
    torch.manual_seed(task_seed)
    rng=np.random.default_rng(task_seed)
    device=torch.device("cuda")
    model,modules=load_model(torch,model_name,args)
    torch.cuda.synchronize()
    print("After load GiB:",round(torch.cuda.memory_allocated()/2**30,2),flush=True)
    params=[p for p in model.parameters() if p.requires_grad]
    print("LoRA modules:",modules,"trainable parameters:",sum(p.numel() for p in params),flush=True)
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    batch_size=args.micro_batch*args.accum
    epochs=1 if smoke else args.epochs
    if smoke:
        train_rows=train_rows[:min(len(train_rows),batch_size)]
        valid_rows=valid_rows[:min(len(valid_rows),12)]
    steps_per_epoch=math.ceil(len(train_rows)/batch_size)
    steps=max(1,steps_per_epoch*epochs)
    warm=max(1,math.ceil(steps*.05))
    def lr_factor(step):
        if step<warm:
            return max(.1,(step+1)/warm)
        return .15+.85*.5*(1+math.cos(math.pi*min(1.,(step-warm)/max(1,steps-warm))))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_factor)
    global_step=0
    resumed,total_at_resume,seen_at_resume=0,0.,0
    if not smoke and progress.is_file():
        resumed,total_at_resume,seen_at_resume=load_progress(
            torch,progress,cfg,model,opt,sched,steps,steps_per_epoch,len(train_rows),batch_size)
        torch.cuda.empty_cache()
    for epoch in range(epochs):
        model.train()
        perm=rng.permutation(train_rows)
        # Generate permutations for all epochs to preserve V9A's deterministic data order.
        epoch_start=epoch*steps_per_epoch
        if resumed>=epoch_start+steps_per_epoch:
            global_step=epoch_start+steps_per_epoch
            continue
        offset=max(0,resumed-epoch_start)
        global_step=epoch_start+offset
        total=torch.tensor(total_at_resume if offset else 0.,device=device)
        nseen=seen_at_resume if offset else 0
        for start in range(offset*batch_size,len(perm),batch_size):
            batch=perm[start:start+batch_size]
            opt.zero_grad(set_to_none=True)
            for lo in range(0,len(batch),args.micro_batch):
                rr=batch[lo:lo+args.micro_batch]
                ids,mask=make_batch(torch,token_cache,rr,pad,device)
                y=torch.as_tensor(rr%3,dtype=torch.long,device=device)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    logits=model(ids,mask)
                    losses=F.cross_entropy(logits.float(),y,reduction="sum")
                    loss=losses/len(batch)
                loss.backward()
                total+=losses.detach()
                nseen+=len(rr)
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            global_step+=1
            if global_step==1 or global_step%25==0 or global_step==steps:
                avg=total.item()/nseen
                if not math.isfinite(avg):
                    raise ValueError("Nonfinite training loss")
                free,_=torch.cuda.mem_get_info()
                print(f"  epoch {epoch+1}/{epochs} step {global_step}/{steps} loss={avg:.4f} "
                      f"peak_gpu={torch.cuda.max_memory_allocated()/2**30:.2f} GiB "
                      f"reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB "
                      f"cuda_free={free/2**30:.2f} GiB",flush=True)
            if not smoke and (global_step%args.save_every==0 or nseen==len(perm)):
                save_progress(torch,progress,cfg,model,opt,sched,global_step,total,nseen)
        print(f"  epoch {epoch+1} complete, loss={total.item()/nseen:.4f}",flush=True)
    model.eval()
    result=[]
    with torch.inference_mode(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        for lo in range(0,len(valid_rows),args.micro_batch):
            rr=valid_rows[lo:lo+args.micro_batch]
            ids,mask=make_batch(torch,token_cache,rr,pad,device)
            result.append(model(ids,mask).float().cpu().numpy())
    pred=np.concatenate(result)
    if pred.shape!=(len(valid_rows),3) or not np.isfinite(pred).all():
        raise ValueError("Invalid held-out logits")
    state={name:p.detach().cpu().clone() for name,p in model.named_parameters() if p.requires_grad}
    del opt,sched,params,model
    print('Final peak allocated/reserved GiB',round(torch.cuda.max_memory_allocated()/2**30,2),round(torch.cuda.max_memory_reserved()/2**30,2),flush=True)
    torch.cuda.empty_cache()
    return pred,state



def worker(args,cfg,tasks):
    import torch,transformers,bitsandbytes,accelerate
    from transformers import AutoTokenizer
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    torch.set_float32_matmul_precision("high")
    print("GPU:",torch.cuda.get_device_name(0),"torch",torch.__version__,
          "CUDA",torch.version.cuda,"transformers",transformers.__version__,
          "bitsandbytes",bitsandbytes.__version__,"accelerate",accelerate.__version__,flush=True)
    free,total=torch.cuda.mem_get_info()
    print(f"CUDA memory free={free/2**30:.2f} GiB total={total/2**30:.2f} GiB",flush=True)
    if not args.smoke:prepare_output(args,cfg)
    name=args.worker
    train,valid=tasks[name]
    tok=AutoTokenizer.from_pretrained(str(args.backbone),local_files_only=True)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    check(pad is not None,"No pad/eos token")
    tokens=encode_texts(tok,args.train,np.array(cfg["training_groups"]),args.max_len)
    if args.smoke:
        train=np.asarray(sorted(train,key=lambda r:len(tokens[int(r)]),reverse=True)[:args.micro_batch*args.accum])
        valid=np.asarray(sorted(valid,key=lambda r:len(tokens[int(r)]),reverse=True)[:12])
        print("Longest sequence smoke:",max(len(tokens[int(r)]) for r in train),flush=True)
    seed=SEED+int(hashlib.sha256(name.encode()).hexdigest()[:7],16)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    print("Training",name,"train docs",len(train),"held docs",len(valid),
          "micro-batch",args.micro_batch,"accum",args.accum,flush=True)
    progress=args.output/f"task_{name}.resume.pt"
    pred,state=train_task(torch,args.backbone,tokens,pad,train,valid,args,seed,cfg,progress,smoke=args.smoke)
    print("Elapsed seconds:",round(time.perf_counter()-start,1),flush=True)
    if args.smoke:
        print("Smoke passed; no checkpoint or logits saved.",flush=True)
        return
    ck=args.output/f"task_{name}.pt"
    tmp=ck.with_suffix(".pt.tmp")
    torch.save(dict(state=state,config=cfg,task=name,torch=str(torch.__version__),
        transformers=str(transformers.__version__),bitsandbytes=str(bitsandbytes.__version__)),tmp)
    tmp.replace(ck)
    path=args.output/f"task_{name}.npz"
    tmp=path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,rows=valid,logits=pred,signature=digest(cfg))
    tmp.replace(path)
    print("Saved",ck,path,flush=True)
    # Remove the temporary resume checkpoint only after both final caches are committed.
    progress.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("--backbone",type=Path,default=Path(r"D:\kaggle\nlp2c\models\Qwen3-Embedding-8B"))
    p.add_argument("--size",type=int,choices=[4,8],default=8)
    p.add_argument("--micro-batch",type=int,choices=[1,2,4,8],default=2)
    p.add_argument("--save-every",type=int,default=25)
    p.add_argument("--pilot-dir",type=Path,default=Path("v8_lora_pilot"))
    p.add_argument("--ref-4b",type=Path,default=Path("v9a_4b_pilot"))
    p.add_argument("--ref-full",type=Path,default=Path("v9c_4b_full"))
    p.add_argument("--output",type=Path,default=None)
    p.add_argument("--task",choices=["oof_0","lolo_de","lolo_zh"])
    p.add_argument("--worker",choices=["oof_0","lolo_de","lolo_zh"],help=argparse.SUPPRESS)
    m=p.add_mutually_exclusive_group()
    for flag in ("check","smoke","report-only"):m.add_argument("--"+flag,action="store_true")
    args=p.parse_args()
    if args.save_every<1:p.error("--save-every must be positive")
    if args.output is None:args.output=Path(f"v11a_{args.size}b_nf4_pilot")
    cfg,tasks,rep,light=setup(args)
    if args.worker:return worker(args,cfg,tasks)
    for name,(train,valid) in tasks.items():
        print(name,"train groups",len(train)//3,"held docs",len(valid),
              "representative docs",int(np.isin(valid//3,rep).sum()),flush=True)
    if args.check:return print("Model config and split checks passed (no GPU load).")
    if args.report_only:return report(args,cfg,tasks,rep,light)
    if not args.smoke:prepare_output(args,cfg)
    for name,(_,valid) in tasks.items():
        if args.task and name!=args.task:continue
        if not args.smoke and cached(args,cfg,name,valid) is not None:
            print("Reuse",name,flush=True)
        else:
            subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),*sys.argv[1:],"--worker",name],check=True)
        if args.smoke:return
        report(args,cfg,tasks,rep,light)
    report(args,cfg,tasks,rep,light)

if __name__=="__main__":
    main()
