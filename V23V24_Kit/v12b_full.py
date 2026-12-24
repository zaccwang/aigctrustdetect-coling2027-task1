"""V12B (4B BF16) / V12C (8B NF4): full 1024-token LoRA, OOF 0.
Exact V12A inner dev, entire outer fold excluded from training.
Uses official train.json only; no test data, no outer-based selection.
Requires the existing V12A dependencies and V9B/V9C/V12A manifests.
V12C also requires v11a_qlora_resume.py and V11B or V11C manifest.
  python -u v12b_full.py train.json --fold 0 --micro-batch 2 --smoke
  python -u v12b_full.py train.json --fold 0 --micro-batch 2
  python -u v12b_full.py train.json --size 8 --micro-batch 1 --smoke --smoke-steps 25
Same command resumes atomically at the last saved optimizer update.
"""
import argparse
import hashlib
import importlib.metadata
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import f1_score, roc_auc_score
from v13a_ngram_fusion import context, split, read, digest, check, FIELDS
from v13a_p1_word2 import sha_file, json_save, npz_save

VERSION=2
TASK="oof_0"
WIDTH=1024
POOL_TARGET=4800
DEV_SEED=2031
ARCH="qvo_lora_mean9_18_last"
TRAIN_SEED=2027+int(hashlib.sha256(TASK.encode()).hexdigest()[:7],16)


def rows_for(groups):
    return (np.asarray(groups,dtype=np.int64)[:,None]*3+np.arange(3)).ravel()


def pool_for(n,rep,light):
    # Exact lora_next.expanded_pool, including the original light extras.
    remaining=np.setdiff1d(np.arange(n),rep)
    added=np.random.default_rng(2028).choice(remaining,POOL_TARGET-len(rep),replace=False)
    return np.union1d(np.union1d(rep,added),light)


def dev_groups(folds,pool,n):
    eligible=np.setdiff1d(np.flatnonzero(folds!="0"),pool)
    check(len(eligible)>=n,"Insufficient outside-pool inner dev groups")
    return np.sort(np.random.default_rng(DEV_SEED).choice(eligible,n,replace=False))


def load_logits(root,cfg,rows,name=TASK):
    with np.load(root/f"task_{name}.npz",allow_pickle=False) as x:
        check(str(x["signature"])==digest(cfg) and np.array_equal(x["rows"],rows),
              f"Reference/cache row alignment mismatch: {root}/{name}")
        z=x["logits"].astype(np.float32)
    check(z.shape==(len(rows),3) and np.isfinite(z).all(),"Invalid logits")
    return z


def find_reference(a,pilot,pool,rows):
    candidates=[a.ref_4b_scale] if a.ref_4b_scale else sorted(p.parent for p in Path(".").glob("*/manifest.json"))
    matches=[]
    for root in candidates:
        path=root/"manifest.json"
        if not path.is_file(): continue
        try: r=read(path)
        except (OSError,ValueError):
            if a.ref_4b_scale: raise
            continue
        if not isinstance(r,dict): continue
        if (r.get("source_manifest_sha")==digest(pilot) and r.get("training_groups")==pool.tolist()
            and "4b" in str(r.get("model","")).lower() and not r.get("quantization")
            and all(r.get(k)==pilot[k] for k in ("architecture","epochs","max_len","rank","lr"))
            and (root/f"task_{TASK}.npz").is_file()):
            matches.append((root,r))
    check(len(matches)==1,"Need one matched V9B 4B 4800/384 reference; use --ref-4b-scale PATH. Matches: "+str([str(x[0]) for x in matches]))
    root,r=matches[0]
    return root,r,load_logits(root,r,rows)


def setup(a):
    a.standalone=False
    data=read(a.train)
    ctx=context(a,data)
    v9c,folds,langs,rep,light,selected=ctx
    pilot=read(a.pilot_dir/"manifest.json")
    check(pilot["architecture"]==ARCH and pilot["max_len"]==384 and pilot["epochs"]==2,
          "Unexpected historical architecture/length/epoch count")
    pool=pool_for(len(data),rep,light)
    outer=selected[folds[selected]=="0"]
    tr=pool[folds[pool]!="0"]
    dev=dev_groups(folds,pool,200)
    outer_rows=rows_for(outer)
    _,va,z9c,main,lightmask=split(a,ctx,TASK,len(data))
    check(np.array_equal(va,outer),"Original outer held-out rows differ")
    refroot,ref,z9b=find_reference(a,pilot,pool,outer_rows)
    prev=read(a.v12a/"manifest.json")
    checks=dict(source_manifest_sha=digest(pilot),ref_v9b_sha=digest(ref),ref_v9c_sha=digest(v9c),
        train_sha=sha_file(a.train),audit_sha=sha_file(a.audit),style_sha=sha_file(a.style),
        architecture=ARCH,max_len=WIDTH,training_groups=pool.tolist(),
        actual_train_groups=tr.tolist(),inner_dev_groups=dev.tolist(),outer_groups=outer.tolist())
    for k,v in checks.items():
        check(prev.get(k)==v,"V12A manifest mismatch: "+k)
    # Full pool; exclude every group in fold 0 and exact V12A inner dev.
    full=np.arange(len(data),dtype=np.int64)
    check(len(full)==19200,"Expected 19200 official training groups")
    check(np.sum(folds=="0")==3840,"Unexpected OOF 0 size")
    tr=np.setdiff1d(full[folds!="0"],dev)
    check(len(tr)==15160 and len(dev)==200 and (folds[tr]!="0").all()
          and (folds[dev]!="0").all() and not np.intersect1d(tr,dev).size
          and not np.intersect1d(tr,outer).size and not np.intersect1d(dev,outer).size,
          "Split leakage or unexpected size")
    train_rows,dev_rows=map(rows_for,(tr,dev))
    effective=int(ref["micro_batch"])*int(ref["accum"])
    check(effective==16 and effective==int(prev["micro_batch"])*int(prev["accum"]),
          "Effective batch mismatch")
    check(effective%a.micro_batch==0,"micro-batch must divide effective batch")
    a.accum=effective//a.micro_batch
    a.rank=int(ref["rank"]); a.lr=float(ref["lr"]); a.epochs=int(ref["epochs"]); a.no_checkpoint=False
    check(a.epochs==2 and a.rank==prev["rank"] and a.lr==prev["lr"],"Historical hyperparameter mismatch")
    if a.size==4:
        model_ref=prev; model_sha=prev["model_config_file_sha"]; quant=None
    else:
        model_ref=read(a.ref_8b/"manifest.json")
        model_sha=model_ref["model_config_sha"]; quant="nf4_double_quant_bfloat16"
        check(model_ref.get("source_manifest_sha")==digest(pilot)
              and model_ref.get("size")==8 and model_ref.get("architecture")==ARCH
              and model_ref.get("quantization")==quant and model_ref.get("max_len")==384
              and model_ref.get("rank")==a.rank and model_ref.get("lr")==a.lr
              and model_ref.get("epochs")==a.epochs
              and int(model_ref["micro_batch"])*int(model_ref["accum"])==effective,
              "8B reference mismatch")
    backbone=Path(a.backbone or model_ref["model"])
    check(backbone.is_dir(),"Local model directory not found; specify --backbone PATH")
    conf=read(backbone/"config.json")
    hidden={4:2560,8:4096}[a.size]
    check((conf.get("model_type"),conf.get("num_hidden_layers"),conf.get("hidden_size"))==("qwen3",36,hidden),
          "Unexpected Qwen3 backbone")
    weights=sorted(backbone.glob("*.safetensors"))
    weight_files=[[p.name,p.stat().st_size] for p in weights]
    check(bool(weights) and model_ref["weight_files"]==weight_files
          and sha_file(backbone/"config.json")==model_sha,
          "Backbone files/config differ from historical reference")
    spe=math.ceil(len(train_rows)/effective)
    cfg=dict(version=VERSION,architecture=ARCH,model=str(backbone.resolve()),size=a.size,
        model_type="4B_BF16" if a.size==4 else "8B_NF4",
        model_config_file_sha=model_sha,weight_files=weight_files,source_manifest_sha=digest(pilot),
        ref_v9b_sha=digest(ref),ref_v9c_sha=digest(v9c),ref_v12a_sha=digest(prev),
        train_sha=checks["train_sha"],audit_sha=checks["audit_sha"],style_sha=checks["style_sha"],
        training_groups=full.tolist(),actual_train_groups=tr.tolist(),inner_dev_groups=dev.tolist(),
        outer_groups=outer.tolist(),pool_seed=2028,dev_seed=DEV_SEED,seed=TRAIN_SEED,
        max_len=WIDTH,rank=a.rank,lr=a.lr,epochs=a.epochs,micro_batch=a.micro_batch,accum=a.accum,
        checkpoint=True,optimizer="adamw",weight_decay=.01,eval_every=a.eval_every,
        eval_steps=evaluation_steps(spe,a.epochs,a.eval_every),
        save_every=a.save_every,patience=a.patience,min_delta=a.min_delta,
        early_stop=not a.no_early_stop,minimum_epochs=1,primary_metric="inner_macro_f1",
        torch=package_version("torch"),transformers=package_version("transformers"))
    if quant:
        cfg.update(quantization=quant,model_config_sha=model_sha,ref_8b_sha=digest(model_ref),
                   bitsandbytes=package_version("bitsandbytes"),accelerate=package_version("accelerate"))
    z12a=load_logits(a.v12a,prev,outer_rows)
    print("Matched V9B:",refroot,"Matched V12A:",a.v12a,flush=True)
    print(f"Full pool={len(full)}; train={len(tr)} groups/{len(train_rows)} docs; "
          f"inner_dev={len(dev)} groups/{len(dev_rows)} docs; outer fold 0=3840 groups; "
          f"outer scored={len(outer)} groups/{len(outer_rows)} docs (representative {int(main.sum())})",flush=True)
    print(f"1024 tokens, {cfg['model_type']}, epochs={a.epochs}, micro-batch={a.micro_batch}, accum={a.accum}, "
          f"steps/epoch={spe}, total_steps={spe*a.epochs}, LR={a.lr}",flush=True)
    print("Inner evaluation steps:",cfg["eval_steps"],flush=True)
    return SimpleNamespace(data=data,cfg=cfg,backbone=backbone,tr=train_rows,dev=dev_rows,outer=outer_rows,
                           main=main,light=lightmask,z9b=z9b,z9c=z9c.astype(np.float32),
                           z12a=z12a,refroot=refroot)


def evaluation_steps(spe,epochs,interval):
    # If epoch end is too close to a scheduled evaluation, replace it.
    # Evaluations restart at each epoch; adjacent checkpoints cannot consume
    # two patience slots just a few optimizer updates apart.
    result=[]
    for e in range(epochs):
        offsets=list(range(interval,spe,interval))
        if offsets and spe-offsets[-1]<interval/2:
            offsets.pop()
        result.extend(e*spe+x for x in offsets+[spe])
    return result


def package_version(key):
    try: return importlib.metadata.version(key)
    except importlib.metadata.PackageNotFoundError: return "not_installed"


def ensure_output(a,cfg,refroot):
    check(a.output.resolve() not in {p.resolve() for p in (a.pilot_dir,a.v9c,refroot,a.v12a,a.ref_8b)},
          "Use separate output directory")
    a.output.mkdir(parents=True,exist_ok=True)
    p=a.output/"manifest.json"
    if p.exists():
        check(read(p)==cfg,"Configuration changed. Use new --output directory.")
    else:
        check(not list(a.output.glob("task_*")),"Existing tasks without manifest")
        json_save(p,cfg)


def state_cpu(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def tree_cpu(torch,obj):
    if isinstance(obj,torch.Tensor): return obj.detach().cpu()
    if isinstance(obj,dict): return {k:tree_cpu(torch,v) for k,v in obj.items()}
    if isinstance(obj,list): return [tree_cpu(torch,v) for v in obj]
    if isinstance(obj,tuple): return tuple(tree_cpu(torch,v) for v in obj)
    return obj


def apply_state(model,state):
    expected={n for n,p in model.named_parameters() if p.requires_grad}
    check(set(state)==expected,"Adapter parameter mismatch")
    ret=model.load_state_dict(state,strict=False)
    check(not ret.unexpected_keys and not (set(ret.missing_keys)&expected),"Incomplete adapter load")


def torch_save(torch,path,payload):
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,tmp)
    tmp.replace(path)


def save_resume(torch,path,cfg,model,opt,sched,step,total,nseen,best,history,anchor,stale,stopped):
    torch.cuda.synchronize()
    payload=dict(signature=digest(cfg),step=step,epoch_loss=float(total),epoch_seen=nseen,
                 state=state_cpu(model),optimizer=tree_cpu(torch,opt.state_dict()),scheduler=sched.state_dict(),
                 cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),best=best,
                 history=history,anchor=anchor,stale=stale,stopped=stopped)
    torch_save(torch,path,payload)
    print("Saved progress",step,path,flush=True)


def load_resume(torch,path,cfg,model,opt,sched,total_steps,spe,n_train,batch):
    r=torch.load(path,map_location="cpu",weights_only=True)
    check(r["signature"]==digest(cfg),"Resume config mismatch")
    s=int(r["step"])
    check(0<s<=total_steps and int(r["epoch_seen"])==min(((s-1)%spe+1)*batch,n_train),
          "Resume step/accounting mismatch")
    check(math.isfinite(r["epoch_loss"]),"Invalid saved loss")
    check(r["best"] is None or 0<r["best"]["step"]<=s,"Invalid best checkpoint")
    check(all(0<x["step"]<=s for x in r["history"]),"Invalid validation history")
    apply_state(model,r["state"])
    opt.load_state_dict(r["optimizer"]); sched.load_state_dict(r["scheduler"])
    check(sched.last_epoch==s,"Scheduler step mismatch")
    torch.set_rng_state(r["cpu_rng"]); torch.cuda.set_rng_state(r["cuda_rng"])
    print("Resumed after optimizer step",s,flush=True)
    return r


def inner_metric(rows,z):
    y=rows%3
    loss=float(np.mean(logsumexp(z.astype(np.float64),axis=1)-z[np.arange(len(rows)),y]))
    macro=float(f1_score(y,z.argmax(1),labels=[0,1,2],average="macro",zero_division=0))
    return macro,loss


def selection(best,anchor,stale,macro,loss,step,min_delta):
    # Save the exact best macro; patience resets only for meaningful progress.
    better=best is None or macro>best["macro"]+1e-12 or (abs(macro-best["macro"])<=1e-12 and loss<best["loss"])
    if anchor is None or macro>=anchor+min_delta:
        anchor=macro; stale=0
    else:
        stale+=1
    return better,anchor,stale


def tokenize(tok,data,rows):
    cache={}; lengths={}
    from lora_pilot import head_tail
    for i in range(0,len(rows),128):
        rr=rows[i:i+128]
        tt=[data[int(r)//3][FIELDS[int(r)%3]] for r in rr]
        tokens=tok(tt,add_special_tokens=False,truncation=False,verbose=False)["input_ids"]
        for row,t in zip(rr,tokens):
            lengths[int(row)]=len(t); cache[int(row)]=head_tail(t,WIDTH)
    return cache,lengths


def train(a,s):
    import torch
    from transformers import AutoModel,AutoTokenizer,AutoConfig
    from lora_pilot import make_model,make_batch
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(TRAIN_SEED)
    rng=np.random.default_rng(TRAIN_SEED)
    device=torch.device("cuda")
    free,tot=torch.cuda.mem_get_info()
    print(f"GPU {torch.cuda.get_device_name(0)} free={free/2**30:.2f}/{tot/2**30:.2f} GiB",flush=True)
    conf=AutoConfig.from_pretrained(str(s.backbone),local_files_only=True)
    check((conf.num_hidden_layers,conf.hidden_size)==(36,{4:2560,8:4096}[a.size]),"Wrong backbone")
    tok=AutoTokenizer.from_pretrained(str(s.backbone),local_files_only=True)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    check(pad is not None,"No pad/eos token")
    cache,lengths=tokenize(tok,s.data,np.union1d(np.union1d(s.tr,s.dev),s.outer))
    batch=a.micro_batch*a.accum
    tr,dev,outer=s.tr,s.dev,s.outer
    full_spe=math.ceil(len(tr)/batch)
    epochs=a.epochs
    if a.smoke:
        worst=np.asarray(sorted(tr,key=lambda i:len(cache[int(i)]),reverse=True)[:2*batch],dtype=np.int64)
        # First two updates stress longest sequences, later updates use randomly drawn real docs.
        remaining=np.setdiff1d(tr,worst)
        sample=np.random.default_rng(TRAIN_SEED+1).choice(remaining,(a.smoke_steps-2)*batch,replace=False)
        tr=np.concatenate([worst,sample])
        dev=np.asarray(sorted(dev,key=lambda i:len(cache[int(i)]),reverse=True)[:12],dtype=np.int64)
        outer=np.asarray(sorted(outer,key=lambda i:len(cache[int(i)]),reverse=True)[:12],dtype=np.int64)
        epochs=1
        print("Smoke longest sequence:",max(len(cache[int(i)]) for i in tr),flush=True)
    spe=math.ceil(len(tr)/batch); steps=spe*epochs
    warm=max(1,math.ceil(steps*.05))
    def lr_factor(step):
        if step<warm: return max(.1,(step+1)/warm)
        return .15+.85*.5*(1+math.cos(math.pi*min(1.,(step-warm)/max(1,steps-warm))))
    if a.size==8:
        from v11a_qlora_resume import load_model
        model,modules=load_model(torch,s.backbone,a)
    else:
        backbone=AutoModel.from_pretrained(str(s.backbone),torch_dtype=torch.bfloat16,local_files_only=True)
        model,modules=make_model(torch,backbone,a)
        model=model.to(device)
    check(modules==108,"Expected 108 LoRA modules")
    params=[p for p in model.parameters() if p.requires_grad]
    print("LoRA modules",modules,"trainable",sum(p.numel() for p in params),flush=True)
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.01)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_factor)
    F=torch.nn.functional
    def predict(rows):
        model.eval()
        out=[]
        # <= training micro-batch for safe 1024-token eval (no backward).
        with torch.inference_mode(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            for i in range(0,len(rows),a.micro_batch):
                x,m=make_batch(torch,cache,rows[i:i+a.micro_batch],pad,device)
                out.append(model(x,m).float().cpu().numpy())
        z=np.concatenate(out)
        check(z.shape==(len(rows),3) and np.isfinite(z).all(),"Nonfinite evaluation logits")
        return z
    progress=a.output/f"task_{TASK}.resume.pt"
    completed=0; resumed_total=0.; resumed_seen=0; best=None; history=[]; anchor=None; stale=0; stopped=False
    if not a.smoke and progress.is_file():
        r=load_resume(torch,progress,s.cfg,model,opt,sched,steps,spe,len(tr),batch)
        completed=int(r["step"]); resumed_total=r["epoch_loss"]; resumed_seen=r["epoch_seen"]
        best=r["best"]; history=r["history"]; anchor=r["anchor"]; stale=r["stale"]; stopped=r["stopped"]
        del r
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    global_step=completed
    interval_loss=0.; interval_n=0; interval_steps=0; train_seconds=0.
    eval_steps=set(evaluation_steps(spe,epochs,a.eval_every))
    durations=[]
    for epoch in range(epochs):
        # Generate prior permutations even after resume to preserve original RNG order.
        perm=tr if a.smoke else rng.permutation(tr)
        estart=epoch*spe
        if stopped or completed>=estart+spe: continue
        offset=max(0,completed-estart)
        total=resumed_total if offset else 0.; nseen=resumed_seen if offset else 0
        model.train()
        for i in range(offset*batch,len(perm),batch):
            tick=time.perf_counter()
            rr=perm[i:i+batch]
            opt.zero_grad(set_to_none=True)
            batch_loss=torch.zeros((),device=device)
            for j in range(0,len(rr),a.micro_batch):
                r=rr[j:j+a.micro_batch]
                ids,mask=make_batch(torch,cache,r,pad,device)
                y=torch.as_tensor(r%3,dtype=torch.long,device=device)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    z=model(ids,mask)
                    losses=F.cross_entropy(z.float(),y,reduction="sum")
                    loss=losses/len(rr)
                loss.backward(); batch_loss+=losses.detach()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step(); sched.step(); global_step+=1
            bl=float(batch_loss.item())
            total+=bl; nseen+=len(rr); interval_loss+=bl; interval_n+=len(rr); interval_steps+=1
            durations.append(time.perf_counter()-tick)
            train_seconds+=durations[-1]
            check(math.isfinite(bl),"Nonfinite loss")
            end_epoch=nseen==len(perm)
            if global_step==1 or global_step%25==0 or end_epoch:
                free,_=torch.cuda.mem_get_info()
                print(f"epoch {epoch+1}/{epochs} step {global_step}/{steps} "
                      f"epoch_loss={total/nseen:.5f} recent_loss={interval_loss/interval_n:.5f} "
                      f"sec/update={train_seconds/max(1,global_step-completed):.2f} "
                      f"peak_gpu={torch.cuda.max_memory_allocated()/2**30:.2f} GiB "
                      f"reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB free={free/2**30:.2f} GiB",flush=True)
                interval_loss=0.; interval_n=0; interval_steps=0
            evaluate=global_step in eval_steps
            if evaluate:
                # Never evaluate outer OOF during model selection.
                t_eval=time.perf_counter()
                macro,vloss=inner_metric(dev,predict(dev))
                better,anchor,stale=selection(best,anchor,stale,macro,vloss,global_step,a.min_delta)
                if better:
                    best=dict(step=global_step,macro=macro,loss=vloss,state=state_cpu(model))
                history.append(dict(step=global_step,epoch=epoch+1,macro=macro,val_loss=vloss,
                                    best_step=best["step"],stale=stale,eval_seconds=time.perf_counter()-t_eval,
                                    training_epoch_loss=total/nseen))
                print(f"Inner dev step={global_step}, macro={macro:.6f}, loss={vloss:.6f}, "
                      f"best_step={best['step']} stale={stale}/{a.patience}",flush=True)
                # At least one full epoch; default cap stays the V9B two epochs.
                stopped=not a.no_early_stop and global_step>=spe and stale>=a.patience
                model.train()
            if not a.smoke and (global_step%a.save_every==0 or evaluate or stopped):
                save_resume(torch,progress,s.cfg,model,opt,sched,global_step,total,nseen,
                            best,history,anchor,stale,stopped)
                if evaluate: save_csv(a.output/"validation_curve.csv",history)
            if stopped:
                print("Early stopping triggered by INNER dev only.",flush=True); break
    check(best is not None,"No inner validation checkpoint")
    # last model remains intact even when best is earlier; outer labels now used only for reporting.
    last_state=state_cpu(model); zlast=predict(outer)
    apply_state(model,best["state"]); zbest=predict(outer)
    if a.smoke:
        if len(durations)>2:
            representative=float(np.mean(durations[2:]))
            print(f"Representative smoke ({len(durations)-2} updates): {representative:.2f} sec/update; "
                  f"full train-only estimate={representative*full_spe*a.epochs/3600:.2f} hours; "
                  f"first two worst-length updates={durations[:2]}",flush=True)
        print(f"Smoke passed: training + inner + outer forward. peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB; "
              f"train sec/update={train_seconds/max(1,global_step-completed):.2f}; "
              f"approx full train-only hours={train_seconds/max(1,global_step-completed)*full_spe*a.epochs/3600:.2f}. "
              "No checkpoint or logits saved. Estimate excludes startup/evaluation/checkpoint I/O.",flush=True)
        return
    # Each final pair is atomic per file; completion marker only after both are written.
    for tag,state,z,step in [("last",last_state,zlast,global_step),("best",best["state"],zbest,best["step"])]:
        stem=f"task_{TASK}" if tag=="best" else f"task_{TASK}_last"
        torch_save(torch,a.output/(stem+".pt"),dict(state=state,config=s.cfg,task=TASK,step=step,selection=tag))
        npz_save(a.output/(stem+".npz"),rows=outer,logits=z,signature=digest(s.cfg),
                 lengths=np.asarray([lengths[int(r)] for r in outer]))
    save_csv(a.output/"validation_curve.csv",history)
    json_save(a.output/"training_summary.json",dict(signature=digest(s.cfg),best_step=best["step"],
        best_inner_macro=best["macro"],best_inner_loss=best["loss"],last_step=global_step,
        planned_steps=steps,early_stopped=stopped,session_seconds=time.perf_counter()-start,
        peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30))
    progress.unlink(missing_ok=True)
    report(a,s)


def save_csv(path,rows):
    tmp=path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False); tmp.replace(path)


def report(a,s):
    p=a.output/"training_summary.json"
    check(p.is_file() and read(p)["signature"]==digest(s.cfg),"Training not complete")
    best=load_logits(a.output,s.cfg,s.outer)
    last=load_logits(a.output,s.cfg,s.outer,TASK+"_last")
    with np.load(a.output/f"task_{TASK}.npz",allow_pickle=False) as f: lengths=f["lengths"]
    check(lengths.shape==s.outer.shape,"Length row mismatch")
    y=s.outer%3; base=s.z9b.argmax(1)
    arm="V12B" if a.size==4 else "V12C"
    variants={"V9B_384":s.z9b,"V9C_full_384":s.z9c,"V12A_1024_best":s.z12a,
              arm+"_1024_last":last,arm+"_1024_best":best}
    subsets={"all":np.ones(len(y),bool),"short_384":lengths<=384,"long_384":lengths>384,
             "385_768":(lengths>384)&(lengths<=768),"769_1024":(lengths>768)&(lengths<=1024),
             "1025_plus":lengths>1024}
    records=[]
    for label,mask in subsets.items():
        m=mask&s.main
        if not m.any():continue
        hl=mask&s.light&(y==2)
        f0=f1_score(y[m],base[m],labels=[0,1,2],average="macro",zero_division=0)
        for name,z in variants.items():
            pred=z.argmax(1)
            f=f1_score(y[m],pred[m],labels=[0,1,2],average=None,zero_division=0)
            binary=m&(y!=1)
            auc=roc_auc_score(y[binary]==2,(z[:,2]-z[:,0])[binary]) if len(np.unique(y[binary]))==2 else np.nan
            records.append(dict(task=TASK,subset=label,model=name,n=int(m.sum()),macro=float(f.mean()),
                delta_vs_v9b=float(f.mean()-f0),HWT=f[0],LGT=f[1],HLT=f[2],fixed=int((m&(base!=y)&(pred==y)).sum()),
                broken=int((m&(base==y)&(pred!=y)).sum()),HWT_to_HLT=int((m&(y==0)&(pred==2)).sum()),
                HLT_to_HWT=int((m&(y==2)&(pred==0)).sum()),light_n=int(hl.sum()),
                light_recall=float((pred[hl]==2).mean()) if hl.any() else np.nan,auc_HWT_HLT=auc))
    all_rows=[r for r in records if r["subset"]=="all"]
    save_csv(a.output/"long_context_scores.csv",all_rows)
    save_csv(a.output/"long_context_details.csv",records)
    print(pd.DataFrame(all_rows).to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("--v9c",type=Path,default=Path("v9c_4b_full"))
    p.add_argument("--pilot-dir",type=Path,default=Path("v8_lora_pilot"))
    p.add_argument("--audit",type=Path,default=Path("audit.csv"))
    p.add_argument("--style",type=Path,default=Path("style_oof.csv"))
    p.add_argument("--ref-4b-scale",type=Path)
    p.add_argument("--backbone",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--fold",type=int,choices=(0,),default=0)
    p.add_argument("--size",type=int,choices=(4,8),default=4)
    p.add_argument("--v12a",type=Path,default=Path("v12a_4b_1024_pilot"))
    p.add_argument("--ref-8b",type=Path,default=Path("v11b_8b_nf4_4800_mb1"))
    p.add_argument("--smoke-steps",type=int,default=2)
    p.add_argument("--micro-batch",type=int,choices=(1,2,4,8),default=None)
    p.add_argument("--eval-every",type=int,default=250)
    p.add_argument("--save-every",type=int,default=25)
    p.add_argument("--patience",type=int,default=3)
    p.add_argument("--min-delta",type=float,default=.002)
    p.add_argument("--no-early-stop",action="store_true",help="Run both epochs; still report best and last")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--check",action="store_true")
    g.add_argument("--smoke",action="store_true")
    g.add_argument("--report-only",action="store_true")
    a=p.parse_args()
    if a.micro_batch is None: a.micro_batch=2 if a.size==4 else 1
    if a.output is None: a.output=Path("v12b_4b_1024_full" if a.size==4 else "v12c_8b_nf4_1024_full")
    check(min(a.eval_every,a.save_every,a.patience)>0 and 0<a.min_delta<1
          and 2<=a.smoke_steps<=100,"Invalid validation/smoke settings")
    check(a.smoke or a.smoke_steps==2,"--smoke-steps requires --smoke")
    s=setup(a)
    if a.check:
        print("Check passed; no GPU loaded, no output written.",flush=True);return
    if a.smoke:
        train(a,s);return
    if a.report_only:
        check(read(a.output/"manifest.json")==s.cfg,"Report configuration mismatch")
        report(a,s);return
    ensure_output(a,s.cfg,s.refroot)
    if (a.output/"training_summary.json").exists():
        report(a,s);return
    train(a,s)


if __name__=="__main__":
    main()
