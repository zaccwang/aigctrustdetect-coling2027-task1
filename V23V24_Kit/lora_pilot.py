"""V8: Qwen3 supervised LoRA pilot, using official training groups only.
Default: one Group CV fold plus German and Chinese LOLO. Each task starts
from the original frozen checkpoint. Full CV is optional and cached by task.
No PEFT dependency, no new pretrained model download, no validation early stop.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from local_patch import FIELDS, get_context, frozen_base

VERSION=1
SEED=2027
FUSION_WEIGHTS=(2.,4.,8.,16.)
TARGETS=("q_proj","v_proj","o_proj")


def rows_for(groups):
    return (np.asarray(groups)[:,None]*3+np.arange(3)).reshape(-1)


def head_tail(ids, max_len):
    # Independent document preprocessing, retaining both ends when truncated.
    if len(ids)<=max_len:
        return ids
    first=(max_len+1)//2
    return ids[:first]+ids[-(max_len-first):]


def tasks_for(d,a,selected,all_splits):
    splits={"oof":d.fold.to_numpy()[::3],"lolo":a.language.to_numpy()}
    tasks=[]
    for split,groups in splits.items():
        held_values=list(np.unique(groups[selected]))
        if not all_splits:
            if split=="oof":
                held_values=held_values[:1]
            else:
                held_values=[v for v in held_values if str(v) in ("de","zh")]
                if len(held_values)!=2:
                    raise ValueError("German/Chinese LOLO groups missing")
        for held in held_values:
            train=selected[groups[selected]!=held]
            valid=selected[groups[selected]==held]
            if not len(train) or not len(valid) or np.intersect1d(train,valid).size:
                raise ValueError("Invalid held-out groups")
            if not np.all(groups[train]!=held) or not np.all(groups[valid]==held):
                raise ValueError("Group leakage")
            tasks.append((split,str(held),train,valid))
    return tasks


def encode_texts(tok, path, selected, max_len):
    raw=json.loads(path.read_text(encoding="utf-8-sig"))
    result={}
    docids=rows_for(selected)
    for start in range(0,len(docids),128):
        ids=docids[start:start+128]
        texts=[raw[int(row)//3][FIELDS[int(row)%3]] for row in ids]
        tokenized=tok(texts,add_special_tokens=False,truncation=False,verbose=False)["input_ids"]
        for row,t in zip(ids,tokenized):
            result[int(row)]=head_tail(t,max_len)
    return result


def make_model(torch, backbone, args):
    nn=torch.nn
    F=torch.nn.functional
    for p in backbone.parameters():
        p.requires_grad_(False)

    class LoRALinear(nn.Module):
        def __init__(self,base):
            super().__init__()
            self.base=base
            self.a=nn.Linear(base.in_features,args.rank,bias=False,dtype=torch.float32)
            self.b=nn.Linear(args.rank,base.out_features,bias=False,dtype=torch.float32)
            nn.init.kaiming_uniform_(self.a.weight,a=math.sqrt(5))
            nn.init.zeros_(self.b.weight)
            self.drop=nn.Dropout(.05)
            self.scale=16./args.rank

        def forward(self,x):
            original=self.base(x)
            update=self.b(self.a(self.drop(x).float()))
            return original+(update*self.scale).to(original.dtype)

    matches=[(name,mod) for name,mod in backbone.named_modules()
             if name.rsplit(".",1)[-1] in TARGETS and isinstance(mod,nn.Linear)]
    if len(matches)<3 or backbone.config.num_hidden_layers<18:
        raise ValueError("Expected a Qwen3-compatible backbone with q/v/o projections")
    for name,mod in matches:
        parent,key=name.rsplit(".",1)
        setattr(backbone.get_submodule(parent),key,LoRALinear(mod))
    backbone.config.use_cache=False
    # Newer Transformers supports nonreentrant checkpointing; fallback for old
    # local installs. Input gradients are needed by reentrant checkpointing.
    if not args.no_checkpoint:
        try:
            backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant":False})
        except TypeError:
            backbone.gradient_checkpointing_enable()
        if hasattr(backbone,"enable_input_require_grads"):
            backbone.enable_input_require_grads()

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=backbone
            hidden=backbone.config.hidden_size
            self.head=nn.Sequential(nn.LayerNorm(3*hidden),nn.Dropout(.15),
                                    nn.Linear(3*hidden,3))
        def forward(self,input_ids,attention_mask):
            out=self.backbone(input_ids=input_ids,attention_mask=attention_mask,
                              output_hidden_states=True,use_cache=False,return_dict=True)
            mask=attention_mask.unsqueeze(-1).float()
            pooled=[]
            for h in (out.hidden_states[9],out.hidden_states[18],out.last_hidden_state):
                z=(h.float()*mask).sum(1)/mask.sum(1).clamp_min(1.)
                pooled.append(F.normalize(z,dim=1)*math.sqrt(z.shape[-1]))
            return self.head(torch.cat(pooled,dim=1))

    return Classifier(),len(matches)


def make_batch(torch, token_cache, rows, pad, device):
    seqs=[token_cache[int(r)] or [pad] for r in rows]
    width=max(map(len,seqs))
    # Align to tensor-core-friendly multiples of 8.
    width=(width+7)//8*8
    ids=torch.full((len(rows),width),pad,dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,s in enumerate(seqs):
        ids[i,:len(s)]=torch.tensor(s,dtype=torch.long)
        mask[i,:len(s)]=1
    return ids.to(device),mask.to(device)


def train_task(torch, AutoModel, model_name, token_cache, pad, train_rows,
               valid_rows, args, task_seed, smoke=False):
    F=torch.nn.functional
    torch.manual_seed(task_seed)
    rng=np.random.default_rng(task_seed)
    device=torch.device("cuda")
    backbone=AutoModel.from_pretrained(model_name,torch_dtype=torch.bfloat16,
                                      local_files_only=True)
    model,modules=make_model(torch,backbone,args)
    model=model.to(device)
    params=[p for p in model.parameters() if p.requires_grad]
    print("LoRA modules:",modules,"trainable parameters:",sum(p.numel() for p in params),flush=True)
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    batch_size=args.micro_batch*args.accum
    epochs=1 if smoke else args.epochs
    if smoke:
        train_rows=train_rows[:min(len(train_rows),batch_size*2)]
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
    for epoch in range(epochs):
        model.train()
        perm=rng.permutation(train_rows)
        total=torch.zeros((),device=device)
        nseen=0
        for start in range(0,len(perm),batch_size):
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
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            sched.step()
            global_step+=1
            if global_step==1 or global_step%25==0 or global_step==steps:
                avg=total.item()/nseen
                if not math.isfinite(avg):
                    raise ValueError("Nonfinite training loss")
                print(f"  epoch {epoch+1}/{epochs} step {global_step}/{steps} loss={avg:.4f} "
                      f"peak_gpu={torch.cuda.max_memory_allocated()/2**30:.2f} GiB",flush=True)
        print(f"  epoch {epoch+1} complete, loss={total.item()/nseen:.4f}",flush=True)
    model.eval()
    result=[]
    with torch.inference_mode(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        for lo in range(0,len(valid_rows),args.micro_batch*2):
            rr=valid_rows[lo:lo+args.micro_batch*2]
            ids,mask=make_batch(torch,token_cache,rr,pad,device)
            result.append(model(ids,mask).float().cpu().numpy())
    pred=np.concatenate(result)
    if pred.shape!=(len(valid_rows),3) or not np.isfinite(pred).all():
        raise ValueError("Invalid held-out logits")
    state={name:p.detach().cpu().clone() for name,p in model.named_parameters() if p.requires_grad}
    del opt,sched,params,model,backbone
    torch.cuda.empty_cache()
    return pred,state


def fusion(pred,effective,logits,weight):
    # Only HWT vs HLT is revised. No pairing, no fitted calibration.
    out=pred.copy()
    gate=pred!=1
    margin=effective+weight*np.tanh((logits[:,2]-logits[:,0])/2.)
    out[gate]=np.where(margin[gate]>0.,2,0)
    return out


def evaluate_tasks(ctx,baseline,completed,out):
    d,a,y,_,_,_,selected,rep,light,_=ctx
    edit=a.edit_R.to_numpy()
    rep_docs=set(map(int,rows_for(rep)))
    light_docs=set(map(int,rows_for(light)))
    results=[]; details=[]; signals=[]
    def evaluate_block(split,held,ids,lg,dest):
        # Main F1 only on the representative random subset; additional light
        # groups are evaluated separately and never alter representative F1.
        main=np.asarray([int(i) in rep_docs for i in ids])
        diag=np.asarray([int(i) in light_docs and i%3==2 for i in ids])
        orig,margin,gate,corr,pred=baseline[split]
        old=pred[ids]
        effective=(margin+np.where(gate,corr,0.))[ids]
        variants=[("v6",0.,old),("lora_only",0.,lg.argmax(1))]
        variants.extend(("v6_lora",w,fusion(old,effective,lg,w)) for w in FUSION_WEIGHTS)
        for model,w,p in variants:
            f=f1_score(y[ids][main],p[main],labels=[0,1,2],average=None,zero_division=0)
            rec=[]
            for lo,hi in [(0.,.05),(.05,.2),(.2,.4)]:
                if lo==0.:
                    m=diag
                else:
                    m=main&(ids%3==2)&(edit[ids//3]>lo)&(edit[ids//3]<=hi)
                rec.append(float((p[m]==2).mean()) if m.any() else np.nan)
            dest.append([split,held,model,w,int(main.sum()),float(f.mean()),*f,*rec,int(diag.sum()),
                         int(((p!=old)&main).sum())])
        for subset,m in [("representative",main),("light_all",np.asarray([int(i) in light_docs for i in ids]))]:
            z=m&(ids%3!=1)
            yy=y[ids][z]==2
            if len(np.unique(yy))==2:
                signals.append([split,held,subset,int(z.sum()),
                                roc_auc_score(yy,effective[z]),
                                roc_auc_score(yy,(lg[:,2]-lg[:,0])[z])])
    for split,held,ids,lg in completed:
        evaluate_block(split,held,ids,lg,details)
    for split in ("oof","lolo"):
        runs=[r for r in completed if r[0]==split]
        if not runs:continue
        ids=np.concatenate([r[2] for r in runs])
        lg=np.concatenate([r[3] for r in runs])
        if len(np.unique(ids))!=len(ids):
            raise ValueError("Duplicate predictions within a split")
        evaluate_block(split,"+".join(r[1] for r in runs),ids,lg,results)
    cols=["split","held","model","weight","n_representative","macro","HWT","LGT","HLT",
          "recall_0_5_all","recall_5_20","recall_20_40","n_light_HLT","changed"]
    pd.DataFrame(results,columns=cols).to_csv(out/"lora_scores.csv",index=False)
    pd.DataFrame(details,columns=cols).to_csv(out/"lora_details.csv",index=False)
    pd.DataFrame(signals,columns=["split","held","subset","n_HWT_HLT","auc_v6","auc_lora"]).to_csv(
        out/"lora_signal.csv",index=False)
    print(pd.DataFrame(results,columns=cols).to_string(index=False),flush=True)
    print("Share",out/"lora_scores.csv",out/"lora_details.csv",out/"lora_signal.csv",flush=True)


def main(args):
    import torch
    import transformers
    from transformers import AutoModel,AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Activate your GPU PyTorch venv.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This pilot requires a CUDA GPU with BF16 support")
    torch.set_float32_matmul_precision("high")
    print("GPU:",torch.cuda.get_device_name(0),flush=True)

    # Reuse the exact V7 representative/extra group selection and frozen V6.
    patch_manifest=json.loads((args.patch_dir/"manifest.json").read_text(encoding="utf8"))
    args.out=args.patch_dir
    args.pilot=int(patch_manifest["pilot"])
    args.seed=int(patch_manifest["seed"])
    args.group_chunk=int(patch_manifest["group_chunk"])
    args.model=patch_manifest["model"]
    args.command="evaluate"
    ctx=get_context(args)
    d,a,y,_,_,_,selected,rep,light,model_name=ctx
    baseline=frozen_base(args,ctx)
    tasks=tasks_for(d,a,selected,args.all_splits)
    print("Selected groups:",len(selected),"representative:",len(rep),"tasks:",
          [(s,h,len(t),len(v)) for s,h,t,v in tasks],flush=True)
    cfg=dict(version=VERSION,patch_manifest=patch_manifest,model=model_name,
             epochs=args.epochs,max_len=args.max_len,rank=args.rank,lr=args.lr,
             micro_batch=args.micro_batch,accum=args.accum,checkpoint=not args.no_checkpoint,
             architecture="qvo_lora_mean9_18_last",torch=str(torch.__version__),
             transformers=str(transformers.__version__))
    signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    out=args.run_dir
    if not args.smoke:
        out.mkdir(parents=True,exist_ok=True)
        manifest=out/"manifest.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf8"))!=cfg:
            if list(out.glob("task_*.npz")) or list(out.glob("task_*.pt")):
                raise ValueError("Training configuration changed; use a new --run-dir")
        tmp=manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg,ensure_ascii=False),encoding="utf8")
        tmp.replace(manifest)
    tok=None
    token_cache=None
    completed=[]
    for split,held,train_groups,valid_groups in tasks:
        name=f"{split}_{held}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+",name):
            raise ValueError("Unexpected split identifier")
        path=out/f"task_{name}.npz"
        valid=rows_for(valid_groups)
        train=rows_for(train_groups)
        if not args.smoke and path.exists():
            with np.load(path,allow_pickle=False) as z:
                if str(z["signature"])!=signature or not np.array_equal(z["rows"],valid):
                    raise ValueError(f"Cache mismatch {path}")
                pred=z["logits"]
            if pred.shape!=(len(valid),3) or not np.isfinite(pred).all():
                raise ValueError(f"Invalid cached logits {path}")
            print("Reuse",path,flush=True)
        else:
            if tok is None:
                tok=AutoTokenizer.from_pretrained(model_name,local_files_only=True)
                token_cache=encode_texts(tok,args.train,selected,args.max_len)
                pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                if pad is None:raise ValueError("No padding token")
            task_seed=SEED+int(hashlib.sha256(name.encode()).hexdigest()[:7],16)
            torch.cuda.reset_peak_memory_stats()
            print("Training",name,"train docs",len(train),"held-out docs",len(valid),flush=True)
            pred,state=train_task(torch,AutoModel,model_name,token_cache,pad,train,valid,args,
                                  task_seed,smoke=args.smoke)
            if args.smoke:
                print("Smoke test passed (training + prediction); no fold cache saved.",flush=True)
                return
            adapter_path=out/f"task_{name}.pt"
            temp=adapter_path.with_suffix(".tmp")
            torch.save({"state":state,"config":cfg,"task":name},temp)
            temp.replace(adapter_path)
            temp=path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f,rows=valid,logits=pred,signature=signature)
            temp.replace(path)
        completed.append((split,held,valid,pred))
        # Write progress CSVs after each completed task, so interruptions retain results.
        evaluate_tasks(ctx,baseline,completed,out)
    print("Completed",len(completed),"tasks.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("--src",type=Path,default=Path("v32_features"))
    p.add_argument("--v5",type=Path,default=Path("v5_specialist"))
    p.add_argument("--v6",type=Path,default=Path("v6_mlp"))
    p.add_argument("--patch-dir",type=Path,default=Path("v7_patch_pilot"))
    p.add_argument("--run-dir",type=Path,default=Path("v8_lora_pilot"))
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--max-len",type=int,default=384)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--micro-batch",type=int,default=4)
    p.add_argument("--accum",type=int,default=4)
    p.add_argument("--no-checkpoint",action="store_true")
    p.add_argument("--all-splits",action="store_true")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if min(args.epochs,args.rank,args.micro_batch,args.accum)<1 or args.max_len<8 or args.lr<=0:
        p.error("Invalid hyperparameters")
    main(args)
