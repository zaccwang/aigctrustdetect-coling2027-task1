"""V12C optimizer loop adapted for Llama, one planned epoch, independent inner best."""
import math,time
import numpy as np
from v12b_full import (TASK,TRAIN_SEED,check,load_resume,save_resume,evaluation_steps,inner_metric,selection,state_cpu,apply_state,torch_save,npz_save,save_csv,json_save,digest)
from v27a_model import tokenize
from shared import report
def train(a,s):
    import torch
    from transformers import AutoModel,AutoTokenizer,AutoConfig
    from lora_pilot import make_batch
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(TRAIN_SEED)
    rng=np.random.default_rng(TRAIN_SEED)
    device=torch.device("cuda")
    free,tot=torch.cuda.mem_get_info()
    print(f"GPU {torch.cuda.get_device_name(0)} free={free/2**30:.2f}/{tot/2**30:.2f} GiB",flush=True)
    conf=AutoConfig.from_pretrained(str(s.backbone),local_files_only=True)
    check((conf.model_type,conf.num_hidden_layers,conf.hidden_size)==("llama",32,4096),"Wrong Llama backbone")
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
    from v27a_model import load_model
    model,modules=load_model(torch,s.backbone,a)
    check(modules==96,"Expected 96 LoRA modules")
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

