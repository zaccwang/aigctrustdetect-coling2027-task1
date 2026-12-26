"""V28A full-pool final refit, no validation/test access, fixed 3225 primary export.
Place beside shared.py in V23V24_Kit. Run from project root.
3600-step secondary export (all docs seen) is predeclared and optional.
"""
import argparse, math, time, hashlib, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import shared as sh
from v13a_ngram_fusion import FIELDS, read, digest, check
from v13a_p1_word2 import sha_file, json_save

core=sh.core
DEFAULT='v28a_8b_nf4_full_refit'
TASK='full_refit'
N_GROUPS=19200
N_DOCS=N_GROUPS*3
EFFECTIVE=16
SPE=3600
SCHEDULE=7200
PRIMARY=3225
SECONDARY=3600
SOUP_STEPS=(3100,3200,3225)
MILESTONES=(*SOUP_STEPS,SECONDARY)
SEED=sh.seed('oof_0')
TOKEN_FILES=('tokenizer.json','tokenizer_config.json','special_tokens_map.json',
             'added_tokens.json','vocab.json','merges.txt','tokenizer.model')

def lr_factor(step):
    warm=360
    if step<warm:return max(.1,(step+1)/warm)
    return .15+.85*.5*(1+math.cos(math.pi*min(1.,(step-warm)/(SCHEDULE-warm))))

def order():
    # Same document-level shuffle as V12C; all three rows per group in the pool.
    return np.random.default_rng(SEED).permutation(core.rows_for(np.arange(N_GROUPS)))

def coverage(perm,step,langs):
    seen=perm[:step*EFFECTIVE]
    counts=np.bincount(seen//3,minlength=N_GROUPS)
    out=dict(step=step,docs_seen=int(len(seen)),docs_total=N_DOCS,
             groups_any=int((counts>0).sum()),groups_all3=int((counts==3).sum()),
             class_seen=np.bincount(seen%3,minlength=3).tolist(),
             language_seen={str(k):int((langs[seen//3]==k).sum()) for k in sorted(set(langs))})
    return out

def setup(a):
    data,ctx,pilot,pool=sh.input_data(a)
    old=read(a.v12c/'manifest.json'); summ=read(a.v12c/'training_summary.json')
    source=sh.source_check(a,ctx,pilot,old)
    expected=dict(architecture=core.ARCH,size=8,model_type='8B_NF4',
        quantization='nf4_double_quant_bfloat16',rank=8,lr=.0001,epochs=2,
        max_len=1024,optimizer='adamw',weight_decay=.01,checkpoint=True)
    check(all(old.get(k)==v for k,v in expected.items()),'V12C reference recipe mismatch')
    check(old['micro_batch']*old['accum']==EFFECTIVE and old['seed']==SEED
          and old['training_groups']==list(range(N_GROUPS)),'V12C reference pool or seed mismatch')
    check(summ['signature']==digest(old) and summ['best_step']==2250,
          'Expected original V12C best step 2250')
    tr,dev,outer=sh.partition(ctx,pool,'oof_0',True)
    check(all(old[k]==v.tolist() for k,v in [('actual_train_groups',tr),
          ('inner_dev_groups',dev),('outer_groups',outer)]),'V12C split mismatch')
    folds=ctx[1]; langs=np.asarray(ctx[2])
    full=np.arange(N_GROUPS)
    union=np.concatenate([tr,dev,full[folds=='0']])
    check(len(union)==N_GROUPS and np.array_equal(np.sort(union),full),
          'Training + inner + complete held fold must reconstruct all official groups')
    check(len(data)==N_GROUPS and len({x['group_id'] for x in data})==N_GROUPS,
          'Unexpected official group set')
    check(all(isinstance(x.get(k),str) for x in data for k in FIELDS),'Invalid official text')
    backbone=a.backbone or Path(old['model'])
    conf=read(backbone/'config.json')
    check((conf.get('model_type'),conf.get('num_hidden_layers'),conf.get('hidden_size'))==('qwen3',36,4096),
          'Unexpected Qwen3 Embedding 8B config')
    weights=sorted(backbone.glob('*.safetensors'))
    check(weights and [[p.name,p.stat().st_size] for p in weights]==old['weight_files']
          and sha_file(backbone/'config.json')==old['model_config_sha'],'Backbone differs from V12C')
    toks={n:sha_file(backbone/n) for n in TOKEN_FILES if (backbone/n).is_file()}
    check('tokenizer.json' in toks or 'tokenizer.model' in toks or 'vocab.json' in toks,'Tokenizer missing')
    # Pin bytes for this new refit, so a resume cannot silently use a replaced shard.
    print('Verifying and hashing backbone files (HDD may take a few minutes)...',flush=True)
    wh=[[p.name,p.stat().st_size,sha_file(p)] for p in weights]
    perm=order()
    check(len(perm)==N_DOCS and np.array_equal(np.sort(perm),np.arange(N_DOCS)),'Invalid training permutation')
    cfg=dict(version=1,experiment='V28A',task=TASK,**expected,**source,
        ref_v12c_sha=digest(old),ref_v12c_summary_sha=sha_file(a.v12c/'training_summary.json'),
        ref_v9c_sha=digest(ctx[0]),historical_best_steps=[2250,2843],
        historical_steps_per_epoch=2843,model=str(backbone.resolve()),
        model_config_sha=old['model_config_sha'],weight_files=old['weight_files'],weight_hashes=wh,
        tokenizer_hashes=toks,training_groups=full.tolist(),actual_train_groups=full.tolist(),
        inner_dev_groups=[],outer_groups=[],seed=SEED,steps_per_epoch=SPE,scheduler_total_steps=SCHEDULE,
        scheduler_warmup_steps=360,primary_step=PRIMARY,secondary_step=SECONDARY,
        checkpoint_soup_steps=list(SOUP_STEPS),selection='fixed_step_no_validation',
        token_policy='no_special_tokens_head_tail',permutation_sha=hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest(),
        micro_batch=a.micro_batch,accum=EFFECTIVE//a.micro_batch,save_every=100,
        training_script_sha=sha_file(Path(__file__)),
        core_script_sha=sha_file(Path(core.__file__)),
        **{k:core.package_version(k) for k in ('torch','transformers','bitsandbytes','accelerate')})
    print('Pool 19200 groups/57600 docs; 3600 updates/epoch; schedule 7200; warmup 360; '
          'primary 3225; secondary 3600; no dev/OOF; '
          f'MB{a.micro_batch} x{cfg["accum"]}',flush=True)
    print('Primary planned coverage:',coverage(perm,PRIMARY,langs),flush=True)
    print('Full epoch coverage:',coverage(perm,SECONDARY,langs),flush=True)
    return SimpleNamespace(cfg=cfg,data=data,perm=perm,backbone=backbone,langs=langs)

def state_path(root,step):
    return root/f'fixed_step_{step:04d}.pt'

def saved_state(torch,root,cfg,step):
    p=state_path(root,step)
    r=torch.load(p,map_location='cpu',weights_only=True)
    check(r['config']==cfg and r['signature']==digest(cfg) and r['task']==TASK
          and r['step']==step and r['selection']=='fixed_step' and isinstance(r['state'],dict),
          'Fixed checkpoint mismatch')
    return r['state']

def export_fixed(torch,root,cfg,step,state):
    p=state_path(root,step)
    if p.is_file():
        old=saved_state(torch,root,cfg,step)
        check(set(old)==set(state) and all(torch.equal(old[k],state[k]) for k in old),
              'Existing fixed checkpoint differs; preserve it and investigate')
    else:
        core.torch_save(torch,p,dict(state=state,config=cfg,signature=digest(cfg),
                         task=TASK,step=step,selection='fixed_step'))
    print('Frozen export',step,p,flush=True)

def summary(root,s,step):
    d=dict(signature=digest(s.cfg),last_saved_step=step,scheduled_steps=SCHEDULE,
           primary_step=PRIMARY,secondary_step=SECONDARY,selection='fixed_step_no_validation',
           inner_dev_macro=None,outer_oof_macro=None,
           coverage=coverage(s.perm,step,s.langs),
           exports={str(k):sha_file(state_path(root,k)) for k in MILESTONES if state_path(root,k).is_file()})
    json_save(root/'training_summary.json',d)

def smoke_order(s,steps):
    # A conservative character-length screen, then actual token length verification.
    lens=np.asarray([len(x[k]) for x in s.data for k in FIELDS])
    worst=np.argsort(-lens,kind='stable')[:32]
    sample=np.random.default_rng(SEED+1).choice(np.setdiff1d(np.arange(N_DOCS),worst),
                                    (steps-2)*EFFECTIVE,replace=False)
    return np.concatenate([worst,sample])

def train(a,s):
    import torch
    from transformers import AutoTokenizer
    from lora_pilot import make_batch
    from v11a_qlora_resume import load_model
    cfg=s.cfg;root=a.output;progress=root/'task_full_refit.resume.pt'
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
    torch.set_float32_matmul_precision('high');torch.manual_seed(SEED)
    device=torch.device('cuda')
    free,totalmem=torch.cuda.mem_get_info()
    print(f'GPU {torch.cuda.get_device_name(0)} free={free/2**30:.2f}/{totalmem/2**30:.2f} GiB',flush=True)
    tok=AutoTokenizer.from_pretrained(str(s.backbone),local_files_only=True)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    check(pad is not None,'Missing pad/eos token')
    model,modules=load_model(torch,s.backbone,SimpleNamespace(rank=8,no_checkpoint=False))
    check(modules==108,'Expected V12C 108 QVO adapter modules')
    params=[p for p in model.parameters() if p.requires_grad]
    print('LoRA modules',modules,'trainable',sum(p.numel() for p in params),flush=True)
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_factor)
    completed=0; total=0.; nseen=0
    if not a.smoke and progress.is_file():
        r=core.load_resume(torch,progress,cfg,model,opt,sched,SCHEDULE,SPE,N_DOCS,EFFECTIVE)
        completed=int(r['step']);total=float(r['epoch_loss']);nseen=int(r['epoch_seen'])
        check(completed<=SECONDARY and r['best'] is None and r['history']==[],
              'Invalid refit resume state')
        # Recover milestone export if process exited AFTER saving the exact resume.
        if completed in MILESTONES: export_fixed(torch,root,cfg,completed,r['state'])
        for k in MILESTONES:
            if k<completed:check(state_path(root,k).is_file(),'Missing earlier frozen checkpoint '+str(k))
        del r
    target=a.smoke_steps if a.smoke else SECONDARY if a.finish_epoch else PRIMARY
    if completed>=target:
        summary(root,s,completed)
        print('Requested fixed training budget already complete.',flush=True);return
    if not a.smoke:
        check(not (root/'PAUSE').exists(),'PAUSE marker present. Remove only this marker before resuming.')
    perm=smoke_order(s,target) if a.smoke else s.perm
    torch.cuda.reset_peak_memory_stats()
    model.train()
    start=time.perf_counter(); durations=[]; losses=[]; F=torch.nn.functional
    cache={}; ln={}
    def commit(step):
        core.save_resume(torch,progress,cfg,model,opt,sched,step,total,nseen,
                         None,[],None,0,False)
        if step in MILESTONES:
            export_fixed(torch,root,cfg,step,core.state_cpu(model))
        summary(root,s,step)
    # Tokenize fixed contiguous blocks of the shuffled order (same head-tail,
    # less host memory than caching all 57,600 tokenized docs before model load).
    for step in range(completed+1,target+1):
        if (step==completed+1 or (step-1)%25==0):
            end=min(target,((step-1)//25+1)*25)
            cache,ln=core.tokenize(tok,s.data,perm[(step-1)*EFFECTIVE:end*EFFECTIVE])
            if a.smoke and step==1:
                check(max(map(len,cache.values()))==1024,'Smoke did not include 1024-token stress text')
        rr=perm[(step-1)*EFFECTIVE:step*EFFECTIVE]
        tick=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        bl=torch.zeros((),device=device)
        for j in range(0,EFFECTIVE,a.micro_batch):
            r=rr[j:j+a.micro_batch]
            x,m=make_batch(torch,cache,r,pad,device)
            y=torch.as_tensor(r%3,dtype=torch.long,device=device)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                z=model(x,m)
                loss=F.cross_entropy(z.float(),y,reduction='sum')
            (loss/EFFECTIVE).backward()
            bl+=loss.detach()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();sched.step()
        value=float(bl.item());check(math.isfinite(value),'Nonfinite train loss')
        total+=value;nseen+=EFFECTIVE;losses.append(value/EFFECTIVE);durations.append(time.perf_counter()-tick)
        if step==completed+1 or step%25==0 or step==target:
            free,_=torch.cuda.mem_get_info()
            print(f'step {step}/{target} schedule={SCHEDULE} epoch_loss={total/nseen:.5f} '
                  f'recent_loss={np.mean(losses[-25:]):.5f} lr={opt.param_groups[0]["lr"]:.8g} '
                  f'sec/update={(time.perf_counter()-start)/len(durations):.2f} '
                  f'peak_gpu={torch.cuda.max_memory_allocated()/2**30:.2f} GiB '
                  f'reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB free={free/2**30:.2f} GiB',flush=True)
        if not a.smoke:
            pause=(root/'PAUSE').exists()
            if step%100==0 or step in MILESTONES or step==target or pause:commit(step)
            if pause:
                print('PAUSE acknowledged after complete optimizer update',step,flush=True);return
    if a.smoke:
        # Evaluation is training-text forward smoke only, NOT held-out validation.
        model.eval()
        rr=perm[:min(16,len(perm))];cc,_=core.tokenize(tok,s.data,rr)
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            for i in range(0,len(rr),a.micro_batch):
                x,m=make_batch(torch,cc,rr[i:i+a.micro_batch],pad,device)
                check(bool(torch.isfinite(model(x,m)).all()),'Nonfinite smoke prediction')
        sec=float(np.mean(durations[2:])) if len(durations)>2 else float(np.mean(durations))
        print(f'Smoke passed; no checkpoint/logits written. Representative train-only '
              f'{sec:.2f}s/update; primary {PRIMARY*sec/3600:.2f}h; full epoch {SECONDARY*sec/3600:.2f}h. '
              'Excludes loading, tokenization and checkpoint I/O.',flush=True)
    else:
        print('Fixed export complete:',state_path(root,target),flush=True)
        print('Resume retained. No OOF/Inner metrics: all official groups eligible for training.',flush=True)

def status(a):
    import torch
    cfg=read(a.output/'manifest.json');cp=a.output/'task_full_refit.resume.pt'
    r=torch.load(cp,map_location='cpu',weights_only=True)
    check(cfg['experiment']=='V28A' and r['signature']==digest(cfg)
          and 0<r['step']<=SECONDARY and r['epoch_seen']==r['step']*EFFECTIVE,'Bad resume')
    print('Saved step',r['step'],'/',PRIMARY,'primary;',SECONDARY,'full epoch')
    print('LR schedule',cfg['scheduler_total_steps'],'scheduler step',r['scheduler']['last_epoch'])
    print('Exports:',[str(state_path(a.output,k)) for k in MILESTONES if state_path(a.output,k).is_file()])
    print('PAUSE marker:',(a.output/'PAUSE').exists())

def soup(a):
    import torch
    cfg=read(a.output/'manifest.json')
    check(cfg['experiment']=='V28A' and cfg['checkpoint_soup_steps']==list(SOUP_STEPS),'Wrong soup config')
    states=[saved_state(torch,a.output,cfg,k) for k in SOUP_STEPS]
    check(all(set(x)==set(states[0]) for x in states),'Different adapter keys')
    result={}
    for name,t in states[0].items():
        check(t.is_floating_point() and all(x[name].shape==t.shape and x[name].dtype==t.dtype for x in states),
              'Soup tensor mismatch')
        result[name]=(sum(x[name].float() for x in states)/len(states)).to(t.dtype)
        check(bool(torch.isfinite(result[name]).all()),'Nonfinite soup')
    out=a.output/'experimental_soup_3100_3200_3225.pt'
    check(not out.exists(),'Soup already exists; no overwrite')
    core.torch_save(torch,out,dict(state=result,config=cfg,signature=digest(cfg),task=TASK,
        selection='experimental_adapter_factor_average',steps=list(SOUP_STEPS),
        source_shas=[sha_file(state_path(a.output,k)) for k in SOUP_STEPS]))
    print('Experimental soup only (not selected as primary):',out,flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('train',type=Path)
    for flag,default in [('v9c','v9c_4b_full'),('pilot-dir','v8_lora_pilot'),('audit','audit.csv'),
                         ('style','style_oof.csv'),('v12c','v12c_8b_nf4_1024_full')]:
        p.add_argument('--'+flag,type=Path,default=Path(default))
    p.add_argument('--backbone',type=Path)
    p.add_argument('--output',type=Path,default=Path(DEFAULT))
    p.add_argument('--micro-batch',type=int,choices=(1,2,4,8),default=1)
    p.add_argument('--smoke-steps',type=int,default=25)
    p.add_argument('--finish-epoch',action='store_true',help='Continue through secondary step 3600; primary 3225 remains frozen.')
    g=p.add_mutually_exclusive_group()
    for k in ('check','smoke','status','soup'):g.add_argument('--'+k,action='store_true')
    a=p.parse_args(argv)
    check(3<=a.smoke_steps<=100,'Invalid smoke steps')
    if a.status:return status(a)
    if a.soup:return soup(a)
    s=setup(a)
    protected=[Path.cwd(),a.train,a.v9c,a.pilot_dir,a.audit,a.style,a.v12c,s.backbone]
    o=a.output.resolve()
    for p0 in protected:
        x=p0.resolve()
        check(o!=x and o not in x.parents and (x==Path.cwd().resolve() or x not in o.parents),'Separate output required')
    if a.check:
        if (a.output/'manifest.json').is_file():check(read(a.output/'manifest.json')==s.cfg,'Resume manifest mismatch')
        print('CPU check passed; no GPU or files written.',flush=True);return
    if a.smoke:return train(a,s)
    a.output.mkdir(parents=True,exist_ok=True)
    m=a.output/'manifest.json'
    if m.is_file():check(read(m)==s.cfg,'Resume manifest mismatch; keep identical MB, runtime and script')
    else:
        check(not any(a.output.iterdir()),'Nonempty output without manifest')
        json_save(m,s.cfg)
    check(not (a.output/'PAUSE').exists(),'Remove PAUSE marker before resuming')
    train(a,s)
if __name__=='__main__':main()
