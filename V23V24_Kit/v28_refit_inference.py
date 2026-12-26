"""Fixed-step V28A/V28B inference, no test adaptation or checkpoint selection.
Run from existing project root; full-refit has NO OOF, so integrity checks
and repeat-forward consistency are not validation performance.
"""
import argparse, hashlib, sys, time, tempfile, zipfile
from pathlib import Path
from types import SimpleNamespace
sys.path.append(str(Path.cwd()))
import numpy as np
import shared as sh
import v27a_inference as llama
from v13a_ngram_fusion import read, digest, check
from v13a_p1_word2 import sha_file, json_save, npz_save

SPE=3600
N=19200
BRANCHES={
    'a':dict(experiment='V28A',root='v28a_8b_nf4_full_refit',primary=3225,
             schedule=7200,warmup=360,architecture=sh.core.ARCH,model_type='8B_NF4',epochs=2,
             script='v28a_train.py',modules=108),
    'b':dict(experiment='V28B',root='v28b_llama8b_nf4_full_refit',primary=1900,
             schedule=3600,warmup=180,architecture='llama_qvo_lora_mean8_16_last',model_type='LLAMA8B_NF4',epochs=1,
             script='v28b_train.py',modules=96),
}
TOL=.15
HERE=Path(__file__).resolve().parent

def disjoint(out,inputs):
    out=out.resolve()
    check(out!=Path.cwd().resolve(),'Use separate output directory')
    for x in inputs:
        if x is None:continue
        x=Path(x).resolve()
        check(x!=out and out not in x.parents and x not in out.parents,
              'Output overlaps input: '+str(x))

def records_test(train,test,phase):
    check(train.resolve()!=test.resolve() and sha_file(train)!=sha_file(test),'Train/test must differ')
    records,ids=llama.read_test(test)
    if phase=='p2':
        check(len(ids)==1000,'Official P2 must contain 1000 records')
        p1=Path('testp1.json')
        if p1.is_file():check(sha_file(test)!=sha_file(p1),'P1 data in P2 mode')
    return records,ids

def cfg_check(cfg,arm,train_sha):
    b=BRANCHES[arm]
    expected=dict(version=1,experiment=b['experiment'],task='full_refit',
        architecture=b['architecture'],size=8,model_type=b['model_type'],
        quantization='nf4_double_quant_bfloat16',rank=8,lr=.0001,epochs=b['epochs'],
        max_len=1024,optimizer='adamw',weight_decay=.01,checkpoint=True,
        seed=sh.seed('oof_0'),steps_per_epoch=SPE,scheduler_total_steps=b['schedule'],
        scheduler_warmup_steps=b['warmup'],primary_step=b['primary'],secondary_step=SPE,
        selection='fixed_step_no_validation',token_policy='no_special_tokens_head_tail',
        train_sha=train_sha,inner_dev_groups=[],outer_groups=[],save_every=100)
    check(all(cfg.get(k)==v for k,v in expected.items()),'Unexpected refit recipe')
    check(cfg['training_groups']==list(range(N)) and cfg['actual_train_groups']==list(range(N))
          and cfg['micro_batch'] in (1,2,4,8) and cfg['micro_batch']*cfg['accum']==16,
          'Wrong effective batch or full data pool')
    if arm=='b':check(cfg['alpha']==16 and cfg['attention']=='sdpa','Wrong Llama recipe')
    perm=np.random.default_rng(cfg['seed']).permutation(sh.core.rows_for(np.arange(N)))
    check(hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest()==cfg['permutation_sha'],
          'Training order mismatch')
    check(cfg['training_script_sha']==sha_file(HERE/b['script'])
          and cfg['core_script_sha']==sha_file(Path(sh.core.__file__)),
          'Training sources changed; restore original scripts')
    if arm=='b':
        check(cfg['model_script_sha']==sha_file(HERE/'v27a_model.py'),'Llama source changed')
    return perm

def source_check(a,cfg,arm,train_sha):
    pilot=read(a.pilot_dir/'manifest.json')
    check(pilot['patch_manifest']['train_sha256']==train_sha
          and cfg['source_manifest_sha']==digest(pilot)
          and cfg['audit_sha']==sha_file(a.audit) and cfg['style_sha']==sha_file(a.style)
          and cfg['ref_v9c_sha']==digest(read(a.v9c/'manifest.json')),'Official source mismatch')
    reference=a.v12c if arm=='a' else a.v27a
    old=read(reference/'manifest.json'); ss=read(reference/'training_summary.json')
    key='v12c' if arm=='a' else 'v27a'
    check(cfg['ref_'+key+'_sha']==digest(old)
          and cfg['ref_'+key+'_summary_sha']==sha_file(reference/'training_summary.json')
          and ss['signature']==digest(old)
          and ss['best_step']==(2250 if arm=='a' else 1500),'Historical reference mismatch')
    check(old['train_sha']==train_sha and cfg['model_config_sha']==old['model_config_sha']
          and cfg['weight_files']==old['weight_files'],'Refit reference backbone changed')
    if arm=='b':
        check(all(cfg[k]==old[k] for k in ('repo','revision','weight_index_sha','tokenizer_files')),
              'Llama reference identity mismatch')

def export_meta(a,arm,root,step,train_sha):
    cfg=read(root/'manifest.json'); perm=cfg_check(cfg,arm,train_sha)
    source_check(a,cfg,arm,train_sha)
    check(step in (BRANCHES[arm]['primary'],SPE),'Only predetermined exports allowed')
    sm=read(root/'training_summary.json')
    check(sm['signature']==digest(cfg) and sm['selection']=='fixed_step_no_validation'
          and sm['inner_dev_macro'] is None and sm['outer_oof_macro'] is None
          and sm['primary_step']==BRANCHES[arm]['primary'] and sm['secondary_step']==SPE
          and sm['scheduled_steps']==BRANCHES[arm]['schedule']
          and step<=sm['last_saved_step']<=SPE,'Missing/invalid committed training summary')
    c=sm['coverage']; seen=perm[:sm['last_saved_step']*16]
    counts=np.bincount(seen//3,minlength=N)
    check(c['step']==sm['last_saved_step'] and c['docs_seen']==len(seen)
          and c['docs_total']==N*3 and c['groups_any']==int((counts>0).sum())
          and c['groups_all3']==int((counts==3).sum())
          and c['class_seen']==np.bincount(seen%3,minlength=3).tolist(),'Coverage mismatch')
    path=root/f'fixed_step_{step:04d}.pt'
    h=sha_file(path)
    check(sm['exports'].get(str(step))==h,'Export SHA differs from committed training summary')
    return cfg,path,dict(experiment=BRANCHES[arm]['experiment'],step=step,
        selection='fixed_step',manifest_sha=digest(cfg),checkpoint_sha=h,
        train_sha=train_sha,full_training_pool=True,independent_oof=False)

def verify_backbone(cfg,arm,backbone):
    check(backbone.is_dir(),'Missing backbone')
    if arm=='b':
        from v27a_train import model_identity
        check(all(cfg.get(k)==v for k,v in model_identity(backbone).items()),'Llama identity mismatch')
    else:
        check(sha_file(backbone/'config.json')==cfg['model_config_sha'],'Qwen config mismatch')
        weights=sorted(backbone.glob('*.safetensors'))
        check([[p.name,p.stat().st_size] for p in weights]==cfg['weight_files']
              and [[p.name,p.stat().st_size,sha_file(p)] for p in weights]==cfg['weight_hashes'],
              'Qwen weight bytes mismatch')
        files=('tokenizer.json','tokenizer_config.json','special_tokens_map.json',
               'added_tokens.json','vocab.json','merges.txt','tokenizer.model')
        check({n:sha_file(backbone/n) for n in files if (backbone/n).is_file()}==cfg['tokenizer_hashes'],
              'Qwen tokenizer mismatch')

def read_state(cfg,path,ident):
    import torch
    r=torch.load(path,map_location='cpu',weights_only=True)
    check(r['config']==cfg and r['signature']==digest(cfg)
          and r['task']=='full_refit' and r['step']==ident['step']
          and r['selection']=='fixed_step' and isinstance(r['state'],dict) and bool(r['state']),
          'Wrong fixed checkpoint payload')
    check(all(isinstance(t,torch.Tensor) and t.is_floating_point() and bool(torch.isfinite(t).all())
              for t in r['state'].values()),'Invalid adapter tensors')
    expected=6254595 if ident['experiment']=='V28A' else 5566467
    check(sum(t.numel() for t in r['state'].values())==expected,'Wrong trainable tensor count')
    return r['state']

def pred_labels(ids,z):
    return [dict(id=i,label=int(y)) for i,y in zip(ids,z.argmax(1))]

def verified_cache(a,arm,root,step,cache,ids,train_sha,test_sha,phase):
    cfg,path,ident=export_meta(a,arm,root,step,train_sha)
    m=read(cache/'manifest.json')
    expected=dict(version=1,**ident,test_sha=test_sha,phase=phase,n=len(ids),
                  inference_script_sha=sha_file(Path(__file__)))
    check(all(m.get(k)==v for k,v in expected.items()),'Wrong refit inference provenance')
    log=cache/'logits.npz'; pred=cache/'prediction.json'
    check(sha_file(log)==m['logits_sha'] and sha_file(pred)==m['prediction_sha'],
          'Refit cache damaged')
    with np.load(log,allow_pickle=False) as f:
        meta={k:v for k,v in m.items() if k not in ('logits_sha','prediction_sha')}
        check(str(f['signature'])==digest(meta) and np.array_equal(f['rows'],np.arange(len(ids)))
              and 0<=float(f['repeat_error'])<=TOL and 0<=float(f['batch_error'])<=TOL,
              'Wrong refit logit signature')
        z=f['logits']
    check(z.shape==(len(ids),3) and z.dtype==np.float32 and np.isfinite(z).all(),'Wrong refit logits')
    check(read(pred)==pred_labels(ids,z),'Refit prediction/ID replay failed')
    return z,dict(**ident,cache_manifest_sha=sha_file(cache/'manifest.json'),logits_sha=sha_file(log))

def write_result(out,meta,ids,z,err,berr):
    check(not out.exists() or not any(out.iterdir()),'Choose a fresh output; no overwrite')
    check(z.shape==(len(ids),3) and z.dtype==np.float32 and np.isfinite(z).all(),'Invalid result')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.refit_',dir=out.parent) as tmp:
        stage=Path(tmp)/'complete'; stage.mkdir()
        npz_save(stage/'logits.npz',logits=z,rows=np.arange(len(ids)),signature=digest(meta),
                 repeat_error=err,batch_error=berr)
        json_save(stage/'prediction.json',pred_labels(ids,z))
        json_save(stage/'manifest.json',dict(meta,logits_sha=sha_file(stage/'logits.npz'),
                  prediction_sha=sha_file(stage/'prediction.json')))
        if out.exists():out.rmdir()
        stage.rename(out)

def source_args(p):
    for k,v in [('pilot-dir','v8_lora_pilot'),('audit','audit.csv'),('style','style_oof.csv'),
                ('v9c','v9c_4b_full'),('v12c','v12c_8b_nf4_1024_full'),
                ('v27a','v27a_llama8b_nf4_full_oof0')]:
        p.add_argument('--'+k,type=Path,default=Path(v))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('test',type=Path);p.add_argument('--train',type=Path,default=Path('train.json'))
    p.add_argument('--arm',choices=('a','b'),required=True);p.add_argument('--step',type=int)
    p.add_argument('--phase',choices=('p1','p2'),default='p2')
    p.add_argument('--checkpoints',type=Path);p.add_argument('--backbone',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--batch',type=int,choices=(1,2,4),default=1)
    source_args(p)
    g=p.add_mutually_exclusive_group();g.add_argument('--check',action='store_true');g.add_argument('--smoke',action='store_true')
    a=p.parse_args(argv); b=BRANCHES[a.arm]
    step=a.step or b['primary'];root=a.checkpoints or Path(b['root'])
    out=a.output or Path(f'{a.phase}_v28{a.arm}_step{step:04d}')
    records,ids=records_test(a.train,a.test,a.phase)
    ts,ss=sha_file(a.train),sha_file(a.test)
    cfg,path,ident=export_meta(a,a.arm,root,step,ts)
    backbone=a.backbone or Path(cfg['model'])
    disjoint(out,[a.train,a.test,root,backbone,a.pilot_dir,a.audit,a.style,a.v9c,a.v12c,a.v27a,
                  Path(BRANCHES['a']['root']),Path(BRANCHES['b']['root'])])
    print('Checking full backbone identity; HDD may take a few minutes.',flush=True)
    verify_backbone(cfg,a.arm,backbone)
    saved=read_state(cfg,path,ident)
    import torch
    runtime={k:sh.core.package_version(k) for k in ('torch','transformers','bitsandbytes','accelerate')}
    check(all(cfg.get(k)==v for k,v in runtime.items()),'Runtime differs from training; restore same environment')
    meta=dict(version=1,**ident,test_sha=ss,phase=a.phase,n=len(ids),
              inference_script_sha=sha_file(Path(__file__)),batch=a.batch,runtime=runtime)
    if (out/'manifest.json').is_file():
        verified_cache(a,a.arm,root,step,out,ids,ts,ss,a.phase)
        check(all(read(out/'manifest.json').get(k)==v for k,v in meta.items()),'Cache config mismatch')
        if not a.smoke:print('Existing fixed-refit cache verified:',out);return
    if a.check:print('CPU checkpoint/source/backbone check passed; no GPU or output.');return
    check(a.smoke or not out.exists() or not any(out.iterdir()),'Partial cache; choose another output')
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
    from transformers import AutoTokenizer
    torch.set_float32_matmul_precision('high')
    tok=AutoTokenizer.from_pretrained(str(backbone),local_files_only=True)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    check(pad is not None,'Missing pad/eos')
    if a.arm=='a':
        from v11a_qlora_resume import load_model
    else:
        from v27a_model import load_model
    model,count=load_model(torch,backbone,SimpleNamespace(rank=8,no_checkpoint=True))
    check(count==b['modules'],'Wrong adapter count')
    sh.core.apply_state(model,saved);del saved
    # No OOF exists; deterministic repeat forward only, not performance evidence.
    tx=[r['text'] for r in records[:16]]
    cache=llama.token_texts(tok,tx); ix=np.arange(len(tx))
    x=llama.predict(torch,model,cache,pad,ix,1)
    y=llama.predict(torch,model,cache,pad,ix,1)
    z=llama.predict(torch,model,cache,pad,ix,a.batch)
    err=float(np.max(np.abs(x-y)));berr=float(np.max(np.abs(x-z)))
    check(err<=TOL and berr<=TOL,'Repeat-forward/batch check failed; revert batch=1')
    if a.smoke:print('GPU smoke passed (no OOF, no output).');return
    cache=llama.token_texts(tok,[r['text'] for r in records])
    torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
    result=llama.predict(torch,model,cache,pad,np.arange(len(ids)),a.batch,True)
    check(float(np.max(np.abs(result[:len(ix)]-z)))<=TOL,'Final prediction replay mismatch')
    print(f'{b["experiment"]}: {len(ids)} records, {time.perf_counter()-tick:.1f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB',flush=True)
    write_result(out,meta,ids,result,err,berr)
    verified_cache(a,a.arm,root,step,out,ids,ts,ss,a.phase)
    print('Validated raw fixed-refit prediction:',out/'prediction.json')

if __name__=='__main__':main()
