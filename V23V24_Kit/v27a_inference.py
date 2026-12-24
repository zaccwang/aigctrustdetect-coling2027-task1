"""V27A inner-best Llama-3.1-8B inference. Arbitrary id/text phase JSON; no test fitting."""
import argparse, sys, time, zipfile
from pathlib import Path
from types import SimpleNamespace
sys.path.append(str(Path.cwd()))
import numpy as np
import shared as sh
from v12c_inference import read_test
from v27a_model import tokenize, load_model
from v27a_train import ARCH, QUANT, DEFAULT, split_and_refs, model_identity
from v13a_ngram_fusion import read, digest, check, FIELDS
from v13a_p1_word2 import sha_file, json_save, npz_save

TASK = 'oof_0'
BRANCH = 'V27A'
PRED = 'prediction_v27a_oof_0'
TOL = .15
VERSION = 1

def source_args(p):
    for name, default in [('v9c','v9c_4b_full'),('pilot-dir','v8_lora_pilot'),
                          ('audit','audit.csv'),('style','style_oof.csv'),
                          ('v12a','v12a_4b_1024_pilot'),('v12b','v12b_4b_1024_full'),
                          ('v12c','v12c_8b_nf4_1024_full')]:
        p.add_argument('--'+name,type=Path,default=Path(default))

def verify_train(a,root):
    cfg=read(root/'manifest.json'); summary=read(root/'training_summary.json')
    data,ctx,tr,dev,outer,source,refs,refids=split_and_refs(a)
    expected=dict(version=1,experiment=BRANCH,task=TASK,architecture=ARCH,
        model_type='LLAMA8B_NF4',size=8,max_len=1024,rank=8,alpha=16,lr=1e-4,
        epochs=1,optimizer='adamw',weight_decay=.01,early_stop=False,
        primary_metric='inner_macro_f1',minimum_epochs=1,patience=3,min_delta=.002,
        eval_every=250,eval_steps=sh.core.evaluation_steps(2843,1,250),
        training_groups=list(range(19200)),seed=sh.seed(TASK),quantization=QUANT,
        token_policy='no_special_tokens_head_tail',attention='sdpa',**source,**refids,
        ref_v9c_sha=digest(ctx[0]),engine_sha=sha_file(Path(__file__).with_name('v27a_engine.py')),
        model_script_sha=sha_file(Path(__file__).with_name('v27a_model.py')))
    check(all(cfg.get(k)==v for k,v in expected.items()),'Expected completed V27A recipe')
    check(cfg['micro_batch'] in (1,2,4,8) and cfg['micro_batch']*cfg['accum']==16,'Bad effective batch')
    check(summary['signature']==digest(cfg) and summary['planned_steps']==2843
          and summary['best_step'] in cfg['eval_steps'] and summary['last_step']==2843
          and 0<summary['best_step']<=summary['last_step'],'Incomplete one-epoch training')
    for key,val in [('actual_train_groups',tr),('inner_dev_groups',dev),('outer_groups',outer)]:
        check(cfg[key]==val.tolist(),'V27A split mismatch: '+key)
    rows=sh.core.rows_for(outer);ref=sh.core.load_logits(root,cfg,rows,TASK)
    with np.load(root/'task_oof_0.npz',allow_pickle=False) as x:lengths=x['lengths']
    check(lengths.shape==rows.shape and np.issubdtype(lengths.dtype,np.integer) and (lengths>=0).all(),'Bad OOF lengths')
    return cfg,summary,data,rows,ref,lengths

def verify_backbone(cfg,path):
    check(path.is_dir(),'Missing pinned Llama')
    check(all(cfg.get(k)==v for k,v in model_identity(path).items()),'Llama identity mismatch')

def identity(a,root,cfg,summary,ids):
    return dict(version=VERSION,branch=BRANCH,task=TASK,phase=a.phase,selection='best',
        best_step=summary['best_step'],train_sha=sha_file(a.train),test_sha=sha_file(a.test),
        manifest_sha=digest(cfg),summary_sha=sha_file(root/'training_summary.json'),
        checkpoint_sha=sha_file(root/'task_oof_0.pt'),oof_sha=sha_file(root/'task_oof_0.npz'),
        model_config_sha=cfg['model_config_sha'],n=len(ids))

def labels(ids,z):
    return [dict(id=i,label=int(y)) for i,y in zip(ids,z.argmax(1))]

def verified(a,root,cache,ids,training=None):
    cfg,summary,*_=training if training is not None else verify_train(a,root)
    ident=identity(a,root,cfg,summary,ids)
    m=read(cache/'manifest.json')
    check(all(m.get(k)==v for k,v in ident.items()),'V27A phase/train/checkpoint cache mismatch')
    check(type(m.get('batch')) is int and 1<=m['batch']<=32,'Bad cache batch')
    path=cache/'logits.npz'; pred=cache/(PRED+'.json'); zp=cache/(PRED+'.zip')
    check(sha_file(path)==m['logits_sha'] and sha_file(pred)==m['prediction_sha']
          and sha_file(zp)==m['zip_sha'],'V27A cache damaged')
    sig=digest({k:v for k,v in m.items() if k not in ('logits_sha','prediction_sha','zip_sha')})
    with np.load(path,allow_pickle=False) as x:
        check(str(x['signature'])==sig and np.array_equal(x['rows'],np.arange(len(ids)))
              and 0<=float(x['replay_error'])<=TOL and 0<=float(x['batch_error'])<=TOL,'V27A replay/cache signature invalid')
        z=x['logits']
    check(z.shape==(len(ids),3) and z.dtype==np.float32 and np.isfinite(z).all(),'Invalid V27A logits')
    check(read(pred)==labels(ids,z),'V27A ID/label replay failed')
    with zipfile.ZipFile(zp) as f:
        check(f.namelist()==['prediction.json'] and f.read('prediction.json')==pred.read_bytes(),'V27A ZIP mismatch')
    return z,dict(manifest_sha=digest(cfg),checkpoint_sha=m['checkpoint_sha'],
                  oof_sha=m['oof_sha'],cache_sha=sha_file(path),test_manifest_sha=digest(m))

def write_result(out,meta,ids,z,err,batcherr):
    check(z.shape==(len(ids),3) and z.dtype==np.float32 and np.isfinite(z).all()
          and 0<=err<=TOL and 0<=batcherr<=TOL,'Invalid prediction/replay')
    check(not out.exists() or not any(out.iterdir()),'Choose fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    path=out/'logits.npz'; pred=out/(PRED+'.json'); zp=out/(PRED+'.zip')
    npz_save(path,logits=z,rows=np.arange(len(ids)),signature=digest(meta),
             replay_error=err,batch_error=batcherr)
    json_save(pred,labels(ids,z))
    tmp=zp.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as f:f.write(pred,'prediction.json')
    with zipfile.ZipFile(tmp) as f:
        check(f.namelist()==['prediction.json'] and f.read('prediction.json')==pred.read_bytes(),'ZIP write failed')
    tmp.replace(zp)
    # Manifest is the completion marker. Partial writes require a new output dir.
    json_save(out/'manifest.json',dict(meta,logits_sha=sha_file(path),prediction_sha=sha_file(pred),zip_sha=sha_file(zp)))
    print('Submission ZIP:',zp,flush=True)

def token_texts(tok,texts):
    # Call the actual training tokenizer, including no special tokens and identical head/tail trim.
    data=[{FIELDS[0]:t} for t in texts]
    cache,_=tokenize(tok,data,np.arange(len(texts),dtype=np.int64)*3)
    return {i:cache[3*i] for i in range(len(texts))}

def predict(torch,model,cache,pad,ix,batch,progress=False):
    from lora_pilot import make_batch
    out=[]; model.eval(); tick=time.perf_counter()
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        for start in range(0,len(ix),batch):
            rr=ix[start:start+batch]
            ids,mask=make_batch(torch,cache,rr,pad,torch.device('cuda'))
            out.append(model(ids,mask).float().cpu().numpy())
            done=start+len(rr)
            if progress and (done==len(ix) or done//256!=start//256):
                print(f'V27A prediction {done}/{len(ix)} elapsed={time.perf_counter()-tick:.1f}s',flush=True)
    z=np.concatenate(out)
    check(z.shape==(len(ix),3) and np.isfinite(z).all(),'Nonfinite inference')
    return z

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('test',type=Path)
    p.add_argument('--train',type=Path,default=Path('train.json'));source_args(p)
    p.add_argument('--phase',choices=('p1','p2'),default='p1')
    p.add_argument('--checkpoints',type=Path,default=Path(DEFAULT))
    p.add_argument('--backbone',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--batch',type=int,default=1)
    g=p.add_mutually_exclusive_group();g.add_argument('--check',action='store_true');g.add_argument('--smoke',action='store_true')
    a=p.parse_args();a.output=a.output or Path(('test' if a.phase=='p1' else 'p2')+'_v27a_oof0')
    check(1<=a.batch<=32,'Invalid inference batch')
    check(a.train.resolve()!=a.test.resolve() and sha_file(a.train)!=sha_file(a.test),'Train/test must differ')
    cfg,summary,data,rows,ref,lengths=training=verify_train(a,a.checkpoints)
    backbone=a.backbone or Path(cfg['model']);verify_backbone(cfg,backbone)
    check(a.output.resolve() not in {x.resolve() for x in (a.checkpoints,backbone,a.v9c,a.pilot_dir,a.v12a,a.v12b,a.v12c,Path.cwd())},'Separate output')
    records,ids=read_test(a.test)
    meta=identity(a,a.checkpoints,cfg,summary,ids)
    import torch
    ck=a.checkpoints/'task_oof_0.pt'
    saved=torch.load(ck,map_location='cpu',weights_only=True)
    check(saved['config']==cfg and saved['task']==TASK and saved['selection']=='best'
          and saved['step']==summary['best_step'] and isinstance(saved['state'],dict),'Wrong inner-best checkpoint')
    meta.update(batch=a.batch,runtime={k:sh.core.package_version(k) for k in ('torch','transformers','bitsandbytes','accelerate')})
    if (a.output/'manifest.json').is_file():
        verified(a,a.checkpoints,a.output,ids,training)
        check(all(read(a.output/'manifest.json').get(k)==v for k,v in meta.items()),'Existing cache configuration differs')
        if not a.smoke:print('Verified existing inference:',a.output);return
    check(a.smoke or not a.output.exists() or not any(a.output.iterdir()),'Partial output; use fresh --output')
    if a.check:print('V27A manifest, split, backbone and inner-best checkpoint verified. No GPU, no output.');return
    from transformers import AutoTokenizer
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
    torch.set_float32_matmul_precision('high')
    tok=AutoTokenizer.from_pretrained(str(backbone),local_files_only=True)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    check(pad is not None,'No pad token')
    model,count=load_model(torch,backbone,SimpleNamespace(no_checkpoint=True,rank=8))
    check(count==96,'Expected Llama QVO adapters')
    sh.core.apply_state(model,saved['state']);del saved
    # Match training evaluation batches on the first 16+ records and longest complete
    # OOF batches. This catches accidental tokenizer/model/precision mismatches.
    mb=cfg['micro_batch']; chunks=set(range(min((len(rows)+mb-1)//mb, max(1,16//mb))))
    for j in np.argsort(-lengths,kind='stable')[:4]:chunks.add(int(j)//mb)
    inds=np.concatenate([np.arange(k*mb,min((k+1)*mb,len(rows))) for k in sorted(chunks)])
    held=rows[inds];cache,ln=tokenize(tok,data,held)
    check(np.array_equal(np.asarray([ln[int(r)] for r in held]),lengths[inds]),'OOF token length replay failed')
    zr=predict(torch,model,cache,pad,held,mb)
    zb=predict(torch,model,cache,pad,held,a.batch)
    err=float(np.max(np.abs(zr-ref[inds])));berr=float(np.max(np.abs(zr-zb)))
    print(f'OOF replay n={len(held)}, max abs={err:.6f}, batch difference={berr:.6f}',flush=True)
    check(err<=TOL and berr<=TOL,'Replay failed; verify same training environment, try original MB, do not bypass')
    del data,training,cache
    # No selection from test-set aggregate statistics; smoke uses fixed first records.
    text=[r['text'] for r in (records[:16] if a.smoke else records)]
    seq=token_texts(tok,text)
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter();z=predict(torch,model,seq,pad,np.arange(len(text)),a.batch,True)
    print(f'Peak GPU GiB={torch.cuda.max_memory_allocated()/2**30:.2f}; sec/doc={(time.perf_counter()-t)/len(text):.4f}',flush=True)
    if a.smoke:print('Smoke passed; no prediction written.');return
    write_result(a.output,meta,ids,z,err,berr)

if __name__=='__main__':main()
