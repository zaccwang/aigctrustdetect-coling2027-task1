"""V27A step-2500 emergency export; never edits original run or claims full epoch.
Place in V23V24_Kit, run from project root. Only official train inner-dev selects weight.
"""
from v27a_inference import *
import v27a_inference as llama
import argparse, time
from types import SimpleNamespace

def verify_snapshot(a,root):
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
          and summary['best_step'] in cfg['eval_steps'] and summary['last_step']==2500 and summary.get('snapshot_export') is True
          and 0<summary['best_step']<=summary['last_step'],'Expected explicitly exported step-2500 snapshot')
    for key,val in [('actual_train_groups',tr),('inner_dev_groups',dev),('outer_groups',outer)]:
        check(cfg[key]==val.tolist(),'V27A split mismatch: '+key)
    rows=sh.core.rows_for(outer);ref=sh.core.load_logits(root,cfg,rows,TASK)
    with np.load(root/'task_oof_0.npz',allow_pickle=False) as x:lengths=x['lengths']
    check(lengths.shape==rows.shape and np.issubdtype(lengths.dtype,np.integer) and (lengths>=0).all(),'Bad OOF lengths')
    return cfg,summary,data,rows,ref,lengths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('train',type=Path)
    p.add_argument('test',type=Path)
    source_args(p)
    p.add_argument('--check',action='store_true')
    p.add_argument('--fusion-only',action='store_true')
    a=p.parse_args()
    a.phase='p1'; a.batch=1
    root=Path(DEFAULT)
    snap=Path('v27a_llama8b_snapshot2500')
    pred=Path('test_v27a_snapshot2500')
    a.checkpoints=snap; a.output=pred
    if a.fusion_only:
        llama.verify_train=verify_snapshot
        import v26_v27_fusion
        sys.argv=[sys.argv[0],str(a.train),'--candidate','v27a','--test',str(a.test),
                  '--v27a',str(snap),'--v27a-pred',str(pred),'--out','test_v27a_snapshot2500_fiveway']
        v26_v27_fusion.main()
        return
    import torch
    cfg=read(root/'manifest.json')
    cp=root/'task_oof_0.resume.pt'
    check(cp.is_file(),'Original resume not found')
    r=torch.load(cp,map_location='cpu',weights_only=True)
    check(r['signature']==digest(cfg) and cfg['experiment']=='V27A' and cfg['micro_batch']==1
          and cfg['epochs']==1 and cfg['eval_every']==250 and cfg['early_stop'] is False
          and cfg['engine_sha']==sha_file(Path(__file__).with_name('v27a_engine.py'))
          and cfg['model_script_sha']==sha_file(Path(__file__).with_name('v27a_model.py')),'Original run mismatch')
    step=int(r['step']); best=r['best']
    check(best is not None and 0<best['step']<=step and best['step'] in cfg['eval_steps'],'Missing inner best')
    print('Saved step',step,'inner best',best['step'],best['macro'],flush=True)
    if a.check:
        print('Resume readable; no GPU or writes. Wait for exact step 2500 save.',flush=True);return
    check(step==2500 and r['history'][-1]['step']==2500 and r['epoch_seen']==40000,
          'Stop only after the step 2500 evaluation and save; refusing another checkpoint')
    check(not snap.exists() and not pred.exists(),'Use fresh snapshot directories')
    data,ctx,tr,dev,outer,source,refs,refids=split_and_refs(a)
    check(all(cfg[k]==v.tolist() for k,v in [('actual_train_groups',tr),('inner_dev_groups',dev),('outer_groups',outer)])
          and all(cfg.get(k)==v for k,v in {**source,**refids}.items()),'Split/source mismatch')
    backbone=Path(cfg['model']);verify_backbone(cfg,backbone)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA required')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(backbone),local_files_only=True)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    torch.set_float32_matmul_precision('high')
    model,count=load_model(torch,backbone,SimpleNamespace(no_checkpoint=True,rank=8))
    check(count==96,'Wrong model')
    sh.core.apply_state(model,best['state'])
    rows=sh.core.rows_for(outer)
    cache,ln=tokenize(tok,data,rows)
    print('Exporting inner-best OOF',flush=True)
    z=predict(torch,model,cache,pad,rows,1,True)
    lengths=np.asarray([ln[int(i)] for i in rows])
    inds=np.unique(np.r_[np.arange(min(len(rows),16)),np.argsort(-lengths,kind='stable')[:4]])
    replay=predict(torch,model,cache,pad,rows[inds],1)
    err=float(np.max(np.abs(replay-z[inds])))
    check(err<=TOL,'Snapshot replay failed')
    snap.mkdir()
    json_save(snap/'manifest.json',cfg)
    sh.core.torch_save(torch,snap/'task_oof_0.pt',dict(state=best['state'],config=cfg,task=TASK,step=best['step'],selection='best'))
    npz_save(snap/'task_oof_0.npz',rows=rows,logits=z,signature=digest(cfg),lengths=lengths)
    sh.core.save_csv(snap/'validation_curve.csv',r['history'])
    summary=dict(signature=digest(cfg),best_step=best['step'],best_inner_macro=best['macro'],
                 best_inner_loss=best['loss'],last_step=step,planned_steps=2843,
                 early_stopped=False,snapshot_export=True,source_resume_sha=sha_file(cp))
    json_save(snap/'training_summary.json',summary)
    records,ids=read_test(a.test)
    check(sha_file(a.train)!=sha_file(a.test),'Train/test must differ')
    meta=identity(a,snap,cfg,summary,ids)
    meta.update(batch=1,runtime={k:sh.core.package_version(k) for k in ('torch','transformers','bitsandbytes','accelerate')})
    del cache,data,r
    seq=token_texts(tok,[x['text'] for x in records])
    zz=predict(torch,model,seq,pad,np.arange(len(ids)),1,True)
    write_result(pred,meta,ids,zz,err,0.0)
    print('Snapshot export complete; original resume unchanged. Run --fusion-only for fixed five-way.',flush=True)

if __name__=='__main__':main()
