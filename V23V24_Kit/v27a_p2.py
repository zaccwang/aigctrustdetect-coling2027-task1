"""V27A P2: frozen P1 snapshot or normally finalized full run.
Install beside v27a_inference.py. Run from the existing project root.
No automatic training, test fitting, or submission.
"""
import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import v27a_inference as llama
from v27a_inference import (ARCH, QUANT, TASK, BRANCH, DEFAULT, TOL, sh,
                           read, digest, check, sha_file, json_save, npz_save)

SNAPSHOT = 'v27a_llama8b_snapshot2500'
SNAP_SIGNATURE = '5ae471f88583c873def41b6742a96081bc0b60fb13802b666ae7a4f1f37e6660'
SNAP_RESUME_SHA = 'ccf661b366534c5262ed15709ea43bb4e716ce869b59bff27fb6ca2a7f2b2054'
SNAP_BEST = 1500
SNAP_MACRO = 0.9883326770464173
SNAP_LOSS = 0.034731404131989004
FULL_VERIFY = llama.verify_train
SOURCE_FLAGS = ('v9c','pilot_dir','audit','style','v12a','v12b','v12c')
FUSION_FLAGS = ('base_pred','test_v15a','ngram_cache','v11c_pred','v12b_pred','v12c_pred','baseline_fourway','v11c')
FUSION_DEFAULTS = dict(base_pred='test_v15d_p2_audited',
    test_v15a='test_v15a_p2_audited',ngram_cache='v15d_p2_audited_ngram',
    v11c_pred='p2_v11c_oof0',v12b_pred='p2_v12b_oof0',v12c_pred='p2_v12c_oof0',
    baseline_fourway='p2_v16_fourway',v11c='v11c_8b_nf4_full_mb1')

def close(x,y):
    return math.isfinite(float(x)) and abs(float(x)-float(y)) <= 1e-10

def snapshot_config(a,cfg):
    data,ctx,tr,dev,outer,source,refs,refids=llama.split_and_refs(a)
    expected=dict(version=1,experiment=BRANCH,task=TASK,architecture=ARCH,
        model_type='LLAMA8B_NF4',size=8,max_len=1024,rank=8,alpha=16,lr=1e-4,
        epochs=1,optimizer='adamw',weight_decay=.01,early_stop=False,
        primary_metric='inner_macro_f1',minimum_epochs=1,patience=3,min_delta=.002,
        eval_every=250,eval_steps=sh.core.evaluation_steps(2843,1,250),
        training_groups=list(range(19200)),seed=sh.seed(TASK),quantization=QUANT,
        token_policy='no_special_tokens_head_tail',attention='sdpa',**source,**refids,
        ref_v9c_sha=digest(ctx[0]),engine_sha=sha_file(Path(llama.__file__).with_name('v27a_engine.py')),
        model_script_sha=sha_file(Path(llama.__file__).with_name('v27a_model.py')))
    check(all(cfg.get(k)==v for k,v in expected.items()),'Unexpected V27A snapshot recipe')
    check(digest(cfg)==SNAP_SIGNATURE and cfg['micro_batch']==1 and cfg['accum']==16
          and cfg['checkpoint'] is True,'Not the frozen P1 snapshot configuration')
    for key,val in [('actual_train_groups',tr),('inner_dev_groups',dev),('outer_groups',outer)]:
        check(cfg[key]==val.tolist(),'V27A split mismatch: '+key)
    return data,sh.core.rows_for(outer)

def snapshot_history(history,cfg):
    expected_steps=[x for x in cfg['eval_steps'] if x<=2500]
    check([int(x['step']) for x in history]==expected_steps,'Wrong snapshot evaluation history')
    best=None
    for x in history:
        step=int(x['step']); macro=float(x['macro']); loss=float(x['val_loss'])
        check(math.isfinite(macro) and 0<=macro<=1 and math.isfinite(loss) and loss>=0,'Bad inner metric')
        if best is None or macro>best[1]+1e-12 or (abs(macro-best[1])<=1e-12 and loss<best[2]):
            best=(step,macro,loss)
        check(int(x['best_step'])==best[0],'Inner-best history mismatch')
    check(best[0]==SNAP_BEST and close(best[1],SNAP_MACRO) and close(best[2],SNAP_LOSS),
          'Unexpected selected checkpoint; do not reselect on outer/test')
    return best

def verify_snapshot(a,root):
    cfg=read(root/'manifest.json'); summary=read(root/'training_summary.json')
    data,rows=snapshot_config(a,cfg)
    check(summary['signature']==digest(cfg) and summary['planned_steps']==2843
          and summary['last_step']==2500 and summary['best_step']==SNAP_BEST
          and summary.get('snapshot_export') is True and summary['early_stopped'] is False
          and summary.get('source_resume_sha')==SNAP_RESUME_SHA
          and close(summary['best_inner_macro'],SNAP_MACRO)
          and close(summary['best_inner_loss'],SNAP_LOSS),'Not the frozen P1 snapshot summary')
    with (root/'validation_curve.csv').open(encoding='utf-8-sig',newline='') as f:
        snapshot_history(list(csv.DictReader(f)),cfg)
    ref=sh.core.load_logits(root,cfg,rows,TASK)
    with np.load(root/'task_oof_0.npz',allow_pickle=False) as x:lengths=x['lengths']
    check(lengths.shape==rows.shape and np.issubdtype(lengths.dtype,np.integer)
          and (lengths>=0).all(),'Invalid OOF token lengths')
    return cfg,summary,data,rows,ref,lengths

def weight_check(a):
    cfg,ss,*_=llama.verify_train(a,a.checkpoints)
    import torch
    ck=torch.load(a.checkpoints/'task_oof_0.pt',map_location='cpu',weights_only=True)
    check(ck['config']==cfg and ck['task']==TASK and ck['selection']=='best'
          and ck['step']==ss['best_step'] and isinstance(ck['state'],dict) and bool(ck['state']),
          'Invalid inner-best adapter state')
    # P1 cache audit uses metadata ONLY, not test text, labels, predictions or aggregate statistics.
    # Re-export may serialize equivalent tensor values into different bytes; if original
    # snapshot P1 cache exists and differs, fail closed rather than claim an exact replay.
    pm=Path('test_v27a_snapshot2500/manifest.json')
    if a.route=='snapshot' and pm.is_file():
        m=read(pm)
        check(m.get('phase')=='p1' and m.get('manifest_sha')==digest(cfg)
              and m.get('best_step')==ss['best_step']
              and m.get('checkpoint_sha')==sha_file(a.checkpoints/'task_oof_0.pt')
              and m.get('oof_sha')==sha_file(a.checkpoints/'task_oof_0.npz'),
              'Snapshot differs from original P1 artifact. Restore the original exported folder.')
    print(f'{a.route}: saved {ss["last_step"]}/2843, inner best {ss["best_step"]}, '
          f'inner macro {ss.get("best_inner_macro","unavailable")}',flush=True)
    return cfg,ss

def emergency_export(a):
    check(a.route=='snapshot','Emergency export only applies to snapshot route')
    dst=a.checkpoints
    if dst.exists():
        weight_check(a)
        print('Existing snapshot verified; no export or overwrite.',flush=True)
        return
    import torch
    cp=a.resume_root/'task_oof_0.resume.pt';cfg=read(a.resume_root/'manifest.json')
    check(cp.is_file() and sha_file(cp)==SNAP_RESUME_SHA,
          'Original saved step-2500 resume required; later resume cannot reconstruct missing best')
    data,rows=snapshot_config(a,cfg)
    r=torch.load(cp,map_location='cpu',weights_only=True)
    check(r['signature']==digest(cfg) and r['step']==2500 and r['epoch_seen']==40000
          and not r['stopped'],'Unexpected resume payload')
    best=r['best']; step,macro,loss=snapshot_history(r['history'],cfg)
    check(best['step']==step and close(best['macro'],macro) and close(best['loss'],loss),
          'Best state mismatch')
    backbone=a.backbone or Path(cfg['model'])
    llama.verify_backbone(cfg,backbone)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
    from transformers import AutoTokenizer
    torch.set_float32_matmul_precision('high')
    tok=AutoTokenizer.from_pretrained(str(backbone),local_files_only=True)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    check(pad is not None,'No pad token')
    model,count=llama.load_model(torch,backbone,SimpleNamespace(no_checkpoint=True,rank=8))
    check(count==96,'Wrong Llama adapter count')
    sh.core.apply_state(model,best['state'])
    cache,ln=llama.tokenize(tok,data,rows)
    z=llama.predict(torch,model,cache,pad,rows,1,True)
    lengths=np.asarray([ln[int(i)] for i in rows])
    inds=np.unique(np.r_[np.arange(min(len(rows),16)),np.argsort(-lengths,kind='stable')[:4]])
    replay=llama.predict(torch,model,cache,pad,rows[inds],1)
    check(float(np.max(np.abs(replay-z[inds])))<=TOL,'Snapshot replay failed')
    check(not dst.exists() and sha_file(cp)==SNAP_RESUME_SHA,'Resume or destination changed during export')
    dst.parent.mkdir(parents=True,exist_ok=True)
    # Publish only a complete, checked directory. The original resume is read-only.
    with tempfile.TemporaryDirectory(prefix='.v27a_export_',dir=dst.parent) as tmp:
        stage=Path(tmp)/'snapshot'
        stage.mkdir()
        json_save(stage/'manifest.json',cfg)
        sh.core.torch_save(torch,stage/'task_oof_0.pt',
                         dict(state=best['state'],config=cfg,task=TASK,step=step,selection='best'))
        npz_save(stage/'task_oof_0.npz',rows=rows,logits=z,signature=digest(cfg),lengths=lengths)
        sh.core.save_csv(stage/'validation_curve.csv',r['history'])
        json_save(stage/'training_summary.json',dict(signature=digest(cfg),best_step=step,
            best_inner_macro=macro,best_inner_loss=loss,last_step=2500,planned_steps=2843,
            early_stopped=False,snapshot_export=True,source_resume_sha=SNAP_RESUME_SHA))
        verify_snapshot(a,stage)
        check(not dst.exists(),'Destination already exists')
        stage.rename(dst)
    print('Emergency snapshot exported:',dst,flush=True)
    print('If P1 metadata exists, compare original checkpoint identity with --stage weights before P2.',flush=True)

def normal_export(a):
    """Finalize only a completed 2843-step resume; never launch more training."""
    check(a.route=='normal','Normal export requires normal route')
    root=a.checkpoints
    if (root/'training_summary.json').is_file():
        weight_check(a)
        print('Normal full export already present; no writes.',flush=True);return
    import torch
    cfg=read(root/'manifest.json')
    cp=root/'task_oof_0.resume.pt'
    check(cp.is_file(),'No complete normal export or resume found')
    r=torch.load(cp,map_location='cpu',weights_only=True)
    check(r['signature']==digest(cfg) and cfg['experiment']=='V27A'
          and r['step']==2843 and r['epoch_seen']==45480,
          'Normal export requires a fully saved step 2843. Resume training separately if desired.')
    check(r['best'] is not None and r['best']['step'] in cfg['eval_steps'],
          'Missing inner-best checkpoint')
    del r
    import v27a_train
    # Original finalizer reloads the exact manifest, verifies the scheduler,
    # skips all completed optimizer steps and writes real last/best OOF.
    args=[str(a.train),'--output',str(root),'--micro-batch',str(cfg['micro_batch']),
          '--save-every',str(cfg['save_every']),'--backbone',str(a.backbone or Path(cfg['model'])),
          *option_args(a,SOURCE_FLAGS)]
    if not cfg['checkpoint']:args+=['--no-checkpoint']
    invoke(v27a_train.main,args)
    weight_check(a)


def option_args(a,names):
    out=[]
    for name in names:
        value=getattr(a,name)
        if value is not None:out+=['--'+name.replace('_','-'),str(value)]
    return out

def invoke(fn,args):
    old=sys.argv
    try:
        sys.argv=[old[0],*args]
        fn()
    finally:sys.argv=old

def no_p1(a):
    check(a.test.is_file(),'Missing P2 test file: '+str(a.test))
    check(a.test.resolve()!=a.train.resolve() and sha_file(a.test)!=sha_file(a.train),'Train/test must differ')
    p1=Path('testp1.json')
    if p1.is_file():
        check(a.test.resolve()!=p1.resolve() and sha_file(a.test)!=sha_file(p1),
              'P1 test data refused by P2-only launcher')
    # Arbitrary filenames and counts supported; true P2 origin must be confirmed by user.
    llama.read_test(a.test)

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--route',choices=('snapshot','normal'),required=True)
    p.add_argument('--stage',choices=('plan','weights','export','check','smoke','infer','fuse','all','local'),default='all')
    p.add_argument('--train',type=Path,default=Path('train.json'))
    p.add_argument('--test',type=Path,default=Path('testp2.json'))
    llama.source_args(p)
    p.add_argument('--checkpoints',type=Path)
    p.add_argument('--resume-root',type=Path,default=Path(DEFAULT))
    p.add_argument('--backbone',type=Path)
    p.add_argument('--batch',type=int,choices=(1,2,4),default=1)
    p.add_argument('--pred-out',type=Path)
    p.add_argument('--fusion-out',type=Path)
    p.add_argument('--local-out',type=Path)
    for k,v in FUSION_DEFAULTS.items():p.add_argument('--'+k.replace('_','-'),type=Path,default=Path(v))
    a=p.parse_args(argv)
    tag='snapshot2500' if a.route=='snapshot' else 'normal'
    a.checkpoints=a.checkpoints or Path(SNAPSHOT if a.route=='snapshot' else DEFAULT)
    a.pred_out=a.pred_out or Path('p2_v27a_'+tag+'_oof0')
    a.fusion_out=a.fusion_out or Path('p2_v27a_'+tag+'_fiveway')
    a.local_out=a.local_out or Path('v27a_'+tag+'_vs_v16_oof0')
    a.phase='p2'
    protected=[Path.cwd(),a.train,a.test,a.checkpoints,a.resume_root,a.backbone,
               *[getattr(a,n) for n in SOURCE_FLAGS+FUSION_FLAGS]]
    def overlaps(x,y):
        # Do not let new outputs be inside/above historical source directories.
        x,y=x.resolve(),y.resolve()
        if x==Path.cwd().resolve() or y==Path.cwd().resolve():return x==y
        return x==y or x in y.parents or y in x.parents
    outs=[a.pred_out,a.fusion_out,a.local_out]
    for i,x in enumerate(outs):
        check(all(not overlaps(x,y) for y in [*protected,*outs[:i]] if y is not None),
              'Output must be separate from inputs and other outputs: '+str(x))
        check(not x.name.lower().startswith('test_'),'Use P2-specific output directory')
    if a.route=='snapshot':
        check(not overlaps(a.checkpoints,a.resume_root),'Snapshot must be separate from original resume')
    return a

def main(argv=None):
    a=parse(argv)
    infer=[str(a.test),'--train',str(a.train),'--phase','p2','--checkpoints',str(a.checkpoints),
           '--output',str(a.pred_out),'--batch',str(a.batch),*option_args(a,SOURCE_FLAGS+('backbone',))]
    fuse=[str(a.train),'--test',str(a.test),'--phase','p2','--candidate','v27a','--v27a',str(a.checkpoints),
          '--v27a-pred',str(a.pred_out),'--out',str(a.fusion_out),*option_args(a,SOURCE_FLAGS+FUSION_FLAGS)]
    if a.stage=='plan':
        print('Route:',a.route,'checkpoint:',a.checkpoints)
        print('Test:',a.test,'raw output:',a.pred_out,'fusion output:',a.fusion_out)
        print('First complete audited V16 P2 baseline; then weights, smoke, infer, fuse.')
        return
    # Only the wrapper process changes verifier; original modules/files are untouched.
    old=llama.verify_train
    llama.verify_train=verify_snapshot if a.route=='snapshot' else FULL_VERIFY
    try:
        if a.stage=='export':
            (emergency_export if a.route=='snapshot' else normal_export)(a);return
        if a.stage=='weights':
            cfg,_=weight_check(a)
            llama.verify_backbone(cfg,a.backbone or Path(cfg['model']))
            print('CPU weights/split/backbone check passed; no test or GPU used.',flush=True);return
        if a.stage=='local':
            weight_check(a)
            import v26_v27_fusion as f
            invoke(f.main,[str(a.train),'--candidate','v27a','--v27a',str(a.checkpoints),
                           '--out',str(a.local_out),*option_args(a,SOURCE_FLAGS+('v11c',))])
            return
        no_p1(a)
        weight_check(a)
        if a.stage in ('check','smoke','infer','all'):
            flags=['--check'] if a.stage=='check' else ['--smoke'] if a.stage=='smoke' else []
            invoke(llama.main,infer+flags)
        if a.stage in ('fuse','all'):
            import v26_v27_fusion as f
            invoke(f.main,fuse)
    finally:
        llama.verify_train=old

if __name__=='__main__':
    main()
