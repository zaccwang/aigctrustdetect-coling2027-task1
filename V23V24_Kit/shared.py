"""Shared official-group split and report helpers. No test-set access."""
import hashlib, math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
import v12b_full as core
from v13a_ngram_fusion import context, split, read, digest, check
from v13a_p1_word2 import sha_file, json_save

def input_data(a):
    a.standalone=False
    data=read(a.train)
    ctx=context(a,data)
    v9c,folds,langs,rep,light,sel=ctx
    pilot=read(a.pilot_dir/'manifest.json')
    check(len(data)==19200 and len(rep)==1200 and all((folds==str(k)).sum()==3840 for k in range(5)), 'Official split sizes changed')
    check(pilot['architecture']==core.ARCH and pilot['rank']==8 and pilot['epochs']==2 and pilot['max_len']==384, 'Unexpected pilot')
    pool=core.pool_for(len(data),rep,light)
    return data,ctx,pilot,pool

def partition(ctx,pool,task,full):
    _,folds,langs,rep,light,sel=ctx
    kind,held=task.split('_',1)
    check(kind in ('oof','lolo'),'Unknown split')
    labels=folds if kind=='oof' else langs
    check(held in labels,'Unknown held-out split')
    eligible=np.flatnonzero(labels!=held)
    dev=np.sort(np.random.default_rng(core.DEV_SEED).choice(np.setdiff1d(eligible,pool),200,replace=False))
    tr=np.setdiff1d(eligible if full else np.intersect1d(pool,eligible),dev)
    outer=sel[labels[sel]==held]
    check(len(dev)==200 and len(tr)>0 and len(outer)>0 and not np.intersect1d(tr,dev).size and not np.intersect1d(tr,outer).size and not np.intersect1d(dev,outer).size and (labels[tr]!=held).all() and (labels[dev]!=held).all(),'Split leakage')
    return tr,dev,outer

def source_check(a,ctx,pilot,ref):
    checks=dict(source_manifest_sha=digest(pilot),train_sha=sha_file(a.train),audit_sha=sha_file(a.audit),style_sha=sha_file(a.style))
    for k,v in checks.items(): check(ref.get(k)==v,'Historical manifest mismatch: '+k)
    return checks

def seed(task):
    return 2027+int(hashlib.sha256(task.encode()).hexdigest()[:7],16)

def report(a,s):
    p=a.output/'training_summary.json'
    check(p.is_file() and read(p)['signature']==digest(s.cfg),'Training incomplete')
    task=s.cfg['task']
    best=core.load_logits(a.output,s.cfg,s.outer,task)
    last=core.load_logits(a.output,s.cfg,s.outer,task+'_last')
    with np.load(a.output/f'task_{task}.npz',allow_pickle=False) as f: lengths=f['lengths']
    check(lengths.shape==s.outer.shape,'Length alignment')
    y=s.outer%3
    variants=dict(s.references, **{a.arm+'_best':best,a.arm+'_last':last})
    ref=next(iter(s.references.values())).argmax(1)
    output=[]
    for label,m in {'all':np.ones(len(y),bool),'short_384':lengths<=384,'385_768':(lengths>384)&(lengths<=768),'769_1024':(lengths>768)&(lengths<=1024),'1025_plus':lengths>1024}.items():
        main=m&s.main; h=m&s.light&(y==2); binary=main&(y!=1)
        if not main.any():continue
        for name,z in variants.items():
            pr=z.argmax(1); f=f1_score(y[main],pr[main],labels=[0,1,2],average=None,zero_division=0)
            auc=roc_auc_score(y[binary]==2,z[binary,2]-z[binary,0]) if len(set(y[binary]))==2 else np.nan
            output.append(dict(task=task,subset=label,model=name,n=int(main.sum()),macro=float(f.mean()),HWT=f[0],LGT=f[1],HLT=f[2],errors=int((main&(pr!=y)).sum()),fixed=int((main&(ref!=y)&(pr==y)).sum()),broken=int((main&(ref==y)&(pr!=y)).sum()),HWT_to_HLT=int((main&(y==0)&(pr==2)).sum()),HLT_to_HWT=int((main&(y==2)&(pr==0)).sum()),light_correct=int((h&(pr==2)).sum()),light_n=int(h.sum()),auc_HWT_HLT=auc))
    scores=[r for r in output if r['subset']=='all']
    core.save_csv(a.output/'long_context_scores.csv',scores)
    core.save_csv(a.output/'long_context_details.csv',output)
    core.save_csv(a.output/'predictions_oof.csv',[dict(row=int(r),label=int(r%3),group_id=s.data[r//3]['group_id'],language=s.langs[r//3],representative=bool(s.main[i]),light_HLT=bool(s.light[i] and r%3==2),tokens=int(lengths[i]),best=int(best[i].argmax()),last=int(last[i].argmax())) for i,r in enumerate(s.outer)])
    print(pd.DataFrame(scores).to_string(index=False),flush=True)

def setup_namespace(a,data,ctx,cfg,tr,dev,outer,refs,backbone):
    rows=core.rows_for(outer)
    return SimpleNamespace(data=data,cfg=cfg,backbone=backbone,tr=core.rows_for(tr),dev=core.rows_for(dev),outer=rows,main=np.isin(outer,ctx[3]).repeat(3),light=np.isin(outer,ctx[4]).repeat(3),langs=ctx[2],references=refs)

def arguments(p):
    p.add_argument('train',type=Path)
    for flag,default in [('v9c','v9c_4b_full'),('pilot-dir','v8_lora_pilot'),('audit','audit.csv'),('style','style_oof.csv'),('v12a','v12a_4b_1024_pilot'),('v12c','v12c_8b_nf4_1024_full')]:
        p.add_argument('--'+flag,type=Path,default=Path(default))
    p.add_argument('--backbone',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--micro-batch',type=int,choices=(1,2,4,8),default=2)
    p.add_argument('--save-every',type=int,default=100)
    p.add_argument('--smoke-steps',type=int,default=25)
    g=p.add_mutually_exclusive_group();g.add_argument('--check',action='store_true');g.add_argument('--smoke',action='store_true');g.add_argument('--report-only',action='store_true')

def execute(a,s,train):
    check(3<=a.smoke_steps<=100 and a.save_every>0,'Invalid smoke/save cadence')
    check(a.output.resolve() not in {x.resolve() for x in (a.v9c,a.pilot_dir,a.v12a,a.v12c,s.backbone)},'Use separate output')
    if a.check:
        print('Check passed; no GPU load or output.',flush=True);return
    if a.report_only:
        check((a.output/'manifest.json').is_file() and read(a.output/'manifest.json')==s.cfg,'Report configuration mismatch')
        report(a,s);return
    if a.smoke: train(a,s);return
    a.output.mkdir(parents=True,exist_ok=True)
    m=a.output/'manifest.json'
    if m.exists():check(read(m)==s.cfg,'Resume manifest mismatch; do not change micro-batch or flags')
    else:
        check(not any(a.output.iterdir()),'Output not empty')
        json_save(m,s.cfg)
    if (a.output/'training_summary.json').is_file():report(a,s);return
    train(a,s)
