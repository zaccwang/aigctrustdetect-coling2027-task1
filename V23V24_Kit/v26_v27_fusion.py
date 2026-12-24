"""V26A drop V11C; V27A fixed V16+Llama five-way. CPU OOF0 or phase inference.
No Fold1 in OOF0. No test fitting or weight search. Replays existing V16 first.
"""
import argparse,sys,zipfile
from pathlib import Path
sys.path.append(str(Path.cwd()))
import numpy as np
from sklearn.metrics import f1_score
import v16_check_audited as v
import v16_fourway_inference as f
import v15d_fusion as d
import v27a_inference as llama
from v13a_ngram_fusion import read,digest,check
from v13a_p1_word2 import sha_file,json_save,npz_save,softmax_t2,final_labels
from v13d_language_fusion import ensure_output

def branch(z,s):return softmax_t2(z),d.guarded_fusion(z,z,s,np.ones(len(s)))

def mean_branches(branches):
    for p,q in branches:f.probcheck(p,q,len(p))
    p,q=(np.mean([x[j] for x in branches],axis=0) for j in (0,1))
    f.probcheck(p,q,len(p));return final_labels(p,q),p,q

def evaluate(p0,q0,xs,s,z=None):
    # Frozen original, then one predefined candidate.
    old,p4,q4=f.combine(p0,q0,*xs[:2],s,xs[2])
    if z is None:
        y,p,q=mean_branches([(p0,q0),branch(xs[1],s),branch(xs[2],s)])
    else:
        pl,ql=branch(z,s);p=(4*p4+pl)/5;q=(4*q4+ql)/5
        f.probcheck(p,q,len(s));y=final_labels(p,q)
    return old,p4,q4,y,p,q

def local(a):
    a.task='oof_0';a.check=False;a.standalone=False
    data,ctx=v.start(a)
    rows,z,c,rep,light,lengths,s,source=v.baseline(a,data,ctx)
    p0,q0=v.probabilities(z,c,s);v.check_baseline(a,rows,rep,light,v.ensemble([(p0,q0)]),z.argmax(1))
    extras=[]
    for root,size,width in [(a.v11c,8,384),(a.v12b,4,1024),(a.v12c,8,1024)]:
        cfg=read(root/'manifest.json')
        check(cfg['size']==size and cfg['max_len']==width and len(cfg['training_groups'])==19200,'Wrong V16 branch')
        if width==1024:check(read(root/'training_summary.json')['signature']==digest(cfg),'Incomplete V16 branch training')
        extras.append(v.load_extra(str(root),a,ctx,rows))
    xs=[x[1] for x in extras]
    zz=None
    if a.candidate=='v27a':
        cfg,summ,_,r,zz,_=llama.verify_train(a,a.v27a)
        check(np.array_equal(rows,r),'Llama row mismatch')
    old,p4,q4,pred,p,q=evaluate(p0,q0,xs,s,zz)
    y=rows%3;h=light&(y==2)
    check(int(rep.sum())==651 and abs(f1_score(y[rep],old[rep],average='macro')-.9846300683411133)<1e-10,'Original V16 OOF replay mismatch')
    # Length bins use original V15A/branch reference lengths, never test lengths.
    subsets={'all':np.ones(len(y),bool),'<=384':lengths<=384,'385-768':(lengths>384)&(lengths<=768),
             '769-1024':(lengths>768)&(lengths<=1024),'>1024':lengths>1024}
    for k in sorted(set(ctx[2])):subsets['lang_'+str(k)]=ctx[2][rows//3]==k
    results=[]
    variants=[('V16_fourway',old),(a.candidate.upper(),pred)]
    if zz is not None:variants.insert(1,('V27A_raw',zz.argmax(1)))
    for label,mask in subsets.items():
        m=rep&mask;lh=h&mask
        if not m.any():continue
        for name,r in variants:
            fs=f1_score(y[m],r[m],labels=[0,1,2],average=None,zero_division=0)
            results.append(dict(subset=label,model=name,n=int(m.sum()),macro=float(fs.mean()),HWT=fs[0],LGT=fs[1],HLT=fs[2],
                errors=int((m&(r!=y)).sum()),fixed=int((m&(old!=y)&(r==y)).sum()),broken=int((m&(old==y)&(r!=y)).sum()),
                light_correct=int((lh&(r==2)).sum()),light_n=int(lh.sum())))
    meta=dict(version=1,candidate=a.candidate,mode='local_oof0',source=source,extras=[x[2] for x in extras],formula=formula(a))
    if zz is not None:meta['llama']=dict(manifest=digest(cfg),logits_sha=sha_file(a.v27a/'task_oof_0.npz'))
    ensure_output(a.out,meta)
    v.save_csv(a.out/'comparison.csv',[x for x in results if x['subset']=='all'])
    v.save_csv(a.out/'subsets.csv',results)
    v.save_csv(a.out/'details.csv',[dict(row=int(r),label=int(y[i]),language=ctx[2][r//3],length=int(lengths[i]),representative=bool(rep[i]),light_HLT=bool(h[i]),v16=int(old[i]),candidate=int(pred[i]),llama=int(zz[i].argmax()) if zz is not None else '') for i,r in enumerate(rows)])
    for x in results:
        if x['subset']=='all':print(x,flush=True)

def formula(a):
    families=['V15D','V12B_1024','V12C_1024']
    if a.candidate=='v27a':families=['V15D','V11C_384','V12B_1024','V12C_1024','V27A_Llama_1024']
    return dict(families=families,weights=[1/len(families)]*len(families),temperature=2.,extra_ngram='fold0 mean Word2/Char34',policy='paired anchor/guard',folds=[0])

def phase(a):
    ts,ss=sha_file(a.train),sha_file(a.test);check(ts!=ss,'Train/test must differ')
    _,ids=llama.read_test(a.test);pilot=read(a.pilot_dir/'manifest.json')
    check(pilot['patch_manifest']['train_sha256']==ts,'Official train mismatch')
    p0,q0,s,base=f.baseline(a,ts,ss,ids)
    extras=[f.extra(root,cache,kind,ts,ss,ids,pilot) for root,cache,kind in [(a.v11c,a.v11c_pred,'8b'),(a.v12b,a.v12b_pred,'4b'),(a.v12c,a.v12c_pred,'12c')]]
    m4,m8=[read(r/'manifest.json') for r in (a.v12b,a.v12c)]
    for key in ('actual_train_groups','inner_dev_groups','outer_groups','audit_sha','style_sha'):
        check(m4[key]==m8[key],'V12B/C split mismatch')
    zz=None;au=None
    if a.candidate=='v27a':zz,au=llama.verified(a,a.v27a,a.v27a_pred,ids)
    old,p4,q4,y,p,q=evaluate(p0,q0,[x[0] for x in extras],s,zz)
    root=a.baseline_fourway;bm=read(root/'manifest.json')
    check(bm.get('formula')==f.FORMULA and bm.get('official_train_sha')==ts and bm.get('test_sha')==ss
          and bm.get('baseline')==base and all(bm.get(k)==x[1] for k,x in zip(('v11c','v12b','v12c'),extras)),'V16 provenance mismatch')
    with np.load(root/'ensemble_fourway.npz',allow_pickle=False) as k:
        check(np.array_equal(k['base_prob'],p4) and np.array_equal(k['guard_ungated'],q4) and np.array_equal(k['labels'],old),'V16 probability replay mismatch')
    check(read(root/'prediction_v16_fourway.json')==f.labels(ids,old),'V16 ID replay mismatch')
    meta=dict(version=1,candidate=a.candidate,phase=a.phase,official_train_sha=ts,test_sha=ss,n=len(ids),formula=formula(a),v16_manifest_sha=sha_file(root/'manifest.json'),v16_prob_sha=sha_file(root/'ensemble_fourway.npz'),llama=au)
    print('V16 replay passed; phase and fixed fusion verified.',flush=True)
    if a.check:return
    ensure_output(a.out,meta)
    name='prediction_v26a_long_context' if a.candidate=='v26a' else 'prediction_v27a_fiveway'
    pred=a.out/(name+'.json');js=f.labels(ids,y);json_save(pred,js);d.write_zip(pred.with_suffix('.zip'),pred)
    npz_save(a.out/'ensemble.npz',base_prob=p,guard_ungated=q,labels=y,signature=digest(meta))
    print('Submission ZIP:',pred.with_suffix('.zip'),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('train',type=Path);p.add_argument('--test',type=Path)
    p.add_argument('--candidate',choices=('v26a','v27a'),default='v26a');p.add_argument('--phase',choices=('p1','p2'),default='p1')
    llama.source_args(p)
    for key,default in [('full-dir','v13a_full'),('v15d-dir','v15d_fusion'),('v15a-dir','v15a_multiwindow'),('v11c','v11c_8b_nf4_full_mb1'),('v27a','v27a_llama8b_nf4_full_oof0')]:
        p.add_argument('--'+key,type=Path,default=Path(default))
    for key in ('base-pred','test-v15a','ngram-cache','v11c-pred','v12b-pred','v12c-pred','v27a-pred','baseline-fourway','out'):p.add_argument('--'+key,type=Path)
    p.add_argument('--check',action='store_true');a=p.parse_args()
    prefix='test' if a.phase=='p1' else 'p2'
    defaults=dict(base_pred='rehearsal_v15d_audited' if a.phase=='p1' else 'test_v15d_p2_audited',
        test_v15a='rehearsal_v15a_audited' if a.phase=='p1' else 'test_v15a_p2_audited',
        ngram_cache='rehearsal_ngram_audited' if a.phase=='p1' else 'v15d_p2_audited_ngram',
        **{k:f'{prefix}_{v0}' for k,v0 in [('v11c_pred','v11c_oof0'),('v12b_pred','v12b_oof0'),('v12c_pred','v12c_oof0'),
                       ('v27a_pred','v27a_oof0'),('baseline_fourway','v16_fourway')]},
        out=f'{prefix}_{a.candidate}_'+('long_context' if a.candidate=='v26a' else 'fiveway') if a.test else f'{a.candidate}_vs_v16_oof0')
    for k,value in defaults.items():
        if getattr(a,k) is None:setattr(a,k,Path(value))
    protected=[a.v9c,a.pilot_dir,a.v12a,a.v12b,a.v12c,a.v11c,a.v27a,a.full_dir,a.v15d_dir,a.v15a_dir,a.base_pred,a.test_v15a,a.ngram_cache,a.v11c_pred,a.v12b_pred,a.v12c_pred,a.v27a_pred,a.baseline_fourway,Path.cwd()]
    check(a.out.resolve() not in {x.resolve() for x in protected},'Separate output')
    if a.test:phase(a)
    else:
        check(not a.check,'--check is for phase inference; local runs report')
        local(a)
if __name__=='__main__':main()
