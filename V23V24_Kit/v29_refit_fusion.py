"""V29 fixed refit augmentation of the frozen V27A five-way system.
No training, test fitting, class/length/language statistics or weight search.
Primary exports only; A-only planned for budget fallback, AB for both.
Prediction-only outputs; NOT a Codabench-ready three-file submission.
"""
import argparse,sys,tempfile,zipfile
from pathlib import Path
sys.path.append(str(Path.cwd()))
import numpy as np
import v28_refit_inference as r
import v16_fourway_inference as f
import v26_v27_fusion as five
import v27a_inference as llama
import v27a_p2 as snapshot
from v13a_ngram_fusion import check,read,digest
from v13a_p1_word2 import sha_file,json_save,npz_save,final_labels

def fixed_mix(p0,q0,z8,z4,z12,zll,s,za,zb=None):
    """Mean each original/Refit branch's p and q separately, then route."""
    b0=(p0,q0)
    b1=five.branch(z8,s)
    b2=five.branch(z4,s)
    c=five.branch(z12,s);l=five.branch(zll,s)
    ar=five.branch(za,s)
    cnew=tuple((x+y)/2 for x,y in zip(c,ar))
    lnew=l if zb is None else tuple((x+y)/2 for x,y in zip(l,five.branch(zb,s)))
    y,p,q=five.mean_branches([b0,b1,b2,cnew,lnew])
    check(np.array_equal(y==1,p.argmax(1)==1),'LGT routing changed')
    return y,p,q

def original_check(a,ids,ts,ss,base,extras,au,old,p4,q4,y,p5,q5):
    root=a.baseline_fourway
    bm=read(root/'manifest.json')
    check(bm.get('formula')==f.FORMULA and bm.get('official_train_sha')==ts
          and bm.get('test_sha')==ss and bm.get('baseline')==base
          and all(bm.get(k)==v[1] for k,v in zip(('v11c','v12b','v12c'),extras)),
          'V16 provenance mismatch')
    with np.load(root/'ensemble_fourway.npz',allow_pickle=False) as k:
        check(np.array_equal(k['base_prob'],p4) and np.array_equal(k['guard_ungated'],q4)
              and np.array_equal(k['labels'],old),'V16 probability replay mismatch')
    check(read(root/'prediction_v16_fourway.json')==f.labels(ids,old),'V16 prediction replay mismatch')
    root5=a.baseline_fiveway
    m=read(root5/'manifest.json')
    expected=dict(version=1,candidate='v27a',phase='p2',official_train_sha=ts,test_sha=ss,n=len(ids),
                  formula=five.formula(SimpleCandidate()),v16_manifest_sha=sha_file(root/'manifest.json'),
                  v16_prob_sha=sha_file(root/'ensemble_fourway.npz'),llama=au)
    check(m==expected,'Frozen five-way provenance mismatch')
    with np.load(root5/'ensemble.npz',allow_pickle=False) as k:
        check(str(k['signature'])==digest(m) and np.array_equal(k['base_prob'],p5)
              and np.array_equal(k['guard_ungated'],q5) and np.array_equal(k['labels'],y),
              'Frozen five-way probability replay mismatch')
    pred=root5/'prediction_v27a_fiveway.json'
    check(read(pred)==f.labels(ids,y),'Frozen five-way prediction replay mismatch')
    with zipfile.ZipFile(pred.with_suffix('.zip')) as z:
        check(z.namelist()==['prediction.json'] and z.read('prediction.json')==pred.read_bytes(),
              'Frozen five-way prediction ZIP mismatch')
    return dict(manifest_sha=sha_file(root5/'manifest.json'),prob_sha=sha_file(root5/'ensemble.npz'),
                prediction_sha=sha_file(pred))

class SimpleCandidate:
    candidate='v27a'

def formula(variant):
    weights=dict(V15D=.2,V11C=.2,V12B=.2,V12C=.1,V28A=.1,V27A=.2)
    if variant=='ab':weights.update(V27A=.1,V28B=.1)
    return dict(weights=weights,temperature=2.,extra_ngram='fold0 mean Word2/Char34',
                policy='paired anchor/guard; equal five family slots; fixed refit split',
                primary_steps=dict(V28A=3225,**({'V28B':1900} if variant=='ab' else {})))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('train',type=Path);p.add_argument('test',type=Path)
    p.add_argument('--variant',choices=('a','ab'),required=True,
                   help='Choose based on compute availability before examining outputs')
    r.source_args(p)
    for k,v in dict(v12a='v12a_4b_1024_pilot',v12b='v12b_4b_1024_full',
          v11c='v11c_8b_nf4_full_mb1',base_pred='test_v15d_p2_audited',
          test_v15a='test_v15a_p2_audited',ngram_cache='v15d_p2_audited_ngram',
          v11c_pred='p2_v11c_oof0',v12b_pred='p2_v12b_oof0',v12c_pred='p2_v12c_oof0',
          baseline_fourway='p2_v16_fourway',baseline_fiveway='p2_v27a_snapshot2500_fiveway',
          snapshot='v27a_llama8b_snapshot2500',llama_pred='p2_v27a_snapshot2500_oof0',
          refit_a='v28a_8b_nf4_full_refit',refit_b='v28b_llama8b_nf4_full_refit',
          pred_a='p2_v28a_step3225',pred_b='p2_v28b_step1900').items():
        p.add_argument('--'+k.replace('_','-'),type=Path,default=Path(v))
    p.add_argument('--out',type=Path);p.add_argument('--check',action='store_true')
    a=p.parse_args(argv);a.phase='p2'
    a.out=a.out or Path('p2_v29_refit_'+a.variant)
    r.disjoint(a.out,[v for k,v in vars(a).items() if isinstance(v,Path) and k!='out'])
    _,ids=r.records_test(a.train,a.test,'p2');ts,ss=sha_file(a.train),sha_file(a.test)
    pilot=read(a.pilot_dir/'manifest.json')
    check(pilot['patch_manifest']['train_sha256']==ts,'Official train mismatch')
    p0,q0,s,base=f.baseline(a,ts,ss,ids)
    extras=[f.extra(root,cache,kind,ts,ss,ids,pilot) for root,cache,kind in
        [(a.v11c,a.v11c_pred,'8b'),(a.v12b,a.v12b_pred,'4b'),(a.v12c,a.v12c_pred,'12c')]]
    m4,m8=[read(x/'manifest.json') for x in (a.v12b,a.v12c)]
    for k in ('actual_train_groups','inner_dev_groups','outer_groups','audit_sha','style_sha'):
        check(m4[k]==m8[k],'V12B/C split mismatch')
    training=snapshot.verify_snapshot(a,a.snapshot)
    zll,au=llama.verified(a,a.snapshot,a.llama_pred,ids,training)
    z8,z4,z12=[x[0] for x in extras]
    old,p4,q4,y5,p5,q5=five.evaluate(p0,q0,[z8,z4,z12],s,zll)
    frozen=original_check(a,ids,ts,ss,base,extras,au,old,p4,q4,y5,p5,q5)
    za,ma=r.verified_cache(a,'a',a.refit_a,3225,a.pred_a,ids,ts,ss,'p2')
    zb=mb=None
    if a.variant=='ab':
        zb,mb=r.verified_cache(a,'b',a.refit_b,1900,a.pred_b,ids,ts,ss,'p2')
    y,p,q=fixed_mix(p0,q0,z8,z4,z12,zll,s,za,zb)
    meta=dict(version=1,candidate='V29_'+a.variant,phase='p2',official_train_sha=ts,test_sha=ss,
              n=len(ids),formula=formula(a.variant),frozen_v27a=frozen,refit_a=ma,refit_b=mb,
              fusion_script_sha=sha_file(Path(__file__)))
    check(abs(sum(meta['formula']['weights'].values())-1)<1e-12,'Weights do not sum to one')
    print('Original V16 and V27A exact replay passed; fixed Refit provenance and LGT invariants passed.',flush=True)
    if a.check:return
    check(not a.out.exists() or not any(a.out.iterdir()),'Choose separate fresh output, no overwrite')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.v29_',dir=a.out.parent) as tmp:
        stage=Path(tmp)/'complete';stage.mkdir()
        npz_save(stage/'ensemble.npz',base_prob=p,guard_ungated=q,labels=y,signature=digest(meta))
        pred=stage/'prediction.json';json_save(pred,f.labels(ids,y))
        check(read(pred)==f.labels(ids,y),'Prediction replay failed')
        with zipfile.ZipFile(stage/'prediction_only.zip','w',zipfile.ZIP_DEFLATED) as z:
            z.write(pred,'prediction.json')
        with zipfile.ZipFile(stage/'prediction_only.zip') as z:
            check(z.namelist()==['prediction.json'] and z.read('prediction.json')==pred.read_bytes()
                  and z.testzip() is None,'Bad prediction-only archive')
        json_save(stage/'manifest.json',dict(meta,ensemble_sha=sha_file(stage/'ensemble.npz'),
                  prediction_sha=sha_file(pred)))
        if a.out.exists():a.out.rmdir()
        stage.rename(a.out)
    print('Validated experimental prediction:',a.out/'prediction.json')
    print('Prediction-only archive. Do NOT submit without updated report/repository and official final package checks.')

if __name__=='__main__':main()
