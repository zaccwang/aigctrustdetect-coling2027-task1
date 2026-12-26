"""Final three-file packaging for V29AB. Run in the original project root.
No training, network, submission or test-based model selection.
"""
import argparse, hashlib, json, subprocess, zipfile, sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path.cwd()))
from p2_delivery import sha, read, check, test_ids, validate_predictions

GITHUB='https://github.com/zaccwang/aigctrustdetect-coling2027-task1'
REPORT_SHA='9ad7c6a682a0f71e203c8a4de914db5a15983874cbf9cf82ad4cc654fcf351b8'
PRIMARY={
 'a': ('V28A',3225,'2420efaf6f629dac2847237eb9745805af5f67baecc6a0c2dd3ffecf47222db4','a9f10281266cf81d4340da1a7f0712b9ddac63758189127dc363eab876fa1372','v28a_8b_nf4_full_refit'),
 'b': ('V28B',1900,'05ab844bf175ac70b0f152ed86555a8d7105b863b1f6ec40a7e1956bd3dbacb9','e2f9d193d1d65279d2a9f6bdd62fcf0bce2fbffb7eb2b652d1a4a6803a2ffe59','v28b_llama8b_nf4_full_refit')}
WEIGHTS={'V15D':.2,'V11C':.2,'V12B':.2,'V12C':.1,'V28A':.1,'V27A':.1,'V28B':.1}
SOURCES=['V23V24_Kit/'+n for n in ['v28a_train.py','v28b_train.py','v28_refit_inference.py','v29_refit_fusion.py','test_v28_v29.py']]+['v29_delivery.py','report_source_v29.py','README_V29.md','README_V28B_V29.md']
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def result(root,train,test,ids):
    root=Path(root)
    m=read(root/'manifest.json')
    f=m['formula']
    ts=sha(train)
    check(m['candidate']=='V29_ab' and m['phase']=='p2' and m['n']==1000 and m['official_train_sha']==ts and m['test_sha']==sha(test),'Wrong phase/data/candidate')
    check(f==dict(weights=WEIGHTS,temperature=2.,extra_ngram='fold0 mean Word2/Char34',policy='paired anchor/guard; equal five family slots; fixed refit split',primary_steps={'V28A':3225,'V28B':1900}),'Unexpected fusion rule')
    check(m['fusion_script_sha']==sha('V23V24_Kit/v29_refit_fusion.py'),'Fusion script changed')
    for arm,(exp,step,h,sig,folder) in PRIMARY.items():
        info=m['refit_'+arm]
        ref=Path(folder)
        summary=read(ref/'training_summary.json')
        check(info['experiment']==exp and info['step']==step and info['checkpoint_sha']==h and info['manifest_sha']==sig and info['train_sha']==ts and info['selection']=='fixed_step' and info['full_training_pool'] is True and info['independent_oof'] is False,'Incorrect primary refit identity')
        check(summary['signature']==sig and summary['exports'][str(step)]==h and summary['last_saved_step']==3600 and summary['coverage']['docs_seen']==57600 and summary['selection']=='fixed_step_no_validation','Wrong final training summary')
        check(sha(ref/f'fixed_step_{step}.pt')==h and digest(read(ref/'manifest.json'))==sig,'Refit checkpoint/manifest differs')
        cache=Path(f'p2_v28{arm}_step{step}')
        check(sha(cache/'manifest.json')==info['cache_manifest_sha'] and sha(cache/'logits.npz')==info['logits_sha'],'Refit cache changed')
    old=Path('p2_v27a_snapshot2500_fiveway')
    for k,n in [('manifest_sha','manifest.json'),('prob_sha','ensemble.npz'),('prediction_sha','prediction_v27a_fiveway.json')]:
        check(sha(old/n)==m['frozen_v27a'][k],'Frozen baseline changed')
    pred=root/'prediction.json'
    arr=validate_predictions(pred,ids)
    check(sha(pred)==m['prediction_sha'] and sha(root/'ensemble.npz')==m['ensemble_sha'],'Fusion payload changed')
    with np.load(root/'ensemble.npz',allow_pickle=False) as z:
        check(str(z['signature'])==digest({k:v for k,v in m.items() if k not in ('prediction_sha','ensemble_sha')}),'Invalid fusion signature')
        p,q,y=z['base_prob'],z['guard_ungated'],z['labels']
        check(all(x.shape==(1000,3) and np.isfinite(x).all() and (x>=0).all() and np.allclose(x.sum(1),1,atol=1e-6) for x in [p,q]),'Invalid probability payload')
        check(np.allclose(p[:,1],q[:,1],atol=1e-6),'LGT mass changed')
        expected=np.where(p.argmax(1)==1,1,np.where(q[:,2]>q[:,0],2,0))
        check(np.array_equal(expected,y) and np.array_equal(y,[r['label'] for r in arr]),'Prediction labels disagree with fixed routing')
    with zipfile.ZipFile(root/'prediction_only.zip') as z:
        check(z.namelist()==['prediction.json'] and z.read('prediction.json')==pred.read_bytes() and z.testzip() is None,'Prediction-only ZIP mismatch')
    print('V29AB fixed-step identity, prediction IDs, probabilities and hashes passed.')
    return pred
def repo_check(repo,report):
    repo=Path(repo)
    check(sha(report)==REPORT_SHA,'Unexpected report bytes; use delivered V29 PDF')
    paths=['technical_report.pdf','README.md',*SOURCES]
    check(sha(repo/'technical_report.pdf')==REPORT_SHA,'Repository report differs')
    for rel in SOURCES:
        check(sha(repo/rel)==sha(rel),'Repository source differs: '+rel)
    check('README_V29.md' in (repo/'README.md').read_text(encoding='utf-8-sig'),'Root README must link V29 instructions')
    # Compare committed blob bytes, not a CRLF-converted checkout.
    for rel in paths:
        b=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+rel])
        check(hashlib.sha256(b).hexdigest()==sha(repo/rel),'Committed bytes differ: '+rel)
    print('Local Git HEAD report and V29 source bytes verified. Remote/public access must be checked separately.')
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--stage',choices=['verify','pack'],required=True)
    a.add_argument('--train',type=Path,default=Path('train.json'));a.add_argument('--test',type=Path,default=Path('testp2.json'))
    a.add_argument('--root',type=Path,default=Path('p2_v29_refit_ab'))
    a.add_argument('--report',type=Path,default=Path('technical_report_v29.pdf'))
    a.add_argument('--repo',type=Path,default=Path('../aigctrustdetect-coling2027-task1'))
    a.add_argument('--output',type=Path,default=Path('submission_v29ab_p2.zip'))
    a.add_argument('--confirm-public-repo',action='store_true')
    a=a.parse_args()
    ids=test_ids(a.test)
    pred=result(a.root,a.train,a.test,ids)
    if a.stage=='verify':return
    check(a.confirm_public_repo,'Confirm GitHub has been pushed and is publicly accessible')
    repo_check(a.repo,a.report)
    check(a.output.suffix=='.zip' and not a.output.exists(),'Choose a new ZIP filename')
    tmp=a.output.with_suffix('.zip.tmp');check(not tmp.exists(),'Partial archive exists')
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(pred,'prediction.json')
            z.write(a.report,'technical_report.pdf')
            z.writestr('github_url.txt',GITHUB+'\n')
        with zipfile.ZipFile(tmp) as z:
            check(z.namelist()==['prediction.json','technical_report.pdf','github_url.txt'] and z.testzip() is None,'Invalid submission archive')
            check(z.read('prediction.json')==pred.read_bytes() and hashlib.sha256(z.read('technical_report.pdf')).hexdigest()==REPORT_SHA,'ZIP bytes differ')
        tmp.replace(a.output)
    finally:
        if tmp.exists():tmp.unlink()
    print('Validated final ZIP:',a.output,'SHA256:',sha(a.output),'(not uploaded)')
if __name__=='__main__':main()
