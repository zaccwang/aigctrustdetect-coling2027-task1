"""Frozen Phase 2 orchestration and exact three-file submission packaging.
Run from COLING2027-V1. No uploads, test-driven tuning or automatic fallback.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

CANDIDATES = {
    'v16': ('p2_v16_fourway', 'prediction_v16_fourway'),
    'snapshot': ('p2_v27a_snapshot2500_fiveway', 'prediction_v27a_fiveway'),
}
FUSION = 'V23V24_Kit/v27a_p2.py'

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def test_ids(path):
    rows = read(path)
    check(isinstance(rows, list) and len(rows)==1000, 'Expected official Phase 2: exactly 1000 records')
    check(all(isinstance(r,dict) and type(r.get('id')) in (str,int) and isinstance(r.get('text'),str) for r in rows), 'Bad test schema')
    ids = [r['id'] for r in rows]
    check(len(set(ids))==len(ids), 'Duplicate test IDs')
    check(not Path('testp1.json').is_file() or sha(path)!=sha('testp1.json'), 'P1 input refused')
    return ids

def validate_predictions(path, ids):
    rows = read(path)
    check(isinstance(rows,list) and len(rows)==len(ids), 'Wrong prediction count')
    check(all(isinstance(r,dict) and set(r)=={'id','label'} and type(r['id']) in (str,int) and type(r['label']) is int and r['label'] in (0,1,2) for r in rows), 'Bad prediction keys or labels')
    check([(type(r['id']),r['id']) for r in rows]==[(type(i),i) for i in ids], 'Missing, duplicate or out-of-order IDs')
    return rows

def run(script,*args,dry=False):
    cmd=[sys.executable,'-u',script,*map(str,args)]
    print(subprocess.list2cmdline(cmd),flush=True)
    if not dry:
        subprocess.run(cmd,check=True)

def replay_v16(test,dry=False):
    run('v16_fourway_inference.py','train.json',test,'--base-pred','test_v15d_p2_audited',
        '--test-v15a','test_v15a_p2_audited','--ngram-cache','v15d_p2_audited_ngram',
        '--v11c-pred','p2_v11c_oof0','--v12b-pred','p2_v12b_oof0','--v12c-pred','p2_v12c_oof0',
        '--threeway','p2_v16_threeway','--out','p2_v16_fourway','--check',dry=dry)

def inventory(candidate):
    files=['train.json','audit.csv','style_oof.csv','v8_lora_pilot/manifest.json',
           'v9c_4b_full/manifest.json','v15a_multiwindow/manifest.json',
           'v15d_fusion/manifest.json','v15d_fusion/fusion_scores.csv']
    tasks=[f'oof_{k}' for k in range(5)]
    for t in tasks:
        files.append(f'v9c_4b_full/task_{t}.pt')
    val=Path('v15d_fusion/manifest.json')
    if val.is_file():
        tasks=sorted(set(tasks)|set(read(val)['source']['tasks']))
    for t in tasks:
        files.extend([f'v9c_4b_full/task_{t}.npz',f'v15a_multiwindow/task_{t}.npz',f'v13a_full/{t}_g0_b21_word2-char34/signals.npz'])
    for root in ('v11c_8b_nf4_full_mb1','v12b_4b_1024_full','v12c_8b_nf4_1024_full'):
        files.extend(f'{root}/{name}' for name in ('manifest.json','task_oof_0.pt','task_oof_0.npz'))
        if root.startswith('v12'):
            files.append(f'{root}/training_summary.json')
    if candidate=='snapshot':
        files.extend(f'v27a_llama8b_snapshot2500/{name}' for name in ('manifest.json','training_summary.json','validation_curve.csv','task_oof_0.pt','task_oof_0.npz'))
    return files

def preflight(candidate):
    paths=inventory(candidate)
    missing=[p for p in paths if not Path(p).is_file()]
    check(not missing,'Missing local artifacts:\n'+'\n'.join(missing))
    for root in ('v9c_4b_full','v11c_8b_nf4_full_mb1','v12b_4b_1024_full','v12c_8b_nf4_1024_full')+ (('v27a_llama8b_snapshot2500',) if candidate=='snapshot' else ()):
        model=Path(read(Path(root)/'manifest.json')['model'])
        # V9C may be a Hugging Face ID; the original code resolves it.
        if root!='v9c_4b_full':
            check((model/'config.json').is_file(), f'Pinned backbone unavailable: {model}; use original individual --backbone commands')
    print('Required file inventory present; deep provenance checks occur in original pipeline.')

def result_check(candidate,test,ids):
    root,stem=CANDIDATES[candidate];root=Path(root)
    meta=read(root/'manifest.json')
    check(meta.get('test_sha')==sha(test) and meta.get('official_train_sha')==sha('train.json') and meta.get('n')==1000,'Run identity mismatch')
    if candidate=='snapshot':
        check(meta.get('phase')=='p2' and meta.get('candidate')=='v27a' and len(meta['formula']['families'])==5,'Wrong five-way manifest')
    else:
        check(meta['formula']['weights']==[.25]*4,'Wrong four-way formula')
    pred=root/(stem+'.json')
    validate_predictions(pred,ids)
    with zipfile.ZipFile(root/(stem+'.zip')) as z:
        check(z.namelist()==['prediction.json'] and z.read('prediction.json')==pred.read_bytes(),'Original prediction ZIP mismatch')
    return pred

def package(candidate,test,report,github,out,ids):
    pred=result_check(candidate,test,ids)
    check(report.is_file() and report.read_bytes().startswith(b'%PDF-'),'Missing or invalid PDF')
    check('draft' not in report.stem.lower(),'Do not package the draft report; render the final registered-team report')
    check(re.fullmatch(r'https://github\.com/[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+/?',github) is not None,'Provide a public GitHub repository URL (not a branch or file)')
    check(not github.endswith('.git'),'Use the browser repository URL')
    check(out.suffix.lower()=='.zip' and not out.exists(),'Use a new .zip filename; will not overwrite')
    # Check report selection using metadata from the candidate-specific report generator.
    # PDF content review, repository visibility and organizer formatting are manually confirmed by user.
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.zip.tmp')
    check(not tmp.exists(),'Existing partial archive')
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(pred,'prediction.json')
            z.write(report,'technical_report.pdf')
            z.writestr('github_url.txt',github.rstrip('/')+'\n')
        with zipfile.ZipFile(tmp) as z:
            check(z.namelist()==['prediction.json','technical_report.pdf','github_url.txt'] and z.testzip() is None,'ZIP invalid')
            check(z.read('prediction.json')==pred.read_bytes() and z.read('technical_report.pdf')==report.read_bytes(),'ZIP payload mismatch')
        tmp.replace(out)
    finally:
        if tmp.exists():tmp.unlink()
    print('Validated package:',out,'SHA256:',sha(out),'(not uploaded)')
    
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('plan','preflight','infer','verify','pack'))
    p.add_argument('--candidate',choices=tuple(CANDIDATES),default='v16')
    p.add_argument('--test',type=Path,default=Path('testp2.json'))
    p.add_argument('--batch',choices=(1,2,4),type=int,default=2)
    p.add_argument('--report',type=Path)
    p.add_argument('--github-url')
    p.add_argument('--output',type=Path)
    p.add_argument('--confirm-report-and-public-repo',action='store_true',help='Confirm PDF describes selected method, meets official rules, and URL is publicly accessible')
    a=p.parse_args()
    dry=a.stage=='plan'
    if dry:
        print('Candidate:',a.candidate,'required local inputs:');print('\n'.join(inventory(a.candidate)))
    else:
        ids=test_ids(a.test)
    if a.stage=='preflight':
        preflight(a.candidate);return
    if a.stage in ('plan','infer'):
        if not dry:preflight(a.candidate)
        if a.candidate=='v16':
            run('v16_run_phase.py','p2','--test',a.test,'--batch',a.batch,*(['--plan'] if dry else []),dry=False)
            replay_v16(a.test,dry)
        else:
            if not dry:result_check('v16',a.test,ids)
            for stage in ('weights','smoke','infer','fuse'):
                run(FUSION,'--route','snapshot','--stage',stage,'--test',a.test,'--batch',1,dry=dry)
        if not dry:
            print('Validated prediction:',result_check(a.candidate,a.test,ids))
        return
    if a.stage=='verify':
        replay_v16(a.test)
        if a.candidate=='snapshot':
            run(FUSION,'--route','snapshot','--stage','weights','--test',a.test)
            # Existing fuse stage recomputes fixed probabilities and verifies all provenance.
            run(FUSION,'--route','snapshot','--stage','fuse','--test',a.test)
        print('Validated prediction:',result_check(a.candidate,a.test,ids));return
    check(a.report and a.github_url and a.output and a.confirm_report_and_public_repo,'Pack requires --report, --github-url, --output and explicit report/public-repo confirmation')
    package(a.candidate,a.test,a.report,a.github_url,a.output,ids)

if __name__=='__main__':
    main()
