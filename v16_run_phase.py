"""Serial execution. Use from the project directory. Never uploads a submission."""
import argparse,sys,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('phase',choices=['p1','p2'])
p.add_argument('--test',type=Path)
p.add_argument('--batch',type=int,choices=[1,2,4],default=2)
p.add_argument('--plan',action='store_true')
p.add_argument('--three-only',action='store_true',help='Only generate P2 three-way baseline')
a=p.parse_args()
phase=a.phase
test=a.test or Path('test'+phase+'.json')
if phase=='p1' and a.three_only:p.error('P1 reuses existing three-way caches')
if not a.plan and not test.is_file():p.error('Missing '+str(test))
def run(script,*args):
    cmd=[sys.executable,'-u',script,*map(str,args)]
    print(subprocess.list2cmdline(cmd),flush=True)
    if not a.plan:subprocess.run(cmd,check=True)
opts=[]
three='test_v16_threeway'
if phase=='p2':
    three='p2_v16_threeway'
    opts=['--base-pred','test_v15d_p2_audited','--test-v15a','test_v15a_p2_audited','--ngram-cache','v15d_p2_audited_ngram','--v11c-pred','p2_v11c_oof0','--v12b-pred','p2_v12b_oof0']
    run('v15d_p2.py','train.json','--test',test,'--stage','gpu','--batch',4)
    run('v15d_p2.py','train.json','--test',test,'--stage','cpu')
    run('v12c_inference.py',test,'--v11c','--output','p2_v11c_oof0','--batch',a.batch)
    run('v12b_phase_inference.py',test,'--checkpoints','v12b_4b_1024_full','--output','p2_v12b_oof0','--folds','0','--batch',2)
    run('v16_threeway_inference.py','train.json',test,*opts,'--out',three)
    opts+=['--v12c-pred','p2_v12c_oof0','--out','p2_v16_fourway']
if not a.three_only:
    pred='p2_v12c_oof0' if phase=='p2' else 'test_v12c_oof0'
    run('v12c_inference.py',test,'--output',pred,'--batch',a.batch,'--smoke')
    run('v12c_inference.py',test,'--output',pred,'--batch',a.batch)
    run('v16_fourway_inference.py','train.json',test,*opts,'--threeway',three)
