"""Local OOF0 only. Reuse the existing audited split and branch checks."""
from pathlib import Path
import argparse
import numpy as np
from sklearn.metrics import f1_score
import v16_check_audited as v
from v13a_ngram_fusion import check,read
from v13a_p1_word2 import sha_file
from v13d_language_fusion import ensure_output
from v16_fourway_inference import combine,FORMULA

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    for flag,path in [('v9c','v9c_4b_full'),('pilot-dir','v8_lora_pilot'),('audit','audit.csv'),('style','style_oof.csv'),
        ('full-dir','v13a_full'),('v15d-dir','v15d_fusion'),('v15a-dir','v15a_multiwindow'),('v11c','v11c_8b_nf4_full_mb1'),
        ('v12b','v12b_4b_1024_full'),('v12c','v12c_8b_nf4_1024_full'),('out','v16_fourway_oof0')]:
        p.add_argument('--'+flag,type=Path,default=Path(path))
    a=p.parse_args();a.task='oof_0';a.check=False
    data,ctx=v.start(a)
    rows,z,c,rep,light,lengths,s,source=v.baseline(a,data,ctx)
    p0,q0=v.probabilities(z,c,s)
    v.check_baseline(a,rows,rep,light,v.ensemble([(p0,q0)]),z.argmax(1))
    xs=[];audits=[]
    for root,size,width in [(a.v11c,8,384),(a.v12b,4,1024),(a.v12c,8,1024)]:
        cfg=read(root/'manifest.json')
        check(cfg['size']==size and cfg['max_len']==width and len(cfg['training_groups'])==19200,'Wrong branch')
        if width==1024:check(read(root/'training_summary.json')['signature']==v.digest(cfg),'Incomplete training')
        _,x,audit=v.load_extra(str(root),a,ctx,rows)
        xs.append(x);audits.append(audit)
    three=combine(p0,q0,xs[0],xs[1],s)[0]
    four=combine(p0,q0,xs[0],xs[1],s,xs[2])[0]
    y=rows%3;hl=light&(y==2)
    results=[]
    for name,pred in [('V16_threeway',three),('V12C_raw',xs[2].argmax(1)),('V16_fourway',four)]:
        m=rep;ok=pred==y;old=three==y
        results.append(dict(model=name,n=int(m.sum()),macro=f1_score(y[m],pred[m],labels=[0,1,2],average='macro'),
             errors=int((m&~ok).sum()),fixed_vs_three=int((m&ok&~old).sum()),broken_vs_three=int((m&~ok&old).sum()),
             light_correct=int((hl&ok).sum()),light_n=int(hl.sum())))
        print(results[-1])
    ensure_output(a.out,dict(formula=FORMULA,source=source,extras=audits,script=sha_file(Path(__file__))))
    v.save_csv(a.out/'comparison.csv',results)
    v.save_csv(a.out/'details.csv',[dict(row=int(r),group_id=data[r//3]['group_id'],label=int(y[j]),representative=bool(rep[j]),
        light_HLT=bool(hl[j]),three=int(three[j]),four=int(four[j]),v12c=int(xs[2][j].argmax())) for j,r in enumerate(rows)])
if __name__=='__main__': main()
