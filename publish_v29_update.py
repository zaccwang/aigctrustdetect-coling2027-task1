"""Stage only V29 source/docs/report in the existing public-repo checkout.
No Git commit, push, dataset copying, or model modification.
Run from COLING2027-V1 with --bundle pointing at extracted add-on.
"""
import argparse, hashlib, shutil, sys
from pathlib import Path
sys.path.append(str(Path.cwd()))
from v29_delivery import SOURCES, REPORT_SHA

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle',type=Path,default=Path('V29_Final_Delivery'))
    ap.add_argument('--repo',type=Path,default=Path('../aigctrustdetect-coling2027-task1'))
    a=ap.parse_args()
    project=Path.cwd()
    if not (a.repo/'.git').is_dir():raise ValueError('Expected existing Git checkout')
    if a.repo.resolve()==project.resolve():raise ValueError('Repository must be separate from project')
    for name in SOURCES:
        src=a.bundle/name
        local=project/name
        if local.exists() and sha(local)!=sha(src):
            raise ValueError('Local source differs from release: '+name+'; do not overwrite or bypass historical checks')
    pdf=a.bundle/'technical_report_v29.pdf'
    if sha(pdf)!=REPORT_SHA:raise ValueError('Report PDF differs')
    localpdf=project/'technical_report_v29.pdf'
    if localpdf.exists() and sha(localpdf)!=REPORT_SHA:raise ValueError('Local report differs')
    for name in SOURCES:
        src=a.bundle/name
        for dst in (project/name,a.repo/name):
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists() or sha(dst)!=sha(src):shutil.copyfile(src,dst)
    shutil.copyfile(pdf,localpdf)
    target=a.repo/'technical_report.pdf'
    shutil.copyfile(pdf,target)
    readme=a.repo/'README.md'
    md=readme.read_text(encoding='utf-8-sig')
    link='[V29AB final refit reproduction](README_V29.md)'
    if link not in md:readme.write_text('# V29AB final refit candidate (December 25, 2026)\n\n'+link+' — fixed-step full-pool refits, no measured P2 score. Historical V27A instructions follow.\n\n'+md,encoding='utf-8',newline='\n')
    # Preserve historical inventory; refresh only changed/new file entries.
    manifest=a.repo/'SOURCES.sha256'
    entries={}
    if manifest.exists():
        for line in manifest.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                h,n=line.split('  ',1);entries[n]=h
    for name in [*SOURCES,'README.md','technical_report.pdf','publish_v29_update.py','README_V29_DELIVERY.md']:
        if name in ('publish_v29_update.py','README_V29_DELIVERY.md'):
            shutil.copyfile(a.bundle/name,a.repo/name)
        entries['./'+name]=sha(a.repo/name)
    manifest.write_text(''.join(f'{h}  {n}\n' for n,h in sorted(entries.items())),encoding='ascii',newline='\n')
    print('V29 sources and identical report staged in project and repository; no commit/push made.')
if __name__=='__main__':main()
