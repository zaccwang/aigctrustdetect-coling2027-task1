"""Download PINNED official Meta Llama-3.1-8B Base, using your authenticated HF access."""
import argparse
from pathlib import Path
from v13a_ngram_fusion import read,check
from v13a_p1_word2 import json_save
REPO='meta-llama/Llama-3.1-8B'
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('../models/Llama-3.1-8B'));p.add_argument('--revision');a=p.parse_args()
    from huggingface_hub import HfApi,snapshot_download
    api=HfApi();a.output.mkdir(parents=True,exist_ok=True);pin=a.output/'v27a_revision.json'
    if pin.exists():
        m=read(pin);check(m['repo']==REPO and (not a.revision or a.revision==m['revision']),'Revision mismatch')
    else:
        check(not any(a.output.iterdir()),'Use empty model folder or existing pinned folder')
        info=api.model_info(REPO,revision=a.revision);m=dict(repo=REPO,revision=info.sha)
        json_save(pin,m)
    rev=m['revision'];files=api.list_repo_files(REPO,revision=rev)
    weights=[x for x in files if '/' not in x and x.endswith('.safetensors')]
    check(bool(weights),'No official safetensors')
    keep=weights+[x for x in files if '/' not in x and (x.endswith(('.json','.model','.txt')))]
    print('Pinned revision',rev,'; downloading official model files',flush=True)
    snapshot_download(REPO,revision=rev,local_dir=str(a.output),allow_patterns=keep)
    check(all((a.output/x).is_file() for x in keep),'Incomplete snapshot')
    print('Ready:',a.output.resolve(),flush=True)
if __name__=='__main__':main()
