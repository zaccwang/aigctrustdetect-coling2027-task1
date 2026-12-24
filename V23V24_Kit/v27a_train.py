"""V27A Llama-3.1-8B base, full OOF0, 1 planned epoch, exact V12C split."""
import argparse
from pathlib import Path
import numpy as np
import shared as sh
from v13a_ngram_fusion import read,digest,check
from v13a_p1_word2 import sha_file
from v27a_download import REPO
from v27a_engine import train
ARCH='llama_qvo_lora_mean8_16_last'
QUANT='nf4_double_quant_bfloat16'
TASK='oof_0'
DEFAULT='v27a_llama8b_nf4_full_oof0'
TOKENIZER_FILES=('tokenizer.json','tokenizer_config.json','tokenizer.model','special_tokens_map.json','added_tokens.json')

def model_identity(backbone):
    m=read(backbone/'v27a_revision.json')
    check(m['repo']==REPO and isinstance(m.get('revision'),str) and len(m['revision'])==40,'Use pinned official download')
    conf=read(backbone/'config.json')
    check((conf.get('model_type'),conf.get('num_hidden_layers'),conf.get('hidden_size'))==('llama',32,4096)
          and conf.get('vocab_size')==128256,'Unexpected Llama 3.1 8B configuration')
    weights=sorted(backbone.glob('*.safetensors'))
    check(bool(weights),'Missing safetensors')
    idx=backbone/'model.safetensors.index.json'
    if idx.is_file():
        check(set(read(idx)['weight_map'].values())=={x.name for x in weights},'Incomplete/extra weights')
    else:check(len(weights)==1 and weights[0].name=='model.safetensors','Unexpected weights shards/index')
    tokens={x.name:sha_file(x) for x in sorted(backbone.iterdir()) if x.name in TOKENIZER_FILES and x.is_file()}
    check('tokenizer.json' in tokens or 'tokenizer.model' in tokens,'Missing tokenizer')
    return dict(repo=REPO,revision=m['revision'],model_config_sha=sha_file(backbone/'config.json'),
                weight_files=[[x.name,x.stat().st_size,sha_file(x)] for x in weights],
                weight_index_sha=sha_file(idx) if idx.is_file() else None,tokenizer_files=tokens)

def split_and_refs(a):
    data,ctx,pilot,pool=sh.input_data(a)
    tr,dev,outer=sh.partition(ctx,pool,TASK,True)
    check(len(tr)==15160 and len(dev)==200 and len(outer)>0,'Wrong full split')
    refs={};refids={}
    for name,root,size in [('v12c',a.v12c,8),('v12b',a.v12b,4)]:
        old=read(root/'manifest.json');summ=read(root/'training_summary.json')
        source=sh.source_check(a,ctx,pilot,old)
        check(old['architecture']==sh.core.ARCH and old['size']==size and old['max_len']==1024
              and old['training_groups']==list(range(19200)) and summ['signature']==digest(old),'Wrong 1024 reference')
        for k,x in [('actual_train_groups',tr),('inner_dev_groups',dev),('outer_groups',outer)]:
            check(old[k]==x.tolist(),'Reference split mismatch: '+k)
        if name=='v12c':
            check(old['rank']==8 and old['lr']==1e-4 and old['epochs']==2 and old['quantization']==QUANT
                  and old['micro_batch']*old['accum']==16,'V12C recipe mismatch')
        refids['ref_'+name+'_sha']=digest(old)
        refs[name.upper()+'_1024_best']=sh.core.load_logits(root,old,sh.core.rows_for(outer))
    return data,ctx,tr,dev,outer,source,refs,refids

def setup(a):
    data,ctx,tr,dev,outer,source,refs,refids=split_and_refs(a)
    a.arm='V27A';a.size=8;a.rank=8;a.lr=1e-4;a.epochs=1;a.accum=16//a.micro_batch
    a.eval_every=250;a.patience=3;a.min_delta=.002;a.no_early_stop=True
    backbone=a.backbone or Path('../models/Llama-3.1-8B')
    check(backbone.is_dir(),'Download Llama first')
    mi=model_identity(backbone)
    cfg=dict(version=1,experiment='V27A',task=TASK,architecture=ARCH,model_type='LLAMA8B_NF4',size=8,
        model=str(backbone.resolve()),quantization=QUANT,**mi,**source,**refids,ref_v9c_sha=digest(ctx[0]),
        training_groups=list(range(19200)),actual_train_groups=tr.tolist(),inner_dev_groups=dev.tolist(),outer_groups=outer.tolist(),
        seed=sh.seed(TASK),pool_seed=2028,dev_seed=sh.core.DEV_SEED,max_len=1024,token_policy='no_special_tokens_head_tail',
        attention='sdpa',rank=8,alpha=16,lr=a.lr,epochs=1,micro_batch=a.micro_batch,accum=a.accum,
        checkpoint=not a.no_checkpoint,optimizer='adamw',weight_decay=.01,eval_every=250,
        eval_steps=sh.core.evaluation_steps(2843,1,250),save_every=a.save_every,patience=3,min_delta=.002,
        early_stop=False,minimum_epochs=1,primary_metric='inner_macro_f1',engine_sha=sha_file(Path(__file__).with_name('v27a_engine.py')),
        model_script_sha=sha_file(Path(__file__).with_name('v27a_model.py')),
        **{k:sh.core.package_version(k) for k in ('torch','transformers','bitsandbytes','accelerate')})
    print(f'V27A: 15160 train groups, 200 inner, entire fold0=3840 excluded; {len(outer)} scored groups; 1 epoch/2843 updates; MB{a.micro_batch} x{a.accum}, GC={not a.no_checkpoint}',flush=True)
    return sh.setup_namespace(a,data,ctx,cfg,tr,dev,outer,refs,backbone)

def main():
    p=argparse.ArgumentParser(description=__doc__);sh.arguments(p);p.set_defaults(micro_batch=1)
    p.add_argument('--v12b',type=Path,default=Path('v12b_4b_1024_full'))
    p.add_argument('--no-checkpoint',action='store_true',help='Disable activation GC, not resume saves')
    a=p.parse_args();a.output=a.output or Path(DEFAULT)
    check(a.output.resolve() not in {a.v12b.resolve(),Path.cwd().resolve()},'Separate output required')
    s=setup(a);sh.execute(a,s,train)
if __name__=='__main__':main()
