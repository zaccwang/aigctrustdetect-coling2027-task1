"""V15A: frozen V9C adapter multi-window inference, no fitting.

Place beside lora_pilot.py, its existing project dependencies,
v13a_ngram_fusion.py and v13a_p1_word2.py.

  python -u v15a_multiwindow_inference.py train.json --check
  python -u v15a_multiwindow_inference.py train.json --smoke
  python -u v15a_multiwindow_inference.py train.json
  python -u v15a_multiwindow_inference.py train.json --tasks all
  python -u v15a_multiwindow_inference.py train.json --test testp1.json --smoke
  python -u v15a_multiwindow_inference.py train.json --test testp1.json

V9C = original head-tail. A = contiguous head. B = mean unique H/M/T.
C (primary, locked) = 0.5 V9C + 0.5 B, in raw logit space.
Short documents retain original logits exactly. P1 averages T=2 fold
probabilities, as in V9C. A/B are diagnostic, not tuned submission arms.
Independent single-document inference, no test-derived features or fitting.
"""
import argparse
import importlib.metadata
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from v13a_ngram_fusion import context, split, read, digest, check, FIELDS
from v13a_p1_word2 import sha_file, json_save, npz_save, softmax_t2, load_test_cache

VERSION = 1
PRIMARY = "C_blend"
ARCH = "qvo_lora_mean9_18_last"
DEFAULT_TASKS = ["oof_0", "lolo_de", "lolo_zh", "lolo_ar"]
MODES = ("V9C", "A_head", "B_mean", PRIMARY)
REPLAY_TOL = .15
C_WEIGHT = .5
FOLDS = tuple(range(5))


def window_starts(n, width):
    if n <= width:
        return (0, 0, 0)
    end = n - width
    return (0, end // 2, end)


def coverage(n, width):
    """Union of contiguous windows, not sum of overlapping lengths."""
    if n <= width:
        return n
    starts = sorted(set(window_starts(n, width)))
    return width + sum(min(width, b-a) for a,b in zip(starts,starts[1:]))


def plan_windows(tokens, width):
    # One GPU forward per distinct contiguous window of a long text.
    seqs, index = [], np.full((len(tokens), 3), -1, dtype=np.int64)
    unique = np.zeros(index.shape, dtype=bool)
    for i, ids in enumerate(tokens):
        if len(ids) <= width:
            unique[i,0] = True
            continue
        seen = {}
        for j, st in enumerate(window_starts(len(ids), width)):
            if st not in seen:
                seen[st] = len(seqs)
                seqs.append(ids[st:st+width])
                unique[i,j] = True
            index[i,j] = seen[st]
    return seqs,index,unique


def combine(base,windows,unique,lengths,width):
    check(base.shape==(len(lengths),3) and windows.shape==(len(lengths),3,3),
          "Invalid logits shape")
    check(unique.shape==(len(lengths),3) and unique[:,0].all(),"Invalid window mask")
    check(np.isfinite(base).all() and np.isfinite(windows).all(),"Nonfinite logits")
    short=lengths<=width
    check(np.array_equal(windows[short], np.repeat(base[short,None,:],3,axis=1)),
          "Short-text invariant failed")
    b=(windows.astype(np.float64)*unique[:,:,None]).sum(1)/unique.sum(1)[:,None]
    c=(1-C_WEIGHT)*base.astype(np.float64)+C_WEIGHT*b
    b[short]=base[short]
    c[short]=base[short]
    return {"V9C":base,"A_head":windows[:,0],"B_mean":b,PRIMARY:c}


def infer_windows(tokens,base,width,predict):
    seqs,index,unique=plan_windows(tokens,width)
    lengths=np.asarray([len(t) for t in tokens],dtype=np.int64)
    long=lengths>width
    windows=np.repeat(base[:,None,:],3,axis=1).astype(np.float32)
    if seqs:
        z=predict(seqs)
        check(z.shape==(len(seqs),3),"Invalid window predictions")
        windows[long]=z[index[long]]
    return windows,unique,lengths


def task_list(a):
    found=[]
    for p in a.v9c.glob("task_*.pt"):
        name=p.stem.removeprefix("task_")
        if re.fullmatch(r"(?:oof_[0-4]|lolo_[a-z]{2,3})",name) and p.with_suffix(".npz").is_file():
            found.append(name)
    found=sorted(set(found),key=lambda x:(not x.startswith("oof_"),x))
    check(bool(found),"No completed V9C checkpoint/NPZ pairs")
    if a.test:
        names=[f"oof_{k}" for k in FOLDS]
    elif a.tasks==["all"]:
        names=found
    else:
        names=a.tasks
    check(len(set(names))==len(names) and set(names)<=set(found),
          f"Missing or duplicate tasks. Requested={names}; available={found}")
    return names


def text_rows(data,rows):
    return [data[int(i)//3][FIELDS[int(i)%3]] for i in rows]


def prepare(a,data,ctx,names):
    cfg=ctx[0]
    check(cfg.get("architecture")==ARCH and int(cfg.get("max_len",0))==384,
          "Expected original V9C 384-token mean9/18/last architecture")
    check("4b" in str(cfg.get("model","")).lower() and not cfg.get("quantization"),
          "Expected BF16 4B V9C, not an 8B/NF4 checkpoint")
    items={}
    for name in names:
        _,va,z,rep,light=split(a,ctx,name,len(data))
        rows=(va[:,None]*3+np.arange(3)).ravel()
        p=a.v9c/f"task_{name}.pt"
        items[name]=dict(rows=rows,base=z.astype(np.float32),rep=rep,light=light,
                         ck=p,ck_sha=sha_file(p),ref_sha=sha_file(p.with_suffix(".npz")))
    return items


def runtime_versions():
    res={}
    for key in ("torch","transformers"):
        try: res[key]=importlib.metadata.version(key)
        except importlib.metadata.PackageNotFoundError: res[key]="not_installed"
    return res


def cache_context(a,ctx,records):
    return dict(version=VERSION,mode="test" if a.test else "validation",
                train_sha=sha_file(a.train),test_sha=sha_file(a.test) if a.test else None,
                audit_sha=sha_file(a.audit),style_sha=sha_file(a.style),
                v9c_manifest_sha=digest(ctx[0]),model=str(a.backbone or ctx[0]["model"]),
                batch=a.batch,dtype="cuda_bf16",width=int(ctx[0]["max_len"]),
                runtime=runtime_versions(),primary=PRIMARY,c_weight=C_WEIGHT,
                temperature=2.0,short_text_rule="exact_original",
                baseline="fresh" if a.fresh_baseline else "historical")


def ensure_manifest(out,meta):
    out.mkdir(parents=True,exist_ok=True)
    p=out/"manifest.json"
    if p.exists():
        check(read(p)==meta,"V15A config changed; use another --output folder")
    else:
        check(not list(out.glob("task_*.npz")),"Existing V15A caches without manifest")
        json_save(p,meta)


def array_sha(arr):
    return __import__("hashlib").sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def signature(meta,item,base):
    return digest(dict(meta=meta,checkpoint_sha=item["ck_sha"],ref_sha=item["ref_sha"],
                       base_sha=array_sha(base) if base is not None else None))


def load_result(path,sig,expected_rows,expected_base,width):
    with np.load(path,allow_pickle=False) as d:
        check(str(d["signature"])==sig and np.array_equal(d["rows"],expected_rows),
              f"Cache provenance mismatch: {path}")
        result={k:d[k] for k in ("base","windows","unique","lengths","replay_error")}
    check(result["lengths"].shape==expected_rows.shape and (result["lengths"]>=0).all(),
          "Invalid cached lengths")
    if expected_base is not None:
        check(np.array_equal(result["base"],expected_base),"Original logits changed")
    check(float(result["replay_error"])<=REPLAY_TOL,"Cached replay error too large")
    combine(result["base"],result["windows"],result["unique"],result["lengths"],width)
    return result


def make_gpu(a,cfg):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from lora_pilot import make_model,make_batch,head_tail
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    torch.set_float32_matmul_precision("high")
    free,total=torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)}; free={free/2**30:.2f}/{total/2**30:.2f} GiB",flush=True)
    model_name=str(a.backbone or cfg["model"])
    tok=AutoTokenizer.from_pretrained(model_name,local_files_only=True)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    check(pad is not None,"Missing tokenizer pad/eos token")
    backbone=AutoModel.from_pretrained(model_name,torch_dtype=torch.bfloat16,local_files_only=True)
    model,modules=make_model(torch,backbone,SimpleNamespace(rank=int(cfg["rank"]),no_checkpoint=True))
    check(modules==108,"Incorrect 4B projection count")
    model=model.to("cuda").eval()
    expected={n for n,p in model.named_parameters() if p.requires_grad}
    device=torch.device("cuda")
    width=int(cfg["max_len"])

    def tokenize(texts):
        result=[]
        for i in range(0,len(texts),128):
            chunk=tok(texts[i:i+128],add_special_tokens=False,truncation=False,verbose=False)["input_ids"]
            result.extend(chunk)
        return result

    def predict(seqs,batch=None,report=False):
        batch=a.batch if batch is None else batch
        result=np.empty((len(seqs),3),dtype=np.float32)
        t=time.perf_counter()
        with torch.inference_mode(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            for i in range(0,len(seqs),batch):
                j=min(i+batch,len(seqs))
                x,m=make_batch(torch,seqs,np.arange(i,j),pad,device)
                result[i:j]=model(x,m).float().cpu().numpy()
                if report and (i==0 or j==len(seqs) or i//batch%100==0):
                    print(f"  {j}/{len(seqs)} unique windows; {j/max(.001,time.perf_counter()-t):.1f}/s",flush=True)
        check(np.isfinite(result).all(),"Nonfinite inference output")
        return result

    def load(name,item,data):
        blob=torch.load(item["ck"],map_location="cpu",weights_only=True)
        check(blob.get("task")==name and blob.get("config")==cfg,"Checkpoint task/config mismatch")
        state=blob["state"]
        check(set(state)==expected,"Adapter parameter keys differ")
        mismatch=model.load_state_dict(state,strict=False)
        check(not mismatch.unexpected_keys and not (set(mismatch.missing_keys)&expected),
              "Incomplete adapter load")
        del blob,state
        rb=2*int(cfg["micro_batch"])
        check(1<=rb<=128,"Invalid baseline replay batch")
        n=min(rb,len(item["rows"]))
        seqs=tokenize(text_rows(data,item["rows"][:n]))
        z=predict([head_tail(x,width) for x in seqs],batch=rb)
        ref=item["base"][:n]
        err=float(np.max(np.abs(z-ref)))
        print(f"{name}: replay max_abs_diff={err:.6f}",flush=True)
        check(err<=REPLAY_TOL,"Original checkpoint replay mismatch; verify model path/software")
        return err

    return SimpleNamespace(torch=torch,tokenize=tokenize,predict=predict,load=load,
                           original=lambda tokens:predict([head_tail(x,width) for x in tokens]),
                           windows=lambda tokens,base:infer_windows(tokens,base,width,
                                        lambda seqs:predict(seqs,report=True)))


def score_rows(name,rows,rep,light,lengths,preds,width):
    y=rows%3
    p0=preds["V9C"].argmax(1)
    out=[]
    subsets={"all":np.ones(len(y),bool),"short":lengths<=width,"long":lengths>width,
             "385_768":(lengths>width)&(lengths<=768),
             "769_1024":(lengths>768)&(lengths<=1024),"1025_plus":lengths>1024}
    for subset,sel in subsets.items():
        m=rep&sel
        if not m.any(): continue
        f0=f1_score(y[m],p0[m],labels=[0,1,2],average="macro",zero_division=0)
        hl=light&sel&(y==2)
        for mode,z in preds.items():
            p=z.argmax(1)
            f=f1_score(y[m],p[m],labels=[0,1,2],average=None,zero_division=0)
            out.append(dict(task=name,subset=subset,model=mode,n=int(m.sum()),macro=float(f.mean()),
                            delta=float(f.mean()-f0),HWT=f[0],LGT=f[1],HLT=f[2],
                            fixed=int((m&(p0!=y)&(p==y)).sum()),
                            broken=int((m&(p0==y)&(p!=y)).sum()),
                            changed=int((m&(p!=p0)).sum()),
                            HWT_to_HLT=int((m&(y==0)&(p==2)).sum()),
                            HLT_to_HWT=int((m&(y==2)&(p==0)).sum()),
                            light_n=int(hl.sum()),light_recall=float((p[hl]==2).mean()) if hl.any() else np.nan))
    return out


def save_csv(out,name,rows):
    p=out/name
    tmp=p.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(p)


def report(out,done,items,width):
    allrows=[]; cover=[]
    def block(name,ns):
        rr=np.concatenate([items[n]["rows"] for n in ns])
        rep=np.concatenate([items[n]["rep"] for n in ns])
        light=np.concatenate([items[n]["light"] for n in ns])
        le=np.concatenate([done[n]["lengths"] for n in ns])
        check(len(set(rr.tolist()))==len(rr),"Duplicate rows in pooled holdout")
        pp={}
        for n in ns:
            z=done[n]
            for m,p in combine(z["base"],z["windows"],z["unique"],z["lengths"],width).items():
                pp.setdefault(m,[]).append(p)
        pp={m:np.concatenate(v) for m,v in pp.items()}
        allrows.extend(score_rows(name,rr,rep,light,le,pp,width))
        length=le[rep]
        cov=np.asarray([coverage(int(x),width) for x in length])
        orig=np.minimum(length,width)
        cover.append(dict(task=name,n=len(length),long_n=int((length>width).sum()),
                          total_tokens=int(length.sum()),original_tokens=int(orig.sum()),
                          window_union_tokens=int(cov.sum()),
                          original_coverage=orig.sum()/max(1,length.sum()),
                          multiwindow_coverage=cov.sum()/max(1,length.sum())))
    for n in done: block(n,[n])
    for typ in ("oof","lolo"):
        ns=[n for n in done if n.startswith(typ+"_")]
        if len(ns)>1: block(typ+"_pooled_"+"+".join(n.split("_")[1] for n in ns),ns)
    save_csv(out,"multiwindow_details.csv",allrows)
    scores=[r for r in allrows if r["subset"]=="all"]
    save_csv(out,"multiwindow_scores.csv",scores)
    save_csv(out,"window_coverage.csv",cover)
    print(pd.DataFrame(scores)[["task","model","n","macro","delta","fixed","broken"]].to_string(index=False),flush=True)


def submit(out,records,done,width):
    ns=sorted(done)
    tag="-".join(n.split("_")[1] for n in ns)
    p0=[]; pc=[]
    for n in ns:
        z=done[n]
        variants=combine(z["base"],z["windows"],z["unique"],z["lengths"],width)
        p0.append(softmax_t2(variants["V9C"]))
        pc.append(softmax_t2(variants[PRIMARY]))
    base=np.mean(p0,axis=0); chosen=np.mean(pc,axis=0)
    ids=[r["id"] for r in records]
    # Candidate names retain exact fold count; partial is never called full.
    name=f"prediction_v15a_C_ensemble_{tag}.json"
    json_save(out/name,[dict(id=i,label=int(y)) for i,y in zip(ids,chosen.argmax(1))])
    npz_save(out/f"ensemble_{tag}.npz",base_prob=base,prob=chosen)
    json_save(out/f"ensemble_{tag}_manifest.json",dict(folds=[int(n.split("_")[1]) for n in ns],
               n=len(ids),primary=PRIMARY,temperature=2.0,base_argmax_changes=int((base.argmax(1)!=chosen.argmax(1)).sum()),
               prediction_file=name))
    print("Saved",out/name,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("--v9c",type=Path,default=Path("v9c_4b_full"))
    p.add_argument("--pilot-dir",type=Path,default=Path("v8_lora_pilot"))
    p.add_argument("--audit",type=Path,default=Path("audit.csv"))
    p.add_argument("--style",type=Path,default=Path("style_oof.csv"))
    p.add_argument("--backbone",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--tasks",nargs="+",default=DEFAULT_TASKS)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--test",type=Path)
    p.add_argument("--test-cache",type=Path,default=Path("test_v9c"))
    p.add_argument("--fresh-baseline",action="store_true",help="For a new test set without cached V9C logits")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--smoke",action="store_true")
    g.add_argument("--check",action="store_true")
    g.add_argument("--report-only",action="store_true")
    a=p.parse_args()
    a.standalone=False
    check(a.batch>0,"Positive --batch required")
    check(not a.fresh_baseline or a.test is not None,"--fresh-baseline requires --test")
    check(not a.test or a.tasks==DEFAULT_TASKS,"Test inference always uses OOF 0-4")
    check(not a.report_only or a.test is None,"--report-only applies to validation")
    a.output=a.output or Path("test_v15a" if a.test else "v15a_multiwindow")
    check(a.output.resolve() not in {x.resolve() for x in (a.v9c,a.pilot_dir,a.test_cache)},
          "Use a separate V15A output directory")
    t0=time.perf_counter()
    data=read(a.train)
    ctx=context(a,data)
    cfg=ctx[0]; width=int(cfg["max_len"])
    names=task_list(a)
    items=prepare(a,data,ctx,names)
    records=None; bases={}
    if a.test:
        records=read(a.test)
        check(isinstance(records,list) and bool(records) and
              all(isinstance(r,dict) and isinstance(r.get("id"),(int,str)) and isinstance(r.get("text"),str)
                  for r in records),"Expected test array with id/text")
        check(len({r["id"] for r in records})==len(records),"Duplicate test ID")
        if not a.fresh_baseline:
            _,z,_=load_test_cache(a,ctx,records)
            bases={f"oof_{k}":v.astype(np.float32) for k,v in z.items()}
    meta=cache_context(a,ctx,records)
    print("Selected tasks:",names,flush=True)
    if a.check:
        print("Check passed: split rows, manifests, checkpoint pairs and test caches (if applicable). No GPU load.",flush=True)
        return
    if not a.smoke: ensure_manifest(a.output,meta)
    gpu=None; done={}; test_tokens=None
    for name in (names[:1] if a.smoke else names):
        item=items[name]
        expected_rows=np.arange(len(records)) if a.test else item["rows"]
        expected_base=bases.get(name) if a.test else item["base"]
        sig=signature(dict(meta,task=name),item,expected_base)
        cache=a.output/f"task_{name}.npz"
        if cache.is_file() and not a.smoke:
            done[name]=load_result(cache,sig,expected_rows,expected_base,width)
            print("Reuse",cache,flush=True)
            continue
        check(not a.report_only,f"Missing cached task {name}; run inference first")
        if gpu is None: gpu=make_gpu(a,cfg)
        err=gpu.load(name,item,data)
        gpu.torch.cuda.reset_peak_memory_stats()
        texts=[r["text"] for r in records] if a.test else text_rows(data,expected_rows)
        n=min(16,len(texts)) if a.smoke else len(texts)
        if a.test:
            if test_tokens is None: test_tokens=gpu.tokenize(texts[:n])
            tokens=test_tokens
        else:
            # Smoke uses longest validation texts, ensuring long-window execution.
            tokens=gpu.tokenize(texts)
        if a.smoke and not a.test:
            take=sorted(range(len(tokens)),key=lambda i:len(tokens[i]),reverse=True)[:n]
            tokens=[tokens[i] for i in take]
            base=expected_base[take]
        elif expected_base is None:
            base=gpu.original(tokens)
        else:
            base=expected_base[:n]
        windows,unique,lengths=gpu.windows(tokens,base)
        result=dict(base=base,windows=windows,unique=unique,lengths=lengths,replay_error=np.asarray(err))
        combine(base,windows,unique,lengths,width)
        print(f"{name}: texts={n}, long={int((lengths>width).sum())}, "
              f"peak_gpu={gpu.torch.cuda.max_memory_allocated()/2**30:.2f} GiB",flush=True)
        if a.smoke:
            print("Smoke passed. No cache or prediction saved.",flush=True)
            return
        npz_save(cache,signature=sig,rows=expected_rows,**result)
        done[name]=result
        print("Saved",cache,flush=True)
        if a.test: submit(a.output,records,done,width)
        else: report(a.output,done,items,width)
    if a.test: submit(a.output,records,done,width)
    else: report(a.output,done,items,width)
    print(f"Elapsed seconds: {time.perf_counter()-t0:.1f}",flush=True)


if __name__=="__main__":
    main()
