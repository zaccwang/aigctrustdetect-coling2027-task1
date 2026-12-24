"""V7 pilot: local Qwen3 hidden-state patches, with optional aligned supervision.
All paired edit masks are used ONLY to train on official training groups. Validation
scores use only independently extracted text patches. Existing V6 scores are frozen.
Commands: extract, evaluate, run (both). Extraction is resumable by group chunk.
"""
import argparse
import difflib
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")
LAYERS = (9, 15)
DIM = 1024
PATCH = 96
STRIDE = 64
MAX_PATCHES = 16
VERSION = 1
SEED = 2027
WEIGHTS = (0.5, 1., 2., 4.)


def patch_spans(n):
    if n <= 0:
        return [(0, 0)]
    if n <= PATCH:
        return [(0, n)]
    starts = list(range(0, n - PATCH + 1, STRIDE))
    if starts[-1] != n - PATCH:
        starts.append(n - PATCH)
    if len(starts) > MAX_PATCHES:
        ii = np.linspace(0, len(starts)-1, MAX_PATCHES).round().astype(int)
        starts = [starts[i] for i in ii]
    return [(i, i + PATCH) for i in starts]


def edited_tokens(human, refined):
    """Mark HLT changed tokens; deletion boundaries mark adjacent surviving tokens.
    Highly atypical very long texts are omitted from aligned positives, not inference.
    """
    mask = np.zeros(len(refined), dtype=bool)
    if max(len(human), len(refined)) > 8192:
        return None
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, human, refined, autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            mask[j1:j2] = True
        elif tag == "delete":
            mask[max(0, j1-1):min(len(refined), j1+1)] = True
    return mask


def select_groups(a, pilot, seed):
    if not 1 <= pilot <= len(a):
        raise ValueError("Invalid pilot group count")
    rng = np.random.default_rng(seed)
    representative = np.sort(rng.choice(len(a), size=pilot, replace=False))
    light = np.flatnonzero(a.edit_R.to_numpy() <= .05)
    selected = np.union1d(representative, light)
    return selected, representative, light


def get_context(args):
    # V3.2 checks the SHA256 and the alignment of train.json, audit.csv and the OOF rows.
    from window_fusion import read_splits
    d, a, y, lengths, res, prog = read_splits(args.src, args.train)
    selected, representative, light = select_groups(a, args.pilot, args.seed)
    if not np.array_equal(np.asarray(y), np.tile([0, 1, 2], len(a))):
        raise ValueError("Unexpected label order")
    cfg = json.loads((args.src / "fusion" / "fusion_candidate.json").read_text(encoding="utf8"))
    model = args.model or cfg["model"]
    manifest = dict(version=VERSION, train_sha256=prog["sha256"], model=model,
                    layers=list(LAYERS), patch=PATCH, stride=STRIDE, max_patches=MAX_PATCHES,
                    dtype="bfloat16", seed=args.seed, pilot=args.pilot,
                    group_chunk=args.group_chunk, selected=selected.tolist())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != manifest:
            raise ValueError("Patch cache configuration changed; choose a new --out directory")
    else:
        if list(args.out.glob("chunk_*.npz")):
            raise ValueError("Missing patch manifest for existing cache")
        if args.command == "evaluate":
            raise ValueError("No extraction manifest. Run extract first.")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf8")
        tmp.replace(path)
    return d, a, np.asarray(y), lengths, res, cfg, selected, representative, light, model


def encode_patches(torch, mdl, tok, jobs, batch):
    result = np.empty((len(jobs), len(LAYERS)*DIM), dtype=np.float16)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer has neither pad nor eos token")
    for start in range(0, len(jobs), batch):
        items = jobs[start:start+batch]
        # For truly empty texts, feed a single special token to avoid all-masked rows.
        tokens = [t if len(t) else [pad] for t in items]
        width = max(map(len, tokens))
        ids = torch.full((len(items), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(tokens):
            ids[i, :len(seq)] = torch.as_tensor(seq, dtype=torch.long)
            mask[i, :len(seq)] = 1
        ids, mask = ids.cuda(), mask.cuda()
        with torch.inference_mode():
            out = mdl(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                      use_cache=False, return_dict=True)
            pieces = []
            for layer in LAYERS:
                h = out.hidden_states[layer]
                if h.shape[-1] != DIM:
                    raise ValueError(f"Unexpected model hidden size {h.shape[-1]}")
                # Mean-pool valid tokens only and L2-normalize per layer.
                z = (h.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                pieces.append(torch.nn.functional.normalize(z, dim=1))
            arr = torch.cat(pieces, dim=1).cpu().numpy()
            if not np.isfinite(arr).all():
                raise ValueError("Nonfinite patch embedding")
            result[start:start+len(items)] = arr.astype(np.float16)
            del out, pieces, h, z
    return result


def validate_chunk(path, group_ids):
    with np.load(path, allow_pickle=False) as q:
        x, docs, changed = q["x"], q["doc"], q["changed"]
    if (x.ndim != 2 or x.shape[1] != len(LAYERS)*DIM or
        docs.shape != (len(x),) or changed.shape != (len(x),) or
        not np.isfinite(x).all() or not np.isfinite(changed).all()):
        raise ValueError(f"Invalid patch cache {path}")
    expected = (np.asarray(group_ids)[:, None]*3+np.arange(3)).reshape(-1)
    if not np.array_equal(np.unique(docs), expected):
        raise ValueError(f"Wrong document rows in {path}")
    if np.max(np.unique(docs, return_counts=True)[1]) > MAX_PATCHES:
        raise ValueError(f"Too many patches in {path}")
    if np.any((changed < -1.) | (changed > 1.)):
        raise ValueError(f"Invalid changed scores in {path}")
    return x, docs, changed


def chunks(args, selected):
    for i,start in enumerate(range(0,len(selected),args.group_chunk)):
        yield args.out / f"chunk_{i:04d}.npz", selected[start:start+args.group_chunk]


def extract(args, ctx):
    import torch
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate your GPU PyTorch environment")
    _, _, _, _, _, _, selected, _, _, model = ctx
    pending = [(path, gids) for path,gids in chunks(args,selected) if not path.exists()]
    if not pending:
        print("All extraction chunks already exist; evaluation will validate them.", flush=True)
        return
    print("GPU:", torch.cuda.get_device_name(0), "model:", model, flush=True)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    mdl = AutoModel.from_pretrained(model, torch_dtype=torch.bfloat16,
                                    local_files_only=True).eval().cuda()
    if mdl.config.hidden_size != DIM or mdl.config.num_hidden_layers < max(LAYERS):
        raise ValueError("Expected Qwen3-Embedding-0.6B or compatible architecture")
    rows = json.loads(args.train.read_text(encoding="utf-8-sig"))
    done = sum(len(g) for p,g in chunks(args,selected) if p.exists())
    for path, gids in pending:
        jobs, docs, changed = [], [], []
        for g in gids:
            row = rows[int(g)]
            ts = tok([row[k] for k in FIELDS], add_special_tokens=False,
                     truncation=False, verbose=False)["input_ids"]
            edit = edited_tokens(ts[0], ts[2])
            for c,ids in enumerate(ts):
                for l,r in patch_spans(len(ids)):
                    jobs.append(ids[l:r])
                    docs.append(3*int(g)+c)
                    changed.append(float(edit[l:r].mean()) if c == 2 and edit is not None and r > l else -1.)
        x = encode_patches(torch, mdl, tok, jobs, args.batch)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez(f, x=x, doc=np.asarray(docs,dtype=np.int32),
                     changed=np.asarray(changed,dtype=np.float32))
        temp.replace(path)
        done += len(gids)
        print(f"{done}/{len(selected)} groups, {len(jobs)} patches in {path.name}", flush=True)
    del mdl, tok, rows
    torch.cuda.empty_cache()


def patch_weights(docs, use, labels):
    # Weight each training document equally within each class, then balance classes.
    ids = docs[use]
    classes = labels[use]
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weight = 1. / counts[inv]
    for c in (0,2):
        z = classes == c
        if not z.any():
            raise ValueError("No positive or negative aligned patches in fold")
        weight[z] /= weight[z].sum()
    return weight * (len(np.unique(ids))/2.)


def aggregate(values, docs, ndoc, mode):
    result = np.full(ndoc,np.nan)
    # Cache order is sorted by document; use split boundaries rather than per-doc scans.
    if len(docs) == 0:
        return result
    boundaries = np.r_[0,np.flatnonzero(docs[1:]!=docs[:-1])+1,len(docs)]
    for start,end in zip(boundaries[:-1],boundaries[1:]):
        z = values[start:end]
        if mode == "mean":
            score = z.mean()
        elif mode == "top25":
            k = max(1,math.ceil(len(z)/4))
            score = np.partition(z,len(z)-k)[-k:].mean()
        elif mode == "max":
            score = z.max()
        else:
            raise ValueError(mode)
        result[docs[start]] = score
    return result


def frozen_base(args, ctx):
    from window_fusion import logits
    from mlp_specialist import fixed_base, load_v5, route
    d,a,y,lengths,res,cfg,_,_,_,_ = ctx
    table = pd.read_csv(args.v6 / "mlp_scores.csv")
    out = {}
    for split in ("oof","lolo"):
        s,r = res[split]
        base = logits(s,r,lengths,cfg["blend"],float(cfg["gamma"]),float(cfg["hlt_bias"]))
        labels,margin,gate = fixed_base(base)
        if abs(f1_score(y,labels,average="macro") - cfg[split]) > 1e-8:
            raise ValueError("V3.3 reference mismatch")
        v5 = load_v5(args,split,len(y))
        with np.load(args.v6 / f"mlp_{split}.npz",allow_pickle=False) as q:
            j = list(q["variants"]).index("binary")
            v6 = v5 + 2.*q["scores"][j]
        if v6.shape != (len(y),) or not np.isfinite(v6).all():
            raise ValueError("Bad V6 OOF scores")
        pred = route(labels,margin,gate,v6)
        expected = table[(table.split==split)&(table.variant=="binary")&
                         (table.base=="v5")&(table.weight==2.)]
        if len(expected)!=1 or abs(f1_score(y,pred,average="macro")-expected.macro.iloc[0])>1e-8:
            raise ValueError("V6 reference mismatch")
        out[split]=(labels,margin,gate,v6,pred)
    return out


def evaluate(args, ctx):
    d,a,y,_,_,_,selected,representative,light,_=ctx
    base = frozen_base(args,ctx)
    xs, ds, cs = [], [], []
    for path,gids in chunks(args,selected):
        if not path.exists():
            raise ValueError(f"Incomplete extraction: {path}")
        x,docs,changed=validate_chunk(path,gids)
        xs.append(x); ds.append(docs); cs.append(changed)
    x=np.concatenate(xs).astype(np.float32); del xs
    docs=np.concatenate(ds); changed=np.concatenate(cs)
    if not np.all(docs[1:]>=docs[:-1]):
        raise ValueError("Unsorted cache rows")
    # Renormalize layers after float16 storage.
    for j in range(len(LAYERS)):
        block=x[:,j*DIM:(j+1)*DIM]
        block/=np.maximum(np.linalg.norm(block,axis=1,keepdims=True),1e-12)
    labels=docs%3
    group=docs//3
    groupsplits={"oof":d.fold.to_numpy()[::3],"lolo":a.language.to_numpy()}
    selected_docs=(selected[:,None]*3+np.arange(3)).reshape(-1)
    extra_docs=(representative[:,None]*3+np.arange(3)).reshape(-1)
    edit=a.edit_R.to_numpy()
    lang=a.language.to_numpy()
    result=[]; details=[]
    modes=("mean","top25","max")
    variants=("weak_doc","aligned")
    from mlp_specialist import route

    def record(split,variant,pool,weight,p):
        ref=base[split][0]
        if not np.array_equal(p==1,ref==1):
            raise ValueError("LGT routing changed")
        f=f1_score(y[extra_docs],p[extra_docs],labels=[0,1,2],average=None,zero_division=0)
        recalls=[]
        for z in (edit<=.05,(edit>.05)&(edit<=.2),(edit>.2)&(edit<=.4)):
            ids=representative[z[representative]]
            recalls.append(float(np.mean(p[3*ids+2]==2)) if len(ids) else np.nan)
        light_all=float(np.mean(p[3*light+2]==2)) if len(light) else np.nan
        result.append([split,variant,pool,weight,f.mean(),*f,*recalls,light_all,
                       int((p[extra_docs]!=base[split][-1][extra_docs]).sum())])
        for l in np.unique(lang[representative]):
            ids=representative[lang[representative]==l]
            rows=(ids[:,None]*3+np.arange(3)).reshape(-1)
            fl=f1_score(y[rows],p[rows],labels=[0,1,2],average=None,zero_division=0)
            details.append([split,variant,pool,weight,l,len(rows),fl.mean(),*fl])

    with threadpool_limits(limits=args.threads):
        for split,g in groupsplits.items():
            scores={(v,m):np.full(len(y),np.nan) for v in variants for m in modes}
            for held in np.unique(g[selected]):
                training = g[group] != held
                validation = ~training
                # The paired edit mask is intentionally NOT consulted at validation.
                for variant in variants:
                    pos=labels==2
                    if variant=="aligned":
                        pos=pos & (changed>0)
                    use=training & ((labels==0)|pos)
                    w=patch_weights(docs,use,labels)
                    r=Ridge(alpha=1.,solver="cholesky")
                    r.fit(x[use],np.where(labels[use]==2,1.,-1.),sample_weight=w)
                    tr_patch=training & (labels!=1)
                    tr_score=r.predict(x[tr_patch])
                    val_score=r.predict(x[validation])
                    train_docs=docs[tr_patch]; valid_docs=docs[validation]
                    for mode in modes:
                        agg_tr=aggregate(tr_score,train_docs,len(y),mode)
                        agg_val=aggregate(val_score,valid_docs,len(y),mode)
                        # Center using ONLY known training documents; no validation labels.
                        h=agg_tr[0::3]; rr=agg_tr[2::3]
                        center=.5*(np.nanmean(h)+np.nanmean(rr))
                        vd=np.unique(valid_docs)
                        scores[variant,mode][vd]=np.tanh(agg_val[vd]-center)
                    print(split,held,variant,"training patches",int(use.sum()),flush=True)
            record(split,"v6","none",0.,base[split][-1])
            labels0,margin,gate,corr,_=base[split]
            for (variant,mode),s in scores.items():
                if not np.isfinite(s[selected_docs]).all():
                    raise ValueError("Missing pilot predictions")
                s=np.nan_to_num(s,nan=0.)
                for weight in WEIGHTS:
                    p=route(labels0,margin,gate,corr+weight*s)
                    record(split,variant,mode,weight,p)
            np.savez_compressed(args.out/f"patch_{split}.npz",selected=selected_docs,
                  **{f"{v}_{m}":s[selected_docs] for (v,m),s in scores.items()})
    tab=pd.DataFrame(result,columns=["split","variant","pool","weight","macro","HWT","LGT","HLT",
                         "edit_0_5","edit_5_20","edit_20_40","edit_0_5_all","changed_vs_v6"])
    det=pd.DataFrame(details,columns=["split","variant","pool","weight","language","n","macro","HWT","LGT","HLT"])
    tab.to_csv(args.out/"patch_scores.csv",index=False)
    det.to_csv(args.out/"patch_details.csv",index=False)
    q=tab.pivot(index=["variant","pool","weight"],columns="split",values="macro")
    q["rank"]=.4*q.oof+.6*q.lolo
    print(q.sort_values("rank",ascending=False).head(15),flush=True)
    print("Representative:",len(representative),"groups; extracted:",len(selected),
          "; light-edit diagnostic:",len(light),"groups",flush=True)
    print("Share",args.out/"patch_scores.csv",args.out/"patch_details.csv",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["run","extract","evaluate"])
    p.add_argument("train",type=Path)
    p.add_argument("--src",type=Path,default=Path("v32_features"))
    p.add_argument("--v5",type=Path,default=Path("v5_specialist"))
    p.add_argument("--v6",type=Path,default=Path("v6_mlp"))
    p.add_argument("--out",type=Path,default=Path("v7_patch_pilot"))
    p.add_argument("--model",default=None,help="Override cached Qwen model directory/name")
    p.add_argument("--pilot",type=int,default=1200)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--group-chunk",type=int,default=24)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    if min(args.pilot,args.batch,args.group_chunk,args.threads)<1:
        p.error("All sizes must be positive")
    ctx=get_context(args)
    if args.command in ("run","extract"):
        extract(args,ctx)
    if args.command in ("run","evaluate"):
        evaluate(args,ctx)
