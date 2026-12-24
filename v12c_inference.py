"""V12C inner-best or V11C full 8B OOF0 inference. CUDA NF4. No test fitting."""
import zipfile
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import v11a_qlora_resume as core
from lora_pilot import FIELDS, head_tail, make_batch

TASK = "oof_0"
VERSION = 2


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_test(path):
    r = core.read(path)
    core.check(isinstance(r, list) and bool(r), "Expected nonempty test list")
    core.check(all(isinstance(x, dict) and type(x.get("id")) in (int, str)
                   and isinstance(x.get("text"), str) for x in r), "Expected id/text")
    ids = [x["id"] for x in r]
    core.check(len(set(ids)) == len(ids), "Duplicate IDs")
    return r, ids


def setup(args):
    cfg = core.read(args.checkpoints / "manifest.json")
    core.check(cfg.get("size") == 8 and cfg.get("architecture") == "qvo_lora_mean9_18_last"
               and cfg.get("quantization") == "nf4_double_quant_bfloat16"
               and cfg.get("rank") == 8 and sorted(cfg.get("training_groups",[]))==list(range(19200)),
               "Expected full 8B NF4 training pool")
    if args.v11c:
        core.check(cfg["max_len"]==384 and TASK in cfg["splits"],"Wrong V11C")
    else:
        core.check(cfg["max_len"]==1024 and cfg["model_type"]=="8B_NF4" and
                   cfg["train_sha"]==sha(args.train),"Wrong V12C configuration")
        summary=core.read(args.checkpoints/"training_summary.json")
        core.check(summary["signature"]==core.digest(cfg) and 0<summary["best_step"]<=summary["last_step"],
                   "V12C is not complete or summary mismatch")
        tr,dev,outer=[set(cfg[k]) for k in ("actual_train_groups","inner_dev_groups","outer_groups")]
        core.check(len(tr)==15160 and len(dev)==200 and len(outer)==262 and
                   not (tr&dev or tr&outer or dev&outer),"Bad nested split")
    ck = args.checkpoints / f"task_{TASK}.pt"
    path = args.checkpoints / f"task_{TASK}.npz"
    core.check(ck.is_file() and path.is_file(), "Completed OOF-0 checkpoint and logits required")
    with np.load(path, allow_pickle=False) as z:
        core.check(str(z["signature"]) == core.digest(cfg), "Validation signature mismatch")
        rows, ref = z["rows"], z["logits"]
    core.check(rows.ndim == 1 and np.issubdtype(rows.dtype, np.integer)
               and len(rows) >= 12 and len(np.unique(rows)) == len(rows)
               and np.all(rows >= 0) and np.all(rows < 57600)
               and ref.shape == (len(rows), 3) and np.isfinite(ref).all(),
               "Invalid held-out rows/logits")
    if not args.v11c:
        expected=(3*np.array(cfg["outer_groups"])[:,None]+np.arange(3)).ravel()
        core.check(np.array_equal(rows,expected),"OOF0 validation order mismatch")
    original = core.read(args.pilot_dir / "manifest.json")
    core.check(core.digest(original) == cfg["source_manifest_sha"], "Source pilot manifest mismatch")
    core.check(sha(args.train) == original["patch_manifest"]["train_sha256"], "Training data changed")
    backbone = args.backbone or Path(cfg["model"])
    core.check(backbone.is_dir() and (backbone / "config.json").is_file(), "Missing local 8B backbone")
    core.check(sha(backbone / "config.json") == cfg["model_config_sha"], "Backbone config mismatch")
    actual = [[p.name, p.stat().st_size] for p in sorted(backbone.glob("*.safetensors"))]
    core.check(actual == cfg["weight_files"], "Backbone weight file list/size mismatch")
    core.check(args.train.resolve()!=args.test.resolve() and sha(args.test)!=sha(args.train),"Train/test must differ")
    r, ids = read_test(args.test)
    return cfg, ck, rows, ref, backbone, r, ids


def tokenize(tok, texts, max_len):
    result = {}
    for i in range(0, len(texts), 128):
        raw = tok(texts[i:i+128], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        for j, x in enumerate(raw):
            result[i+j] = head_tail(x, max_len)
    return result


def predict(torch, model, tokens, pad, rr, batch, report=False):
    result = []
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for lo in range(0, len(rr), batch):
            ids, mask = make_batch(torch, tokens, rr[lo:lo+batch], pad, torch.device("cuda"))
            x = model(ids, mask).float().cpu().numpy()
            result.append(x)
            end = min(lo+batch, len(rr))
            if report and (lo == 0 or end == len(rr) or lo//batch%100 == 0):
                print(f"{end}/{len(rr)} texts, {end/max(time.perf_counter()-start, .01):.2f} texts/sec", flush=True)
    result = np.concatenate(result)
    core.check(result.shape == (len(rr), 3) and np.isfinite(result).all(), "Invalid predicted logits")
    return result


def outputs(out, ids, logits, context):
    core.check(logits.shape == (len(ids), 3) and np.isfinite(logits).all(), "Invalid logits")
    label = logits.argmax(1)
    file = out / ("prediction_"+context["branch"]+"_oof_0.json")
    write_json(file, [{"id": i, "label": int(y)} for i, y in zip(ids, label)])
    write_json(out / "manifest.json", dict(context, n=len(ids), prediction_file=file.name,
               class_counts={str(i): int((label == i).sum()) for i in range(3)}))
    print("Class counts:", np.bincount(label, minlength=3).tolist(), flush=True)
    dest=file.with_suffix(".zip")
    tmp=dest.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z: z.write(file,"prediction.json")
    with zipfile.ZipFile(tmp) as z:
        core.check(z.namelist()==["prediction.json"] and z.read("prediction.json")==file.read_bytes(),"ZIP verification failed")
    tmp.replace(dest)
    print("Submission ZIP:",dest,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", type=Path)
    p.add_argument("--train", type=Path, default=Path("train.json"))
    p.add_argument("--checkpoints", type=Path, default=None)
    p.add_argument("--pilot-dir", type=Path, default=Path("v8_lora_pilot"))
    p.add_argument("--backbone", type=Path)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--v11c",action="store_true",help="Use V11C 384 instead of V12C 1024")
    m = p.add_mutually_exclusive_group()
    m.add_argument("--check", action="store_true")
    m.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    branch="v11c" if args.v11c else "v12c"
    args.checkpoints=args.checkpoints or Path("v11c_8b_nf4_full_mb1" if args.v11c else "v12c_8b_nf4_1024_full")
    args.output=args.output or Path("test_"+branch+"_oof0")
    if not 1 <= args.batch <= 16:
        p.error("--batch must be 1–16")
    if args.output.resolve() in {args.checkpoints.resolve(), args.pilot_dir.resolve()}:
        p.error("Use a separate inference output directory")
    cfg, ck, rows, ref, backbone, records, ids = setup(args)
    import torch
    saved = torch.load(ck, map_location="cpu", weights_only=True)
    core.check(saved.get("task") == TASK and saved.get("config") == cfg
               and isinstance(saved.get("state"), dict) and saved["state"], "Checkpoint/manifest mismatch")
    core.check(all(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item()
                   for v in saved["state"].values()), "Invalid checkpoint tensor")
    if not args.v11c:
        best=core.read(args.checkpoints/"training_summary.json")["best_step"]
        core.check(saved.get("selection")=="best" and saved.get("step")==best,"Expected inner-best checkpoint")
        print("Verified V12C best step",best)
    print("Checkpoint verified:", ck, "test records:", len(ids), flush=True)
    if args.check:
        print("Check passed, no GPU load.", flush=True)
        return
    import transformers, bitsandbytes
    from transformers import AutoTokenizer
    versions = dict(torch=str(torch.__version__), transformers=str(transformers.__version__),
                    bitsandbytes=str(bitsandbytes.__version__))
    for k, v in versions.items():
        if cfg.get(k,saved.get(k)) != v:
            print("WARNING: software version differs:", k, cfg.get(k,saved.get(k)), "vs", v, flush=True)
    context = dict(version=VERSION, branch=branch, max_len=cfg["max_len"], train_sha=sha(args.train), task=TASK, test_sha=sha(args.test), model=str(backbone.resolve()),
                   checkpoint_sha=sha(ck), manifest_sha=core.digest(cfg), batch=args.batch,
                   precision=cfg["quantization"], **versions)
    if not args.v11c:
        context.update(best_step=best,selection="best",summary_sha=sha(args.checkpoints/"training_summary.json"))
    signature = core.digest(context)
    out = args.output
    cache = out / "logits_oof_0.npz"
    if cache.is_file() and not args.smoke:
        with np.load(cache, allow_pickle=False) as z:
            core.check(str(z["signature"]) == signature, "Inference cache mismatch; use a new --output")
            result = z["logits"]
            core.check(str(z["content_sha"])==hashlib.sha256(result.tobytes()).hexdigest(),"Damaged logits")
        outputs(out, ids, result, context)
        return
    if not args.smoke and out.exists() and any(out.iterdir()):
        raise ValueError("Output not empty and no matching cache; use a new --output")
    core.check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    torch.set_float32_matmul_precision("high")
    print("GPU:", torch.cuda.get_device_name(0), "free GiB:", torch.cuda.mem_get_info()[0]/2**30, flush=True)
    tok = AutoTokenizer.from_pretrained(str(backbone), local_files_only=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    core.check(pad is not None, "No pad/eos token")
    model, n = core.load_model(torch, backbone, SimpleNamespace(rank=cfg["rank"], no_checkpoint=True))
    core.check(n == 108, "Wrong adapter module count")
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    state = saved["state"]
    core.check(set(state) == set(params), "Trainable parameter keys differ")
    with torch.no_grad():
        for k, v in params.items():
            core.check(state[k].shape == v.shape, "Trainable tensor shape differs: " + k)
            v.copy_(state[k])
    del state, saved, params
    model.eval()
    # Replay training-set validation logits at exactly the saved validation batch size.
    train = core.read(args.train)
    b = int(cfg["micro_batch"])
    nr = min(len(rows), max(12, 2*b))
    rr = rows[:nr]
    valid_tokens = tokenize(tok, [train[int(j)//3][FIELDS[int(j)%3]] for j in rr], cfg["max_len"])
    del train
    replay = predict(torch, model, valid_tokens, pad, np.arange(nr), b)
    err = float(np.abs(replay - ref[:nr]).max())
    print(f"Validation replay max_abs_diff={err:.6f}", flush=True)
    core.check(err <= .15, "Replay failed; verify model/software and NF4 precision")
    # Verify inference batching does not materially change the saved validation scores.
    replay_batch = predict(torch, model, valid_tokens, pad, np.arange(nr), args.batch)
    diff = float(np.abs(replay_batch-replay).max())
    print(f"Inference batch replay max_abs_diff={diff:.6f}", flush=True)
    core.check(diff <= .15, "Batch replay failed; try --batch 1")
    tokens = tokenize(tok, [r["text"] for r in records], cfg["max_len"])
    indices = np.arange(len(records))
    if args.smoke:
        indices = np.array(sorted(indices, key=lambda j: len(tokens[int(j)]), reverse=True)[:max(16, args.batch)])
        print("Longest smoke tokens:", max(len(tokens[int(j)]) for j in indices), flush=True)
    torch.cuda.reset_peak_memory_stats()
    result = predict(torch, model, tokens, pad, indices, args.batch, report=True)
    print("Peak allocated/reserved GiB:", torch.cuda.max_memory_allocated()/2**30,
          torch.cuda.max_memory_reserved()/2**30, flush=True)
    if args.smoke:
        print("Smoke passed; no predictions written.", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, signature=signature, logits=result, content_sha=hashlib.sha256(result.tobytes()).hexdigest())
    tmp.replace(cache)
    outputs(out, ids, result, context)


if __name__ == "__main__":
    main()
