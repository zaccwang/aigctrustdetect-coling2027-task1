"""V12B BF16 helper for variable size test arrays, no language field needed."""
import argparse
import hashlib
import json
import re
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np

VERSION = 1
FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")
ARCH = "qvo_lora_mean9_18_last"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def discover(directory, folds):
    found = {}
    for path in directory.glob("task_oof_*.pt"):
        match = re.fullmatch(r"task_oof_(\d+)\.pt", path.name)
        if not match:
            continue
        fold = int(match.group(1))
        if path.with_suffix(".npz").is_file():
            found[fold] = path
    if not found:
        raise ValueError(f"No completed OOF checkpoint + NPZ pairs in {directory}")
    if folds == "all":
        return sorted(found.items())
    selected = [int(s) for s in folds.split(",")]
    if len(set(selected)) != len(selected) or not set(selected) <= set(found):
        raise ValueError(f"Requested folds not all complete; available: {sorted(found)}")
    return [(k, found[k]) for k in sorted(selected)]


def read_test(path):
    records = read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON array of test records")
    for r in records:
        if not isinstance(r, dict) or not {"id", "text"} <= r.keys():
            raise ValueError("Expected id, text on each test record")
        if not isinstance(r["text"], str) or not isinstance(r["id"], (int, str)):
            raise ValueError("Invalid text or id type")
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate input IDs")
    return records, ids


def softmax_t2(x):
    p = np.asarray(x, dtype=np.float64) / 2.0
    p -= p.max(axis=1, keepdims=True)
    p = np.exp(p)
    return p / p.sum(axis=1, keepdims=True)


def write_prediction(path, ids, probabilities):
    if probabilities.shape != (len(ids), 3) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction probabilities")
    labels = probabilities.argmax(axis=1)
    write_json(path, [{"id": i, "label": int(y)} for i, y in zip(ids, labels)])


def read_cache(path, sig, count):
    with np.load(path, allow_pickle=False) as z:
        if str(z["signature"]) != sig:
            raise ValueError(f"Cache provenance mismatch: {path}; use a new --output directory")
        x = z["logits"]
    if x.shape != (count, 3) or not np.isfinite(x).all():
        raise ValueError(f"Invalid cached logits: {path}")
    return x


def save_cache(path, sig, logits):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, signature=sig, logits=logits)
    tmp.replace(path)


def architecture(saved, manifest):
    # V8.4: original architecture dictionary saved separately.
    # V9C: rank/model/max_len/architecture name in current config.
    a = saved.get("architecture", manifest)
    if not isinstance(a, dict):
        raise ValueError("Unrecognized checkpoint format")
    if "source_manifest_sha" in manifest and "architecture" in saved:
        if digest(a) != manifest["source_manifest_sha"]:
            raise ValueError("Original pilot architecture manifest mismatch")
    if a.get("architecture") != ARCH:
        raise ValueError("Unexpected adapter configuration")
    return a


def replay_arrays(path, manifest):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        if str(z["signature"]) != digest(manifest):
            raise ValueError(f"Validation logits signature mismatch: {path}")
        rows, logits = z["rows"], z["logits"]
    if rows.ndim != 1 or not len(rows) or logits.shape != (len(rows), 3):
        raise ValueError(f"Invalid validation logits: {path}")
    if not np.issubdtype(rows.dtype, np.integer) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid validation rows/logits: {path}")
    return rows, logits


def main(args):
    manifest = read_json(args.checkpoints / "manifest.json")
    if manifest.get("size")!=4 or manifest.get("max_len")!=1024 or manifest.get("train_sha")!=sha_file(args.train):
        raise ValueError("Expected V12B on original train file")
    selected = discover(args.checkpoints, args.folds)
    print("Completed OOF folds selected:", [k for k, _ in selected], flush=True)
    if args.list:
        return
    records, ids = read_test(args.test)
    test_sha = sha_file(args.test)
    print("Test records:", len(records), flush=True)
    if min(args.batch, args.cpu_threads) < 1:
        raise ValueError("Batch and thread counts must be positive")
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    from lora_pilot import head_tail, make_batch, make_model

    device = torch.device(args.device)
    if args.device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 is unavailable; activate the CUDA venv or use --device cpu")
        dtype = torch.bfloat16
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(args.cpu_threads)
        dtype = torch.float32
        print("CPU FP32, threads:", args.cpu_threads, flush=True)

    def load_checkpoint(fold, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("config") != manifest or saved.get("task") != f"oof_{fold}":
            raise ValueError(f"Checkpoint manifest or task mismatch: {path}")
        a = architecture(saved, manifest)
        # Checkpoint architecture is authoritative; optional local model-path override.
        model_name = str(args.backbone or a["model"])
        return saved, a, model_name

    # Use one frozen backbone and swap adapters; do not load many GPUs models.
    first_fold, first_path = selected[0]
    saved, arch, model_name = load_checkpoint(first_fold, first_path)
    rank, max_len = int(arch["rank"]), int(arch["max_len"])
    if min(rank, max_len) < 1:
        raise ValueError("Invalid adapter rank or maximum length")
    print("Backbone:", model_name, "rank:", rank, "max_len:", max_len, flush=True)
    # Include actual model path and execution precision in cache provenance.
    context = dict(version=VERSION, test_sha=test_sha, model=model_name,
                   manifest_sha=digest(manifest), device=args.device, batch=args.batch,
                   torch=str(torch.__version__), transformers=str(transformers.__version__),
                   temperature=2.0)
    sigs = {k: digest(dict(context, fold=k, ckpt_sha=sha_file(p))) for k, p in selected}
    del saved
    out = args.output
    if not args.smoke:
        out.mkdir(parents=True, exist_ok=True)
    results = {}
    for k, _ in selected:
        p = out / f"logits_oof_{k}.npz"
        if p.exists() and not args.smoke:
            results[k] = read_cache(p, sigs[k], len(records))
            print("Reuse:", p, flush=True)

    pending = [(k, p) for k, p in selected if k not in results]
    if pending:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        if pad is None:
            raise ValueError("No pad/eos token in tokenizer")
        backbone = AutoModel.from_pretrained(model_name, torch_dtype=dtype,
                                             local_files_only=True)
        model, modules = make_model(torch, backbone, SimpleNamespace(rank=rank, no_checkpoint=True))
        model = model.to(device).eval()
        expected = {n for n, p in model.named_parameters() if p.requires_grad}
        print("LoRA modules:", modules, flush=True)
        train = read_json(args.train)
        n = min(16, len(records)) if args.smoke else len(records)

        def tokenize(texts):
            cache = {}
            for i in range(0, len(texts), 128):
                raw = tok(texts[i:i+128], add_special_tokens=False, truncation=False,
                          verbose=False)["input_ids"]
                for j, t in enumerate(raw):
                    cache[i+j] = head_tail(t, max_len)
            return cache

        def predict(cache, batch, report=False):
            count = len(cache)
            pred = np.empty((count, 3), dtype=np.float32)
            t0 = time.perf_counter()
            with torch.inference_mode():
                for start in range(0, count, batch):
                    end = min(start + batch, count)
                    rr = np.arange(start, end)
                    x, m = make_batch(torch, cache, rr, pad, device)
                    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                                if args.device == "cuda" else nullcontext())
                    with autocast:
                        pred[start:end] = model(x, m).float().cpu().numpy()
                    if report and (start == 0 or end == count or start//batch % 100 == 0):
                        speed = end / max(time.perf_counter() - t0, .001)
                        print(f"  {end}/{count} texts; {speed:.2f} texts/sec", flush=True)
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite logits")
            return pred

        tokens = tokenize([r["text"] for r in records[:n]])
        print("Tokenization complete.", flush=True)
        for fold, path in pending:
            saved, a, resolved = load_checkpoint(fold, path)
            if int(a["rank"]) != rank or int(a["max_len"]) != max_len or resolved != model_name:
                raise ValueError("Cannot combine different adapter architectures")
            state = saved["state"]
            if set(state) != expected:
                raise ValueError(f"Trainable parameter keys mismatch: {path}")
            mismatch = model.load_state_dict(state, strict=False)
            if mismatch.unexpected_keys or set(mismatch.missing_keys) & expected:
                raise ValueError(f"Incomplete adapter load: {path}")
            del state, saved
            rows, ref = replay_arrays(path, manifest)
            # Replay held-out official training records, never test ground truth.
            refbatch = int(manifest.get("training_execution", manifest).get("micro_batch",
                                                                                a.get("micro_batch", 8)))
            if refbatch < 1 or refbatch > 128:
                raise ValueError("Invalid original validation batch size")
            r = rows[:refbatch]
            texts = [train[int(j)//3][FIELDS[int(j)%3]] for j in r]
            check = predict(tokenize(texts), refbatch)
            err = float(np.abs(check - ref[:len(r)]).max())
            tol = .15 if args.device == "cuda" else .30
            print(f"OOF {fold}: validation replay max_abs_diff={err:.6f}", flush=True)
            if err > tol:
                raise ValueError("Checkpoint replay differs from saved validation logits. "
                                 "Check backbone, software version and precision.")
            print(f"OOF {fold}: infer {n} test texts", flush=True)
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            logits = predict(tokens, args.batch, report=True)
            if args.device == "cuda":
                print("Peak allocated GPU GiB:", round(torch.cuda.max_memory_allocated()/2**30, 2),
                      flush=True)
            if args.smoke:
                print("Smoke passed; no test predictions written.", flush=True)
                return
            save_cache(out / f"logits_oof_{fold}.npz", sigs[fold], logits)
            results[fold] = logits
            write_prediction(out / f"prediction_oof_{fold}.json", ids, softmax_t2(logits))
            print("Saved fold:", fold, flush=True)
            # The ensemble itself is saved after every completed fold, for interruption safety.
            save_ensemble(out, ids, results, context, sigs)
        del model, backbone
        if args.device == "cuda":
            torch.cuda.empty_cache()

    if args.smoke:
        raise RuntimeError("Smoke did not run")
    # Recreate predictions from cached logits when there was no pending GPU work.
    for fold, logits in results.items():
        write_prediction(out / f"prediction_oof_{fold}.json", ids, softmax_t2(logits))
    save_ensemble(out, ids, results, context, sigs)


def save_ensemble(out, ids, results, context, sigs):
    folds = sorted(results)
    average = np.mean([softmax_t2(results[k]) for k in folds], axis=0)
    tag = "-".join(str(k) for k in folds)
    file = out / f"prediction_ensemble_{tag}.json"
    write_prediction(file, ids, average)
    write_json(out / f"ensemble_{tag}_manifest.json",
               dict(context, folds=folds, fold_signatures={str(k): sigs[k] for k in folds},
                    prediction_file=file.name, n=len(ids)))
    print("Ensemble folds:", folds, "->", file, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("test", type=Path)
    ap.add_argument("--train", type=Path, default=Path("train.json"))
    ap.add_argument("--checkpoints", type=Path, required=True)
    ap.add_argument("--backbone", type=Path, default=None,
                    help="Optional local pretrained backbone directory override")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--folds", default="all", help="all completed OOF folds, or e.g. 0,1")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--list", action="store_true", help="List completed OOF fold IDs; no inference")
    ap.add_argument("--smoke", action="store_true", help="Replay and predict up to 16 records; no cache")
    main(ap.parse_args())
