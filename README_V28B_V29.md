# V28B Final Refit + V28A/V28B fixed-step inference + V29

This is an additive patch for the existing COLING2027-V1 project. Extract into the project root. It contains only new files under V23V24_Kit. Do not replace the running V28A script, existing models, caches, checkpoints, or frozen P2 submission. Uses the original local environment and downloaded backbones; no package installation or model download.

## Scope and fixed plan

- V28A: existing Qwen3-Embedding-8B training unchanged. Primary fixed_step_3225.pt; secondary fixed_step_3600.pt. Full two-epoch scheduler horizon 7200.
- V28B: start from the original pinned Llama-3.1-8B backbone, new Q/V/O rank-8 alpha-16 adapters and 3-class head. NF4 double quant, BF16, layers 8/16/last, 1024 head-tail without special tokens, AdamW LR 1e-4, weight decay .01, effective batch 16, GC enabled, seeded shuffle. Historical V27A had ONE planned epoch, so scheduler horizon is 3600 with warmup 180 (5%); not 7200. Primary is preset 1900 (1500/2843 of an epoch scaled to 3600, rounded to nearest 25); secondary 3600. All 19,200 official groups are eligible; only step 3600 traverses all 57,600 documents. No independent dev or OOF, no early stopping or held-out metrics. No test argument in the trainer. The original completed V27A folder must contain manifest.json and training_summary.json (best step 1500, last 2843). Historical V27A model/engine SHA, official training identities, pinned backbone hashes and runtime are verified.
- V29A: original five branches each 20%, replacing V12C's 20% with V12C 10% + V28A step3225 10%.
- V29AB: same, additionally split V27A slot 20% into original snapshot 10% + V28B step1900 10%.
- Fixed rules: per-branch T=2 original anchor and W2 fold0 mean word2/char34 corrected guard; average both probabilities within slots before averaging five slots; original LGT-preserving final_labels. Select candidate based on compute availability and predeclared plan, not P2 outputs or model disagreements. No secondary checkpoints used in V29. V29 is experimental and not a validated performance improvement. Prefer the previously validated V27A for official submission unless a separate conforming decision and release are completed.

## Install and CPU-only check (PowerShell)

Download zip into D:\kaggle\nlp2c\COLING2027-V1, then:

    cd D:\kaggle\nlp2c\COLING2027-V1
    Expand-Archive .\V28B_V29_refit_kit.zip -DestinationPath .
    python -u .\V23V24_Kit\test_v28_v29.py -v
    python -u .\V23V24_Kit\v28b_train.py train.json --micro-batch 1 --check

The last command hashes all pinned Llama weights; it may compete with V28A for HDD bandwidth, so defer it until V28A completes if needed. It does not load GPU or write a training folder. Five CPU synthetic tests exercise fixed training coverage (including matching V28A's reported primary coverage), schedules, mix equivalence, LGT invariants, frozen baseline replay with tamper rejection, synthetic refit checkpoint and prediction provenance, duplicate/overlap protection. No end-to-end CUDA or real checkpoint test was possible here; local --check and --smoke are required. If any check fails, do not bypass it.

## V28B training (after V28A stops)

    python -X faulthandler -u .\V23V24_Kit\v28b_train.py train.json --micro-batch 1 --smoke --smoke-steps 25
    python -X faulthandler -u .\V23V24_Kit\v28b_train.py train.json --micro-batch 1 --finish-epoch

Expected 96 LoRA modules, 5,566,467 trainable parameters. Without --finish-epoch training stops after 1900 and saves the primary. With it training continues to 3600 and retains both exports. MB1 is the original V27A stable setting. If time runs short, precommit to stopping after primary (omit --finish-epoch) or use PAUSE. Do not run two GPU jobs on the same local device.

New output v28b_llama8b_nf4_full_refit/:
- manifest.json (fixed configuration), training_summary.json (coverage + export hashes; dev/OOF null)
- task_full_refit.resume.pt (optimizer, scheduler, RNG, adapters; every 100 steps and exact milestones)
- fixed_step_1900.pt, fixed_step_3600.pt (independent frozen exports; no fake OOF)
- PAUSE marker is optional. To request safe stop from another PowerShell after manifest exists:

    New-Item -ItemType File .\v28b_llama8b_nf4_full_refit\PAUSE

Wait for "PAUSE acknowledged after complete optimizer update" and process exit. To resume, delete only the marker and use same training command/MB/environment. If interrupted unexpectedly, same command recovers from most recent complete resume. Do not change training files while resuming.

    python -u .\V23V24_Kit\v28b_train.py train.json --status
    Remove-Item .\v28b_llama8b_nf4_full_refit\PAUSE
    python -X faulthandler -u .\V23V24_Kit\v28b_train.py train.json --micro-batch 1 --finish-epoch

## Fixed primary inference (after trainer exit or safe pause)

Run only when the export and training_summary exist and no training process is using GPU. Each --check is CPU-only, confirms original manifest, coverage, training source and tensor count/hash and pinned backbone; the --smoke stage uses GPU and writes no predictions. It runs a fixed repeat-forward consistency test, not OOF accuracy. Use batch=1. Full inference checks repeat-forward and writes a fresh output directory.

    python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm a --check
    python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm a --smoke
    python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm a

    python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm b --check
    python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm b --smoke
    python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm b

Defaults p2_v28a_step3225/ and p2_v28b_step1900/, each with manifest.json, logits.npz and prediction.json. Prior caches are never overwritten. A valid existing cache is verified and reused. CPU hashing is repeated for strict checks; allow extra time on HDD. An explicitly requested --step 3600 creates a separate secondary inference cache; do not use this option to choose a P2 checkpoint. V29 explicitly accepts only the primary checkpoints. Optional --phase p1 supports later diagnostic replay without redefining P2. No performance score can be computed for unlabeled P2.

## CPU fusion

Requires the original audited P2 folders already produced by V16 and V27A:
test_v15d_p2_audited, test_v15a_p2_audited, v15d_p2_audited_ngram, p2_v11c_oof0, p2_v12b_oof0, p2_v12c_oof0, p2_v16_fourway, p2_v27a_snapshot2500_oof0, p2_v27a_snapshot2500_fiveway; original checkpoint and train-reference manifests. If your folders differ, run --help and specify overrides. Original V16 and V27A probabilities and prediction payload are replayed exactly before any new fusion. Strict phase/data/checkpoint identity and LGT mass invariants are checked; no cross-document adaptation, no P2-based tuning, no diagnostic label counts or disagreement reports.

If both primary inference caches are complete, use predeclared AB:

    python -u .\V23V24_Kit\v29_refit_fusion.py train.json testp2.json --variant ab --check
    python -u .\V23V24_Kit\v29_refit_fusion.py train.json testp2.json --variant ab

If B is unavailable due to compute budget and A is complete, the predeclared A-only option is:

    python -u .\V23V24_Kit\v29_refit_fusion.py train.json testp2.json --variant a --check
    python -u .\V23V24_Kit\v29_refit_fusion.py train.json testp2.json --variant a

Do not generate both just to compare P2 distributions. Outputs are p2_v29_refit_ab/ or p2_v29_refit_a/ (prediction.json, ensemble.npz, manifest.json, prediction_only.zip).
These are **experimental prediction artifacts only**. Do not upload prediction_only.zip. A V29 submission would require a matching updated technical report, relevant new/old source and artifact provenance in the public repository, exact final three-file submission package validation, and enough time for Codabench checks. No final package or upload is automated. Keep original V27A submission and its corresponding public report untouched unless explicitly switching final candidate with the necessary publication/validation steps.
