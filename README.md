# V29AB final refit candidate (December 25, 2026)

[V29AB final refit reproduction](README_V29.md) — fixed-step full-pool refits, no measured P2 score. Historical V27A instructions follow.

# AIGCTrustDetect 2027 — frozen Phase 2 system
Source/reproduction release candidate. This is **not** a submission ZIP and does not include official datasets, pretrained weights, credentials, test predictions or private local artifacts. The report must identify the exact candidate submitted. P2 is blind; no P2 performance is claimed.

## Frozen candidates
- **V16 four-way**: V15D Ungated (five Qwen3-Embedding-4B folds), V11C (8B/384), V12B (4B/1024), V12C (8B/1024). Equal family weights. P1 macro-F1 0.9631.
- **V27A snapshot five-way**: adds Llama-3.1-8B/1024, equally weighted with the four families. Uses the original step-2500 export, inner-dev best step 1500. P1 macro-F1 0.9635; representative OOF0 macro-F1 matches V16 (0.984630). Difference is not evidence of better OOD robustness. Freeze candidate before P2 inference; V16 is the operational fallback if Llama fails.
- Class mapping: 0 HWT, 1 LGT, 2 HLT. No external labeled data or test-derived calibration. All n-gram fitting uses official train groups excluding the fold.

## Environment
Original validated local stack: Windows, Python 3.12, torch 2.9.1+cu126, transformers 4.57.3, bitsandbytes 0.51.0, accelerate 1.16.0, RTX 4080 SUPER 16 GiB. Keep the existing virtual environment; changing packages can break exact replay. Capture the actual `python -m pip freeze` (review before publishing, redact local credentials/paths). The requirements file lists known packages, not an assertion of a complete lock. Use CUDA and BF16 support. Open models with official Qwen/Qwen3-Embedding-4B and Qwen/Qwen3-Embedding-8B weights; Meta Llama-3.1-8B requires appropriate access and license. Use the revisions represented in the original manifests (file names/sizes, config and tokenizer hashes where recorded). The models are not bundled.

## Run locally with existing artifacts
Do not overwrite working scripts or checkpoints. Copy the new `p2_delivery.py` into the original project root; the rest of this tree is a reviewed source snapshot. The original audited code must retain its original hashes. Place the official 1000-record `testp2.json` in project root. Official files: [workshop task/data links](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1), [P1 test data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase1-v1/testp1.json), [P2 test data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json). Obtain training data from the official task page; do not redistribute these files.
```powershell
python -u p2_delivery.py --stage plan --candidate v16
python -u p2_delivery.py --stage preflight --candidate v16
python -u p2_delivery.py --stage infer --candidate v16
python -u p2_delivery.py --stage verify --candidate v16
```
For the five-way route after V16, copy `V23V24_Kit/v27a_p2.py` if absent. Keep the original snapshot, no new training.
```powershell
python -u p2_delivery.py --stage preflight --candidate snapshot
python -u p2_delivery.py --stage infer --candidate snapshot
python -u p2_delivery.py --stage verify --candidate snapshot
```
If the exported snapshot is absent, restore the original P1 snapshot folder or, ONLY with exact original step-2500 resume file, invoke:
```powershell
python -u .\V23V24_Kit\v27a_p2.py --route snapshot --stage export
```
Normal export is a different candidate and is NOT the frozen submission. Do not continue training or replace the snapshot. If Llama native load crashes, use V16; no environment surgery under deadline. If a stage errors, rerun its original individual command shown by plan after correcting the cause. Existing caches are accepted only if verified; use distinct phase folders, not P1 caches. Move failed partial output aside, never delete original artifacts. For V12C batch 1 fallback, run corresponding stages with matching fresh cache directories. The pipeline has no automatic submission.
 
## Local artifacts required
`p2_delivery.py --stage plan` emits the exact inventory; it reads the existing V15D validation manifest to include its historical validation tasks. Required original artifacts include:
- official train.json, audit.csv, style_oof.csv and v8_lora_pilot/manifest.json;
- v9c_4b_full: manifest, OOF0–4 .pt and .npz; additional validation task .npz named in V15D;
- v13a_full: original official-train-only signals.npz per recorded validation task;
- v15a_multiwindow: validation manifest and task .npz; v15d_fusion manifest and fusion_scores.csv;
- v11c_8b_nf4_full_mb1, v12b_4b_1024_full, v12c_8b_nf4_1024_full: original manifest, task_oof_0.pt and task_oof_0.npz; long-context training_summary.json;
- optional v27a_llama8b_snapshot2500: original manifest, summary, validation curve, inner-best .pt and .npz.
The original validation manifests/logits are provenance and replay inputs, not P2 data. The snapshot verifier pins historical hashes and specifically rejects a newly retrained model.
 
For artifact publication, see REPRODUCIBILITY.md. This release does not claim standalone bit-for-bit reproduction without the original training artifacts. Review current competition data/weight redistribution terms before sharing any checkpoint or derived files.

## Technical report and archive
Use `report_source.py` to render candidate-specific English reports. Install reportlab in a separate tooling environment if needed. Use the provided author identities and contact emails. The team name can be supplied with --team if known. No affiliation is claimed. Place the exact selected final PDF in repository root as technical_report.pdf before publication.
```powershell
python report_source.py --candidate v16 --team "REGISTERED TEAM" --authors "ACTUAL AUTHORS" --affiliation "ACTUAL AFFILIATION" --output technical_report_v16.pdf
```
For snapshot use `--candidate snapshot`. Confirm the repository is public (open its URL logged out) and the report describes the selected method. Then:
```powershell
python -u p2_delivery.py --stage pack --candidate v16 --report technical_report_v16.pdf --github-url https://github.com/OWNER/REPO --output submission_v16.zip --confirm-report-and-public-repo
```
Archive root must contain exactly prediction.json, technical_report.pdf, github_url.txt. No subfolders. Verify Codabench accepts it. Do not upload intermediate one-file prediction ZIPs to P2. Last valid Phase 2 submission is scored; a new valid submission replaces earlier ones.

**Publication is required:** the public repository must include the identical technical_report.pdf included in the submission ZIP, source used to produce predictions, and README. Link the official data, do not upload dataset copies. The Codabench Submission page says **2 submissions total**; use that stricter limit, even if the email says 5. A check of 1 means format validation only; final scoring happens after closing.
