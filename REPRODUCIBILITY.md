# Reproduction and publication checklist

This release contains original inference and selected training sources; source bytes of the audited components are unchanged. It does not contain a full clean-room rebuild of early feature extraction, split construction and validation artifact lineage. Those records are necessary to reproduce the original historical manifest hashes. Do not disable the checks to make an approximate rerun look exact.

## Training recipe lineage
- `lora_pilot.py`, `lora_4b_isolated.py`, `lora_next*.py`: Qwen3-Embedding pilots/scale. The V9C five-fold source training entry was lora_4b_isolated.py using full 19,200-group pool, separate fold training. Earlier feature/patch artifacts and matching pilot/scale references are required by its lineage checks.
- `v11a_qlora_resume.py`, `v11b_qlora_scale.py`: 8B NF4 384-token branch, V11C full data pool, OOF 0, two epochs planned.
- `v12a_long_context.py`, `v12b_full.py`: nested inner-dev long-context experiments; V12B size 4 BF16, V12C size 8 NF4. Full pool; OOF0 outer 3,840 groups, 200 inner groups, 15,160 actual training groups, effective batch 16, max length 1024, learning rate 1e-4, two epochs planned. Inner dev controls best checkpoint and early stop; outer representative subset for reporting only.
- `V23V24_Kit/v27a_train.py`: Llama-3.1-8B NF4, 1024, r8/alpha16 QVO, 1 epoch planned, MB1/accum16; original snapshot stopped at 2,500 updates; selected step 1,500. Exact snapshot export requires original original resume/checkpoint; a newly trained model will not match its historical hash.
- `v13a_ngram_fusion.py`, `v15a_multiwindow_inference.py`, `v15bc_fusion.py`, `v15d_fusion.py`: group-disjoint word and char n-gram signals, V9C multi-window and frozen guard lineage.
- `v15d_p2.py` and `v16_*inference.py`: audited independent-document inference and fixed probability fusion; `V23V24_Kit/v27a_p2.py` and `v26_v27_fusion.py`: optional five-way snapshot.
- Historical training scripts have path defaults and provenance checks; use original project inputs or their explicit CLI flags. Do not change manifests to force acceptance. `--help` shows each exact argument and prerequisites. Reproducing the historical run requires the original artifacts, not merely the training recipe.

## Public release decisions before publishing
1. Confirm roster, authors, and reporting format. Use a new clean repository directory, **not** the full local competition folder.
2. Inspect the source archive and SOURCES.sha256. Do not commit train/test files, private artifacts, P2 predictions or credentials. The supplied .gitignore is defense-in-depth, not an authorization to publish.
3. Confirm organizer and model licenses permit dissemination of derived artifacts. If permitted, publish only the minimal needed adapter tensors and official-train-derived manifests/replay inputs from the inventory with a SHA256 list and storage/retrieval instructions. For any prohibited artifact, describe how authorized participants can obtain or recreate it; ask organizers if necessary. Source-only publication cannot be represented as a fully independently reproducible trained system.
4. Complete artifact provenance on the original machine: record each backbone's official repository, exact revision (if known), version, seed, local manifest and adapter SHA-256. Record the actual dependency freeze. Avoid publishing private absolute paths in new docs; original hashed historical manifests may contain environment paths and require review. Do not silently rewrite original hashed manifests.
5. Publish GitHub source; add the exact selected final report PDF as technical_report.pdf (required), reproduction artifact links/instructions, and an appropriately reviewed license. Do not invent a license for upstream models or organizer data.
6. Verify logged-out GitHub page, downloadable artifacts (if allowed), and correct command examples. Commit the exact code/version used and record commit SHA in submission notes. If the method is V16, no Llama is required.

## Offline checks implemented here
`python -m unittest test_p2_delivery.py` tests format, count, order and type checks, manifest/test-hash binding and three-file ZIP packing with synthetic fixtures. It does not exercise actual checkpoint loading, GPU, official P2 inference or Codabench. Deep training reference checks run on the user's machine; reproducibility package is a staged candidate until local artifacts are verified and public repository is actually created.

On the original machine, run `python artifact_inventory.py --candidate snapshot` (or `v16`) to produce a relative-path SHA-256 inventory. This does not copy files or publish them. It includes the official train file fingerprint; verify that disclosure is allowed, review the list, and publish only what is authorized. For the selected method, make permitted artifacts retrievable and document their URLs; organizer confirmation may be needed for artifacts derived from official data.
