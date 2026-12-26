# V29AB final refit candidate (25 December 2026)

V27A five-way remains the previously evaluated candidate (P1 Macro-F1 0.9635).
V29AB is a new unscored candidate with a predeclared fixed fusion. Use it only
if choosing to replace the earlier submission; the last valid submission is
scored. No P2 predictions or statistics are used to select models, steps or weights.

## Exact training and primary exports

Both refits completed update 3600 using all 57,600 official training documents,
19,200 groups, equal class totals. Both have no independent validation or OOF.
The primary checkpoints are earlier, fixed before evaluating their predictions.

| Refit | Primary | Docs seen | Schedule / warmup | Primary SHA-256 |
| --- | ---: | ---: | --- | --- |
| V28A Qwen3-Embedding-8B | 3225 | 51600 | 7200 / 360 | `2420efaf6f629dac2847237eb9745805af5f67baecc6a0c2dd3ffecf47222db4` |
| V28B Llama-3.1-8B | 1900 | 30400 | 3600 / 180 | `05ab844bf175ac70b0f152ed86555a8d7105b863b1f6ec40a7e1956bd3dbacb9` |

Complete training summaries were reported by the authors. The local inference
and final package checks verify the actual bytes against those summaries.
V28A and V28B manifests have canonical JSON SHA-256 identities
`a9f10281266cf81d4340da1a7f0712b9ddac63758189127dc363eab876fa1372`
and `e2f9d193d1d65279d2a9f6bdd62fcf0bce2fbffb7eb2b652d1a4a6803a2ffe59`.
For the completed secondary step 3600, artifact hashes are
`e1f5919e26e98861e70b3c038c40db0aee18445726a29743cabaca96c6d1903d`
and `7ba1959cbcb64c0f6a6f44ead4d7df260fab6dbb0a8b895a130455b8aba328c8`; neither enters V29AB.

## Reproduce with the historical artifacts

Use the root README and REPRODUCIBILITY.md for the original environment,
official data links and V27A snapshot inference. Keep the original source bytes
and historical adapter/manifests/reference arrays. Additional required
train-only artifacts are the completed original V27A manifest and summary
(v27a_llama8b_nf4_full_oof0), and the two refit directories
(v28a_8b_nf4_full_refit and v28b_llama8b_nf4_full_refit), each with
manifest.json, training_summary.json and the stated primary .pt.
The original backbones must match their pinned identities.
As with the earlier release, source alone cannot guarantee exact independent
reproduction without the historical artifacts. Publish or provide only
authorized derived artifacts, subject to organizer and model licenses.
Do not publish train/test data, P2 predictions, or credentials.

For training the refits from the appropriate historical reference artifacts:
```powershell
python -u .\V23V24_Kit\v28a_train.py train.json --micro-batch 1 --finish-epoch
python -u .\V23V24_Kit\v28b_train.py train.json --micro-batch 1 --finish-epoch
```
For inference from the original project root (once the V27A P2 route is complete):
```powershell
python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm a --check
python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm a --smoke
python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm a
python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm b --check
python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm b --smoke
python -u .\V23V24_Kit\v28_refit_inference.py testp2.json --arm b
python -u .\V23V24_Kit\v29_refit_fusion.py train.json testp2.json --variant ab --check
python -u .\V23V24_Kit\v29_refit_fusion.py train.json testp2.json --variant ab
python -u v29_delivery.py --stage verify
```
The last two commands generate and verify the experimental prediction
in p2_v29_refit_ab. See README_V28B_V29.md for cache and source checks.
Do not submit prediction_only.zip. Publication requires this report, README,
source and exact matching PDF. The final packer checks the fixed recipe,
primary checkpoint hashes, frozen original identities, IDs, probability
routing, and the local Git commit report and new source bytes. It does not
verify remote visibility or upload anything.

## Packaging after publishing the V29 revision

Use the supplied identical PDF at technical_report.pdf in the public repo and
technical_report_v29.pdf in the project root. Do not regenerate it for an
already selected package, because PDF metadata may alter file bytes.
The report SHA-256 is
`9ad7c6a682a0f71e203c8a4de914db5a15983874cbf9cf82ad4cc654fcf351b8`.

```powershell
python -u v29_delivery.py --stage pack --repo ..\aigctrustdetect-coling2027-task1 --confirm-public-repo
```
Only use the confirmation flag after GitHub has been pushed and verified
logged out. The output submission_v29ab_p2.zip has exactly the three
required root files. A validation score of 1 is not a performance score.
