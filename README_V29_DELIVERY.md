# Final delivery add-on (V29AB)
Unzip the archive into a **new** folder V29_Final_Delivery under
D:\kaggle\nlp2c\COLING2027-V1. Do not extract over existing scripts.
The report is for V29AB only, not the already submitted V27A. Leave the old
repository report unchanged until deciding to proceed with V29AB.

1. Run the inference/fusion commands in README_V29.md using the scripts
   already in the project. Complete both primary arms; no alternate checkpoints.
2. Check actual results before changing the repository:

```powershell
python -u .\V29_Final_Delivery\v29_delivery.py --stage verify
```

   If explicitly selecting V29AB for the final submission, stage the update
   from the original project directory:
```powershell
python -u .\V29_Final_Delivery\publish_v29_update.py
python -u v29_delivery.py --stage verify
```
   The helper compares existing source bytes against the delivered source;
   if any mismatch, stop and investigate rather than overwrite. The repository
   root PDF is replaced only at this explicit publication step. Old report
   candidates remain intact. The helper never commits or pushes.
3. Inspect the repository changes and publish the exact bytes:
```powershell
cd ..\aigctrustdetect-coling2027-task1
git status --short
git -c core.autocrlf=false add -- README.md SOURCES.sha256 technical_report.pdf report_source_v29.py README_V29.md README_V28B_V29.md README_V29_DELIVERY.md publish_v29_update.py v29_delivery.py V23V24_Kit/v28a_train.py V23V24_Kit/v28b_train.py V23V24_Kit/v28_refit_inference.py V23V24_Kit/v29_refit_fusion.py V23V24_Kit/test_v28_v29.py
git diff --cached --stat
git commit -m "Document fixed-step V29AB final refit and reproduction"
git push origin main
```
   Check the public GitHub repository logged out, including the root PDF,
   V29 README and new source. Keep original reproducibility requirements
   and authorized artifact access instructions. No official datasets, test
   predictions, model weights or private artifacts are bundled.
4. Pack locally after verifying publication:
```powershell
cd ..\COLING2027-V1
python -u v29_delivery.py --stage pack --repo ..\aigctrustdetect-coling2027-task1 --confirm-public-repo
```
   This creates submission_v29ab_p2.zip, with exactly prediction.json,
   technical_report.pdf, github_url.txt. It checks the local Git HEAD blob
   bytes against the local source and the exact report. It never uploads.
   If Git byte comparison fails, do not bypass: check line-ending conversion
   or Git attributes.
5. Upload only the final three-file archive if choosing V29AB; confirm
   submission_check=1. The Codabench instructions state last valid submission
   determines ranking and the stricter total allowance is two. Retain the
   previous package/commit as fallback. If V29AB is not submitted, ensure
   the public repository root report still matches the last valid submission.
