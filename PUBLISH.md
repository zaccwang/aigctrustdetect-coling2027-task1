# Publish the selected candidate
Repository name: aigctrustdetect-coling2027-task1
Choose candidate before Phase 2 inference. The current recommended primary is the V27A frozen snapshot five-way if it completes validation; V16 is fallback if the snapshot fails. No Phase 2 score is available for candidate selection.

**The public GitHub repository must contain the exact PDF archived in the matching submission ZIP.** In a clean, separate extracted source directory:
- For V16: copy report_candidates/technical_report_v16.pdf to technical_report.pdf.
- For five-way: copy report_candidates/technical_report_snapshot.pdf to technical_report.pdf.
- Delete the report_candidates directory after picking the correct report; keep the original PDF in the local competition folder for packaging.
- Inspect README.md, REPRODUCIBILITY.md, and the source. Complete actual artifact retrieval instructions if permitted; source-only package is not an exact independent reproduction without the original artifacts.
- Create a new public repo named aigctrustdetect-coling2027-task1 on GitHub (empty, no auto-init).
- Run git commands in the extracted source directory, not the training project:
```powershell
git init
git add .
git commit -m "Release frozen AIGCTrustDetect Task 1 system"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_ACCOUNT/aigctrustdetect-coling2027-task1.git
git push -u origin main
```
- Confirm logged-out access to the repository, report, README, and source. Verify downloaded technical_report.pdf SHA256 equals the PDF used to pack the submission. Supply the browser URL without .git or /tree/main in github_url.txt.
- Never publish official train/test copies, private local caches, test predictions, or secrets. If organizer permits derived artifacts, provide only the authorized artifacts and reviewed reproduction links. The candidate PDF carries author-provided emails; these will be publicly visible with the PDF. If choosing five-way, reproduce original snapshot, not normal export.
