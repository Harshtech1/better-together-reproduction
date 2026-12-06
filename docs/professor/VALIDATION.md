# Handoff validation — 6 December 2026

The exported ZIP was extracted into a fresh temporary directory outside the research checkout. Its source imports, reports and runtime outputs resolved inside that extraction. The existing workstation Python interpreter provided installed dependencies; a new dependency installation on the professor's hardware was not performed.

| Check | Result |
|---|---|
| Existing working-checkout regression suite | 94 tests passed |
| Fresh ZIP extraction regression suite | 93 tests passed; 1 optional test skipped |
| Reason for the skipped test | It checks vector values against the supplied paper PDF, which is not bundled |
| Main extension on synthetic CPU inputs | Passed prototype, classifier, combined predictions and translation-invariance checks |
| Main extension on synthetic CUDA inputs | Passed on the local GPU with GPU access enabled |
| Core dependency imports and CPU tensor execution | Passed in the existing workstation environment |
| All six recipe command definitions | Accepted by the actual research argument parser |
| All six recipe dry runs in the extraction | Passed without downloads or training |
| Source-ZIP provenance capture | Passed without Git metadata |
| Fresh report generation | Passed without original result artifacts |
| Historical source restore | 563 Python snapshots checksum-verified and restored |
| ZIP integrity and package SHA-256 manifest | Passed |
| Excluded artifact check | No `.git`, virtual environment, raw dataset directory, checkpoint, pickle, bytecode or training log bundled |
| Common credential-pattern scan | No matching private-key, GitHub-token, Hugging Face-token or AWS access-key pattern in scanned text files |

The core training, feature extraction and prototype implementation files in the export were verified byte-for-byte against the working source. The handoff adds launch/setup/documentation tools. Provenance capture was changed to support source ZIPs without Git history.

This validates the packaged code and local execution checks. It does not establish benchmark accuracy on a different GPU, validate a fresh install of every optional appendix dependency, or replace the full dataset/model training and independent checkpoint replay. Existing reference results in the Excel workbook remain prior local measurements. First-run downloads require reachable external hosts.

Run `python tools/verify_package.py` after extraction. The manifest intentionally excludes future runtime outputs. Run the documented GPU environment check and smoke test on the office machine before starting a benchmark recipe.
