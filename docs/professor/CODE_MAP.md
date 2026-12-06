# Code map for review

The source implementations retain their existing module paths. Training and feature identities include source hashes, so moving or rewriting scientific modules solely for appearance could invalidate comparisons. Organization is provided through explicit recipes, a single portable launcher and this map.

| Component | Start reading here | Responsibility |
|---|---|---|
| Portable experiment launcher | `tools/run_experiment.py`, `experiments/*.json` | Ordered subprocesses, logs, stop on failure, single-run lock |
| Full CLI | `reproduce.py` | All research command definitions and argument defaults |
| Downloads | `reproduction/assets.py` | Pinned encoder revisions, split revision, checksummed data |
| Feature extraction | `reproduction/features.py`, `llama_stream.py` | DINOv2 image embeddings, streamed OpenLLaMA text embeddings |
| Frozen baseline and UML | `reproduction/vision.py` | Probe construction, validation grid, initialization, fitting |
| Multi-dataset execution | `reproduction/suite.py` | Completed-result checks and sequential dataset runs |
| Main extension | `reproduction/prototypes.py` | Support prototypes, normalized score combination, predictions |
| Extension validation | `reproduction/prototype_audit.py`, `prototype_report.py` | Independent consistency checks, paired aggregation, intervals |
| Reserved-query extension | `reproduction/prototype_holdout.py`, `holdout_audit.py` | Recorded split assignment, training, independent replay |
| Multimodal baseline | `reproduction/multibench.py`, `replay.py`, `MultiBench/` | Table 1 training and archived runner selection |
| Baseline audit | `reproduction/audit.py` | Checkpoint replay and validation-selection verification |
| Reporting | `reproduction/report.py`, `coverage.py` | Tables, graphs and completion counts from saved evidence |
| Provenance | `reproduction/provenance.py`, `common.py` | Source hashes, runtime identity, atomic file writes and locks |
| Authors' implementation | `vision_language/`, `MultiBench/` | Upstream modules, including documented local fixes |
| Historical trainer sources | `resources/archived_trainers/` | Immutable source snapshots with SHA-256 filenames |
| Tests | `tests/test_reproduction.py`, `test_shift_reproduction.py`, `test_handoff.py` | Protocol, leakage, prediction, recovery and handoff checks |

Review the scientific code in this order: `vision.py`, `prototypes.py`, `prototype_trial.json`, `prototype_audit.py`, then `prototype_report.py`. Review `prototype_holdout.py` and its protocol for the follow-up evaluation.

`SOURCE_INFO.json` lists the upstream commit and hashes of copied working files. This package includes local modifications and is not a pristine upstream release. `PACKAGE_MANIFEST.json` verifies the exported files. Generated features, trained checkpoints and data downloads go under ignored runtime directories.

The previous experiment guide is preserved at the package root as `README-experiment-reference.md`; its workstation-specific paths and historical status should not be treated as fresh-run instructions. `environment.yml` is also historical. Use `requirements.txt` and the GPU run guide for the portable workflow.
