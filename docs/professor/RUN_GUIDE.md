# Run on the professor's GPU machine

## Environment

Extract the ZIP and open a terminal in `Better-Together-Professor-Package`. Use a writable local filesystem. Linux is required by the locking code. Python 3.11+ is required by the standard-library and scientific-package APIs. Start with Python 3.12 when available.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Use the [PyTorch selector](https://pytorch.org/get-started/locally/) to install a compatible **torch/torchvision** pair for the NVIDIA driver and CPU architecture. A CUDA-enabled host installation is not automatically visible inside this new environment. Do not copy the original GB10 virtual environment to an x86 GPU machine.

```bash
python -m pip install -r requirements.txt
python tools/check_environment.py --device cuda
python tools/verify_package.py
python tools/smoke_test.py --device cuda
python -m unittest discover -s tests
```

The environment check imports core dependencies and executes an actual tensor operation. The smoke test runs the real prototype algorithm on synthetic inputs without downloading anything. Neither test measures benchmark accuracy. The original workstation used Python 3.13 and CUDA-enabled PyTorch on NVIDIA GB10. A new GPU/software stack may change numerical results. Each new run records its actual versions and hardware.

Memory and duration depend on GPU, dataset and download speed. No fixed minimum VRAM or completion-time guarantee has been established for arbitrary office hardware. Frozen feature extraction uses DINOv2-S/14 and a streamed OpenLLaMA-3B decoder. The launcher defaults to feature batch size 8. If memory is insufficient, retry with `--feature-batch-size 1`. CPU execution is useful for correctness checks and some frozen probes, but extracting all features on CPU can be slow. Full fine-tuning requires more memory than the starter recipes.

## Recipes

Every recipe is a readable JSON list of native `reproduce.py` commands. Run `--dry-run` to inspect all commands without performing work.

| Recipe | Purpose | Profile and scope |
|---|---|---|
| `prototype_oxford_pets` | First end-to-end extension run | Oxford Pets, 1 shot, fixed pilot settings, seeds 1/2/3 |
| `prototype_nine_datasets` | Recompute the original primary extension comparison | Nine public datasets, 1 shot, fixed pilot settings |
| `prototype_reserved_queries` | Repeat primary pilot and reserved-query extension check | All nine datasets and fresh supports from the recorded protocol |
| `paper_oxford_pets_one_shot` | Published-grid baseline comparison plus prototype readout | Oxford Pets, 1 shot, full validation search |
| `paper_dtd_four_shot` | Published-grid DTD comparison plus prototype readout | DTD, 4 shots, full validation search |
| `paper_mosi` | Table 1 CMU-MOSI search and paired replay | Target-only and UML, seeds 0/1/2 |

```bash
python tools/run_experiment.py prototype_oxford_pets --dry-run
python tools/run_experiment.py prototype_oxford_pets --device cuda
```

For the full primary extension comparison:

```bash
python tools/run_experiment.py prototype_nine_datasets --device cuda
```

Run one recipe at a time in a given source folder. The launcher holds a lock and stops when a step fails. It logs stdout/stderr and commands under `results/handoff/<recipe>-<UTC timestamp>/`. Use a persistent terminal such as tmux if available. These recipes do not require systemd services from the original workstation.

Rerun the same command after interruption. Compatible completed features and training candidates are reused by the underlying runners. An unfinished fit may restart that candidate if its implementation has no intermediate checkpoint. This is not a promise of exact-step resume for every trainer. Source, data, device or software changes can invalidate cache identities. Preserve the entire `results/` tree when moving a run, and retain its downloaded inputs.

## Files to inspect after a run

| Path under the package root | Contents |
|---|---|
| `results/reproduction/report.md` | Generated report with paper comparisons and links |
| `results/reproduction/reports/` | Baseline reports and selected configurations |
| `results/reproduction/vision/candidates/` | Selected weights and validation/test counts |
| `results/reproduction/prototypes/pilot/oxford_pets/1shot/` | Per-seed extension scores, predictions, input hashes |
| `results/reproduction/prototypes/comparisons.csv` | Paired aggregate extension comparisons |
| `results/reproduction/checks/table2/` | Independent baseline checkpoint replay |
| `results/reproduction/checks/prototypes/pilot/` | Prototype prediction and baseline consistency checks |
| `results/reproduction/provenance/` | Runtime versions, source snapshots, hashes |

The nine-dataset endpoint only has its intended interpretation when all nine datasets and three seeds are complete. Check per-dataset counts before quoting an aggregate. Accuracy is a percentage; a difference of accuracies is in percentage points. Do not combine pilot and paper profiles as if they used the same model-selection budget.

## Native CLI and advanced experiments

```bash
python tools/restore_archives.py
python reproduce.py --help
python reproduce.py prototype-trial --help
```

Restoring the packaged archives preserves the historical trainer selection. The recipe launcher does this automatically. A direct `reproduce.py` invocation should be preceded by the restore command on a new extraction.

All original research modules are included. See the code map and `README-experiment-reference.md` for CLIP, audio, ridge initialization and other appendix commands. Some advanced commands expect previously completed features, checkpoints, separately downloaded repositories or credentialed datasets. Their presence in the package does not mean every appendix workflow has been validated on a fresh office GPU. Workstation service commands such as `resume --staged` are for the original research machine; use the bounded recipes for this handoff.

## Troubleshooting

- **CUDA unavailable:** check `nvidia-smi` and the PyTorch install in the active environment. Run the environment checker again before downloading data.
- **CUDA out of memory during extraction:** lower `--feature-batch-size`. Do not change the scientific protocol, model or precision silently to make it fit.
- **Download error or checksum mismatch:** inspect the failing step's log. Preserve checksum validation; do not bypass it to accept different inputs. Downloads rely on their original public hosts being reachable.
- **Missing feature/report during a direct extension command:** run the complete corresponding recipe first. Prototype inference requires matching baseline checkpoints and official support splits.
- **Missing credentialed data:** MIMIC and original ImageNet experiments require their respective access processes. None of the six starter recipes requires those datasets.
- **Changed package hashes after an edit:** the integrity check intentionally reports this. Keep the original ZIP and record the edited source with your new run.
