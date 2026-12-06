# Better Together: Reproduction

### Leveraging Unpaired Multimodal Data for Stronger Unimodal Models

Reproduction and controlled extensions of **Better Together: Leveraging Unpaired Multimodal Data for Stronger Unimodal Models**.

**Original paper authors:** Sharut Gupta, Shobhita Sundaram, Chenyu Wang, Stefanie Jegelka, and Phillip Isola.

**Affiliations:** MIT CSAIL and TU Munich. **Evaluated version:** arXiv:2510.08492v1, October 2025.

[Paper](https://arxiv.org/abs/2510.08492v1) · [Authors' project page](https://unpaired-multimodal.github.io/) · [Authors' code](https://github.com/Sharut/Unpaired-Multimodal-Learning/) · [Results workbook](reference_results/professor-validation/Better_Together_Results_and_Extensions.xlsx) · [GPU run guide](docs/professor/RUN_GUIDE.md)

> **Project status:** Partial reproduction with exploratory extensions. This independent project contains local reproduction workflows and evaluations built on the authors' code. Numerical agreement varies across benchmarks, and full reproduction of every paper experiment remains incomplete.

## Overview

The paper asks whether unpaired data from an auxiliary modality can improve representations for a target modality. Its **Unpaired Multimodal Learner (UML)** shares model parameters across modalities during training and evaluates the resulting representation on a unimodal downstream task. Image and text examples do not require instance-level pairing.

This repository provides:

- **Baseline reproduction:** target-only and UML comparisons with explicit configurations, validation selection, and held-out test scores.
- **Reproducibility checks:** published split identities, pinned pretrained encoders, source hashes, per-seed results, and independent checkpoint replay.
- **Controlled extensions:** support-image prototypes combined with UML scores, reserved-query evaluation, and transfer/control studies.
- **Portable execution:** six experiment recipes, an environment check, an offline smoke test, and a single-GPU launcher.

![Overview of unpaired multimodal learning from the original authors' repository](assets/teaser.jpg)

*Illustration from the original authors' repository. The published UML method and this project's experimental extensions are evaluated separately.*

## Reproduction results

These completed **validation-search** comparisons come from the saved results workbook. Local accuracy is the mean ± sample standard deviation across three seeds. The gap is **local minus paper**, in percentage points (pp). Paper values follow the evaluated v1 experiment definitions; visual comparisons also use the expanded method rows in its appendix.

| Dataset | Regime | Method | Paper (%) | Local (%) ± SD | Gap (pp) |
|---|---|---|---:|---:|---:|
| Oxford Pets | 1-shot | Target-only baseline | 63.51 | 64.90 ± 1.76 | +1.39 |
| Oxford Pets | 1-shot | UML | 68.92 | 68.07 ± 0.74 | -0.85 |
| Oxford Pets | 1-shot | Text-initialized UML | 73.59 | 71.53 ± 1.74 | -2.06 |
| Oxford Pets | 2-shot | Target-only baseline | 75.32 | 75.91 ± 3.56 | +0.59 |
| Oxford Pets | 2-shot | UML | 79.44 | 78.85 ± 3.75 | -0.59 |
| Oxford Pets | 2-shot | Text-initialized UML | 81.41 | 80.87 ± 2.88 | -0.54 |
| DTD | 1-shot | Target-only baseline | 36.60 | 34.77 ± 1.06 | -1.83 |
| DTD | 1-shot | UML | 38.93 | 39.74 ± 1.52 | +0.81 |
| DTD | 1-shot | Text-initialized UML | 42.04 | 40.98 ± 0.59 | -1.06 |
| DTD | 2-shot | Target-only baseline | 47.75 | 48.13 ± 3.41 | +0.38 |
| DTD | 2-shot | UML | 50.99 | 50.63 ± 3.28 | -0.36 |
| DTD | 2-shot | Text-initialized UML | 53.25 | 51.75 ± 3.01 | -1.50 |
| DTD | 4-shot | Target-only baseline | 59.69 | 59.36 ± 1.39 | -0.33 |
| DTD | 4-shot | UML | 61.58 | 60.64 ± 1.82 | -0.94 |
| DTD | 4-shot | Text-initialized UML | 62.43 | 62.63 ± 1.21 | +0.20 |
| MUStARD | Table 1 | Target-only baseline | 59.66 | 59.18 ± 1.11 | -0.48 |
| MUStARD | Table 1 | UML | 63.28 | 56.52 ± 3.32 | -6.76 |
| CMU-MOSI | Table 1 | Target-only baseline | 56.17 | 48.35 ± 1.02 | -7.82 |
| CMU-MOSI | Table 1 | UML | 58.16 | 55.15 ± 1.05 | -3.01 |

**Interpretation.** Several Oxford Pets and DTD results are numerically close to the paper. MUStARD's UML result remains below both the paper and the local target-only baseline. CMU-MOSI recovers a local UML improvement but remains below the published absolute accuracies. There is no prespecified universal tolerance that turns these differences into a blanket reproduction pass.

The [CSV comparison](reference_results/baseline_comparison.csv) contains all 19 rows. The [Excel workbook](reference_results/professor-validation/Better_Together_Results_and_Extensions.xlsx) includes the 57 individual baseline seed records, extension comparisons, charts, modality descriptions, coverage, and remaining work. These are saved measurements from the original workstation. New runs write new evidence; the workbook does not update automatically.

### Coverage of the main comparisons

| Experiment scope | Recorded progress | Remaining work |
|---|---|---|
| Frozen DINOv2/OpenLLaMA visual pilots | Nine public datasets at 1, 2, and 4 shots | Fixed settings differ from full validation search |
| Full validation search for those visual comparisons | Oxford Pets at 1/2 shots; DTD at 1/2/4 shots | Remaining dataset/shot searches |
| Public MultiBench validation searches | MUStARD and CMU-MOSI | Remaining public searches and investigation of discrepancies |
| Full paper and appendices | Additional implementations and local measurements are documented | Outstanding runs, audits, and access-dependent experiments |

The workbook's **Paper Coverage** sheet gives the broader inventory. Implemented code, completed training, and independently verified paper reproduction are distinct milestones.

## Experimental extension: UML with image prototypes

The main extension combines an existing UML classifier with class prototypes estimated exclusively from labeled support-image embeddings. Each score vector is centered across classes and L2-normalized before an equal-weight sum. The UML weights are unchanged, and inference uses only the target image.

**Code:** [`reproduction/prototypes.py`](reproduction/prototypes.py) · **Recorded protocol:** [`prototype_trial.json`](reproduction/prototype_trial.json) · **Independent audit:** [`prototype_audit.py`](reproduction/prototype_audit.py)

| Evaluation | UML accuracy | UML + prototype | Paired gain | 95% interval for gain |
|---|---:|---:|---:|---:|
| Nine datasets, official one-shot pilot splits | 50.65% | 51.56% | +0.92 pp | [+0.29, +1.56] pp |
| New supports and reserved queries in the same nine datasets | 51.25% | 52.23% | +0.98 pp | [+0.28, +1.76] pp |

These are macro averages giving each dataset equal weight, with three seeds per dataset. Intervals use the recorded paired bootstrap over datasets. Both gains fall short of the recorded **at least +1 pp** criterion, despite positive lower interval bounds. The reserved-query study uses familiar datasets with new supports and queries. Transfer results are mixed, and a baseline improvement does not by itself establish literature novelty.

Controls include the prototype alone, image-only classifiers, and a matched-projection image-only classifier. See the [extension assessment](docs/professor/EXTENSIONS.md) for the decision rule, controls, transfer studies, and limitations.

## Installation

Use **Linux**, **Python 3.11+**, Git, curl, and an NVIDIA GPU for benchmark training. Python 3.12 is a suggested starting point for a new environment. GPU memory and runtime depend on the experiment.

```bash
git clone https://github.com/Harshtech1/better-together-reproduction.git
cd better-together-reproduction

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install a matching **PyTorch and torchvision** pair for your GPU driver using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the project dependencies and check the environment:

```bash
python -m pip install -r requirements.txt
python tools/verify_package.py
python tools/check_environment.py --device cuda
python tools/smoke_test.py --device cuda
```

The smoke test exercises the extension on synthetic inputs and downloads nothing. It verifies basic execution and correctness; it does not measure benchmark accuracy. See the [GPU run guide](docs/professor/RUN_GUIDE.md) for memory adjustments, troubleshooting, and output locations.

## Run an experiment

Start with the Oxford Pets one-shot pilot:

```bash
# Inspect the exact commands without downloading or training.
python tools/run_experiment.py prototype_oxford_pets --dry-run

# Download inputs, extract features, train baselines, evaluate, and audit.
python tools/run_experiment.py prototype_oxford_pets --device cuda
```

For the primary nine-dataset extension comparison:

```bash
python tools/run_experiment.py prototype_nine_datasets --device cuda
```

| Recipe | Scope |
|---|---|
| `prototype_oxford_pets` | One-shot Oxford Pets pilot, three seeds, baseline controls and prototype readout |
| `prototype_nine_datasets` | Same one-shot pilot protocol across nine public datasets |
| `prototype_reserved_queries` | Nine-dataset pilot plus the recorded reserved-query evaluation |
| `paper_oxford_pets_one_shot` | Full one-shot validation search and prototype readout on Oxford Pets |
| `paper_dtd_four_shot` | Full four-shot validation search and prototype readout on DTD |
| `paper_mosi` | CMU-MOSI validation search, checkpoint replay, and paired inference |

Recipes are explicit JSON files in [`experiments/`](experiments). The `pilot` and `paper` profiles use different model-selection budgets and should be compared separately. Run one recipe at a time in a source folder. Rerunning reuses compatible completed artifacts; an unfinished fit may restart its current candidate.

New results are written under `results/reproduction/`, including the generated `report.md`, saved configurations, checkpoints, and prediction checks. Launcher logs are under `results/handoff/`.

### Data and model preparation

Recipes download inputs from their recorded sources and use pinned encoder and split revisions defined in [`reproduction/assets.py`](reproduction/assets.py). The nine public visual benchmarks are Oxford Pets, DTD, Caltech101, Oxford Flowers, UCF101, FGVC Aircraft, Stanford Cars, Food101, and SUN397.

Datasets, pretrained weights, generated feature caches, and trained checkpoints are not stored in Git. First runs need internet access and additional disk space. Advanced MIMIC and original ImageNet experiments have separate access requirements and are outside the starter recipes.

## Repository structure

```text
better-together-reproduction/
├── reproduce.py                # Full research command-line interface
├── experiments/                # Explicit experiment recipes
├── reproduction/               # Trainers, extensions, evaluation and audit modules
├── vision_language/            # Upstream vision-language implementation and descriptions
├── MultiBench/                 # Upstream multimodal benchmark implementation
├── tools/                      # Portable launcher, environment and integrity checks
├── tests/                      # Protocol, training and audit regression tests
├── docs/professor/              # Run guide, code map and extension assessment
├── reference_results/          # Saved workbook and comparison summaries
├── resources/archived_trainers/ # Exact historical Python source snapshots
├── requirements.txt            # Core dependency entry point
├── SOURCE_INFO.json            # Export origin and source provenance
└── PACKAGE_MANIFEST.json        # SHA-256 file-integrity manifest
```

Read the [code map](docs/professor/CODE_MAP.md) to locate each implementation. Existing module paths and archived source identities are retained to support reproducibility. The launcher restores required historical trainers automatically; direct research CLI use on a new checkout should begin with `python tools/restore_archives.py`.

## Validation and reproducibility

```bash
python -m unittest discover -s tests
```

The packaged-source validation completed **93 passing tests and one optional paper-PDF test skip**. CPU and local GPU extension smoke checks passed. These checks used the existing workstation Python environment; full training and a fresh dependency installation on a different GPU machine remain to be validated. See the [validation record](docs/professor/VALIDATION.md) for the exact scope.

Baseline selection uses validation data. Saved test counts, source/configuration hashes, and independent prediction checks support inspection of the measurements. Hardware and software changes may affect numerical results. Preserve generated provenance and per-seed outputs when reporting a new run.

## Documentation

| Resource | Contents |
|---|---|
| [Run guide](docs/professor/RUN_GUIDE.md) | GPU setup, execution, recovery and troubleshooting |
| [Code map](docs/professor/CODE_MAP.md) | Baseline, extension and audit entry points |
| [Extension assessment](docs/professor/EXTENSIONS.md) | Algorithms, controls and scientific interpretation |
| [Results workbook](reference_results/professor-validation/Better_Together_Results_and_Extensions.xlsx) | Paper comparisons, seed evidence, charts and coverage |
| [Baseline CSV](reference_results/baseline_comparison.csv) | All 19 validation-search method comparisons |
| [Historical experiment guide](README-experiment-reference.md) | Additional commands and original workstation context |

## Citation and attribution

Please cite the original paper when using its method or implementation:

```bibtex
@article{gupta2025better,
  title         = {Better Together: Leveraging Unpaired Multimodal Data for Stronger Unimodal Models},
  author        = {Gupta, Sharut and Sundaram, Shobhita and Wang, Chenyu and Jegelka, Stefanie and Isola, Phillip},
  journal       = {arXiv preprint arXiv:2510.08492},
  year          = {2025},
  eprint        = {2510.08492},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2510.08492}
}
```

This reproduction starts from upstream commit `5e91adec3762ad515b6d9b98c723c33a43b0b680` and includes local implementation changes, audits, and extensions. Attribute the published method to the paper's authors and identify results from this repository as local reproduction measurements.

### Licensing

See [`THIRD_PARTY.md`](THIRD_PARTY.md). The upstream checkout used here has no root license file, and this repository does not grant a new license over that code. Existing component notices are retained. Datasets, model weights, and dependencies have their own terms; public availability does not establish unrestricted reuse rights.
