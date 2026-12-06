# Better Together — reproduction and extension review

A source package for reviewing and rerunning our implementation of **Better Together: Leveraging Unpaired Multimodal Data for Stronger Unimodal Models**, Gupta et al. This is a research reproduction with experimental extensions. The published method belongs to the paper's authors.

[Paper, evaluated v1](https://arxiv.org/abs/2510.08492v1) · [Authors' repository](https://github.com/Sharut/Unpaired-Multimodal-Learning/) · [GPU setup and run guide](docs/professor/RUN_GUIDE.md) · [Extension explanation](docs/professor/EXTENSIONS.md) · [Code map](docs/professor/CODE_MAP.md)

[Handoff validation record](docs/professor/VALIDATION.md): the extracted package passed 93 tests, with one optional paper-PDF test skipped. CPU and local-GPU extension smoke checks passed. Full benchmark training on the receiving machine remains to be run.

## Start here

Use Linux, Python 3.11 or newer (3.12 recommended for a new environment), Git, curl, and an NVIDIA GPU for benchmark training. Create a fresh environment inside this folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install **torch and torchvision together**, selecting a CUDA build suitable for the machine using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then run:

```bash
python -m pip install -r requirements.txt
python tools/verify_package.py
python tools/check_environment.py --device cuda
python tools/smoke_test.py --device cuda
python -m unittest discover -s tests
python tools/run_experiment.py prototype_oxford_pets --dry-run
python tools/run_experiment.py prototype_oxford_pets --device cuda
```

The last command downloads public Oxford Pets inputs and pinned encoders, extracts features, trains three seeds of each baseline/control, applies the fixed prototype extension, independently checks the results, and writes a report. The first run needs internet and substantial disk space for pretrained models and generated caches. It is a benchmark run, not the short synthetic smoke test.

## Layout

```text
experiments/                  Explicit JSON recipes for single-GPU experiments
tools/                        Launcher, environment check, smoke check, ZIP verification
reproduction/                 Reproduction trainers, extensions, audits, fixed protocols
vision_language/              Authors' vision-language implementation and descriptions
MultiBench/                   Authors' multimodal benchmark implementation
tests/                        Protocol, training and audit regression tests
docs/professor/               Setup, code map, scientific scope, review checklist
resources/archived_trainers/  Exact historical source snapshots, named by SHA-256
reference_results/            Existing professor workbook and extension summary evidence
requirements.txt              Portable core dependency entry point
reproduce.py                  Full research CLI
SOURCE_INFO.json              Upstream identity and exported-source hashes
PACKAGE_MANIFEST.json         Integrity manifest for this package
results/                      Created by your new runs, excluded from Git
```

## What to review

Start with [`reproduction/prototypes.py`](reproduction/prototypes.py) and its [recorded protocol](reproduction/prototype_trial.json). The method combines UML classifier scores with image prototypes constructed from labeled support images. Inference still uses only the target image. This does not introduce a new input modality.

The original nine-dataset, one-shot pilot improved macro accuracy from **50.65% to 51.56%**, a **+0.92 percentage-point** gain. It did **not** reach the recorded minimum improvement of 1 point. Transfer results are mixed. See [the extension assessment](docs/professor/EXTENSIONS.md) before describing it as successful novelty.

The [Excel report](reference_results/professor-validation/Better_Together_Results_and_Extensions.xlsx) is a frozen summary of prior local experiments. New runs write their own evidence under `results/`; the workbook does not update automatically. The package contains source and selected reference summaries. Model checkpoints, datasets and the original Python environment are not included.

For the nine-dataset primary endpoint, use `prototype_nine_datasets`. For the full validation search on one dataset, use `paper_oxford_pets_one_shot` or `paper_dtd_four_shot`. A one-dataset pilot checks the workflow; it does not reproduce the nine-dataset claim or the entire paper.

## Attribution and sharing

See [THIRD_PARTY.md](THIRD_PARTY.md). The source checkout has no root license file. Existing component notices are retained. Public redistribution permission needs to be resolved with the upstream authors before a public GitHub release. The package contains no Git remote or Git history. [GitHub handoff instructions](docs/professor/SHARING.md) describe creating your own repository.

The complete earlier experiment guide is preserved in [README-experiment-reference.md](README-experiment-reference.md). It includes workstation-specific scheduling and historical status. Use the portable recipes above for a new machine.
