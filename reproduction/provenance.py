"""Keep sources, the installed package list, and data checksums with the results."""
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

from .common import MULTI, OUT, ROOT, VISION, atomic_write, file_hash, fingerprint, save_json, status


def record():
    dest = OUT / "provenance"
    current = dest / "environment.json"
    def archive_manifest(info):
        snapshot = dest / "snapshots" / fingerprint(info)
        if not (snapshot / "environment.json").is_file():
            atomic_write(snapshot / "packages.txt", lambda p: p.write_bytes((dest / "packages.txt").read_bytes()))
            save_json(snapshot / "environment.json", info)
    if current.exists() and (dest / "packages.txt").exists():
        archive_manifest(json.loads(current.read_text()))
    sources = [ROOT/"reproduce.py", ROOT/"requirements-reproduction.txt", ROOT/"tests/test_reproduction.py",
               ROOT/"tests/test_shift_reproduction.py", ROOT/"reproduction/bert_vision_reference.csv", VISION/"configs/finetune.yaml",
               ROOT/"reproduction/clip_reference.csv", ROOT/"reproduction/clip_finetune_reference.csv", ROOT/"reproduction/prompt_reference.csv", ROOT/"reproduction/projection_trial.json",
               ROOT/"reproduction/prototype_trial.json", ROOT/"reproduction/prototype_holdout.json", ROOT/"reproduction/prototype_audio_trial.json", ROOT/"reproduction/audio_capacity_trial.json",
               ROOT/"reproduction/backbone_reference.csv", ROOT/"reproduction/language_reference.csv", ROOT/"reproduction/gaussian_reference.csv",
               ROOT/"reproduction/geometry_reference.csv", ROOT/"reproduction/geometry_heatmap_reference.csv", ROOT/"reproduction/audio_figure_reference.csv",
               ROOT/"reproduction/decision_support_protocol.json", ROOT/"reproduction/decision_figure_reference.csv",
               ROOT/"reproduction/neuron_control_protocol.json", ROOT/"reproduction/neuron_figure_reference.csv",
               ROOT/"reproduction/imagenet_embedding_sources.json", ROOT/"reproduction/imagenet_vit_sources.json", ROOT/"reproduction/esc_image_readout_protocol.json",
               ROOT/"reproduction/esc_initialization_trial.json", ROOT/"reproduction/shift_figure_reference.csv", ROOT/"reproduction/shift_budget_protocol.json",
               ROOT/"reproduction/clip_prototype_trial.json", ROOT/"reproduction/table1_readout_trial.json",
               ROOT/"reproduction/oxford_selected_readout_trial.json", ROOT/"reproduction/oxford_table5_head.json", ROOT/"reproduction/vision_readout_transfer.json", ROOT/"reproduction/text_tuning_protocol.json",
               ROOT/"reproduction/backbone_tune_reference.csv", ROOT/"reproduction/ratio_figure_reference.csv", ROOT/"reproduction/ratio_appendix_reference.csv",
               MULTI/"models.py", MULTI/"train.py", MULTI/"main.py",
               MULTI/"datasets/affect/get_data.py", MULTI/"datasets/mimic/get_data.py"]
    sources.extend((ROOT/"reproduction").glob("*.py"))
    sources.extend((VISION/"engine").rglob("*.py"))
    sources.extend(VISION.glob("*.py"))
    files = {}
    for source in sources:
        if not source.is_file():
            continue
        key = file_hash(source)
        copy = dest / "sources" / (key + source.suffix)
        if not copy.exists():
            atomic_write(copy, lambda p, s=source: p.write_bytes(s.read_bytes()))
        files[str(source.relative_to(ROOT))] = key
    runtime = subprocess.check_output([sys.executable,"-m","pip","--disable-pip-version-check","freeze","--all"],text=True)
    atomic_write(dest/"packages.txt", lambda p:p.write_text(runtime))
    # A source ZIP has no Git metadata. Do not accidentally record a parent
    # repository's commit when the ZIP is extracted inside another checkout.
    commit = None
    if (ROOT / ".git").exists():
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    info = dict(sha=commit, sources=files, python=sys.version, arch=platform.machine(),
                torch=str(torch.__version__),cuda=torch.version.cuda,
                packages_sha256=file_hash(dest/"packages.txt"))
    paper = ROOT.parent / "Stronger Unimodal Models.pdf"
    if paper.is_file():
        info["paper_pdf"] = dict(filename=paper.name, sha256=file_hash(paper), version="2510.08492v1")
    archive_manifest(info)
    save_json(current, info)
    status(f"Recorded {len(files)} source files and the installed environment")
