"""Keep sources, the installed package list, and data checksums with the results."""
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

from .common import MULTI, OUT, ROOT, VISION, atomic_write, file_hash, save_json, status


def record():
    dest = OUT / "provenance"
    sources = [ROOT/"reproduce.py", ROOT/"requirements-reproduction.txt",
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
    commit = subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    save_json(dest/"environment.json", dict(sha=commit, sources=files, python=sys.version, arch=platform.machine(),
                                            torch=str(torch.__version__),cuda=torch.version.cuda,
                                            packages_sha256=file_hash(dest/"packages.txt")))
    status(f"Recorded {len(files)} source files and the installed environment")
