"""Paths, immutable run identities, and crash-safe local artifacts."""
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "reproduction"
DOWNLOADS = OUT / "downloads"
VISION = ROOT / "vision_language"
MULTI = ROOT / "MultiBench"
UPSTREAM = "5e91adec3762ad515b6d9b98c723c33a43b0b680"


def file_version(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=100)
def _versioned_hash(path, version):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_hash(path):
    path = Path(path)
    while True:
        version = file_version(path)
        digest = _versioned_hash(path, version)
        if version == file_version(path):
            return digest


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]


def environment(device):
    import torch
    return dict(python=platform.python_version(), platform=platform.machine(),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                upstream=UPSTREAM)


def resolve_device(name):
    import torch
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process. Run on the GPU host or select --device cpu.")
    return device


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix=".partial-") as tmp:
        temp = Path(tmp.name)
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, obj):
    atomic_write(path, lambda f: f.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"))


def save_tensor(path, obj):
    import torch
    def write(temp):
        with temp.open("wb") as target:
            torch.save(obj, target)
    atomic_write(path, write)


@contextlib.contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def status(msg):
    print(msg, flush=True)
