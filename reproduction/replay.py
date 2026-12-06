"""Resume an interrupted MultiBench sweep with its original local runner."""
import hashlib
import re
from pathlib import Path
from types import ModuleType

from .common import OUT


def training_source(dataset, profile):
    # These exact trainers generated the existing grids. Reuse the archived code for new fits as well.
    versions = ["e34348785b55e3a9ebf6b41d582f23f5e36a4e7abd57d2faa7752acb7ba2c426"]
    if dataset == "mustard" and profile == "paper":
        versions.insert(0, "c4df0f9d7d5702b526670d44ccd65926049658472d0ff356588346aaf7bca9c7")
    for digest in versions:
        if (OUT / "provenance/sources" / (digest + ".py")).is_file():
            return digest
    return hashlib.sha256(Path(__file__).with_name("multibench.py").read_bytes()).hexdigest()


def archived_trainer(name, digest):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Expected a full lowercase SHA-256 source digest")
    path = OUT / "provenance" / "sources" / f"{digest}.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"Archived source checksum mismatch in {path}")
    module = ModuleType("reproduction.archived_" + name)
    module.__file__ = str(path)
    module.__package__ = "reproduction"
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def archived_multibench(digest):
    return archived_trainer("multibench",digest)


def original_joint_trainer():
    # Existing Table 20 and 28 candidates include the full trainer file hash in their identities.
    digest = "2b1b9d9fa3415bce11312a3ec827e4bf1d19c32547996ed81e29575e8fbb6d6e"
    if (OUT/"provenance/sources"/(digest+".py")).is_file():
        return archived_trainer("finetune_ratio",digest)
    from . import finetune_ratio
    return finetune_ratio
