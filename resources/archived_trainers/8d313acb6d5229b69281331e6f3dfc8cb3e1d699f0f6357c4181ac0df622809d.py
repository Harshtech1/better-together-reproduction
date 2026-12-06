"""Resume an interrupted MultiBench sweep with its original local runner."""
import hashlib
import re
from types import ModuleType

from .common import OUT


def archived_multibench(digest):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Expected a full lowercase SHA-256 source digest")
    path = OUT / "provenance" / "sources" / f"{digest}.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"Archived source checksum mismatch in {path}")
    module = ModuleType("reproduction.archived_multibench")
    module.__file__ = str(path)
    module.__package__ = "reproduction"
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module
