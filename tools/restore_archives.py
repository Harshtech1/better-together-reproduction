"""Restore checksum-verified historical trainer sources supplied with the handoff."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def restore(root=ROOT):
    source = root / "resources/archived_trainers"
    if not source.is_dir():
        # The working research checkout already keeps these in results/.
        if (root / "results/reproduction/provenance/sources").is_dir():
            return 0
        raise FileNotFoundError(f"Archived trainer resources are missing: {source}")
    destination = root / "results/reproduction/provenance/sources"
    files = list(source.glob("*.py"))
    if not files:
        raise ValueError("No archived trainer sources were packaged")
    for path in files:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != path.stem:
            raise ValueError(f"Archive checksum mismatch: {path.name}")
        target = destination / path.name
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"Conflicting runtime archive: {target}")
    destination.mkdir(parents=True, exist_ok=True)
    for path in files:
        target = destination / path.name
        if not target.exists():
            target.write_bytes(path.read_bytes())
    return len(files)


if __name__ == "__main__":
    print(f"Verified and restored {restore()} archived Python sources")
