"""Verify the immutable files in an exported professor package (standard library only)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = ROOT / "PACKAGE_MANIFEST.json"
    if not manifest.is_file():
        raise SystemExit("Run this check inside the exported package, which contains PACKAGE_MANIFEST.json")
    files = json.loads(manifest.read_text())["files"]
    failures = []
    for name, expected in files.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(name)
    if failures:
        raise SystemExit("Missing or changed packaged files:\n" + "\n".join(failures))
    print(f"PASS {len(files)} packaged files match SHA-256 manifest. Runtime outputs are outside this manifest.")


if __name__ == "__main__":
    main()
