"""Export a portable, allowlisted source tree and ZIP without datasets or checkpoints."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "Better-Together-Professor-Package"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT.parent / NAME)
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists() or dest.with_suffix(".zip").exists():
        parser.error("Destination or ZIP already exists. Choose a new --destination to preserve prior packages.")
    if dest == ROOT or ROOT in dest.parents:
        parser.error("Choose an export directory outside the working repository")
    dest.mkdir(parents=True)
    originals = {}

    def copy(path, relative=None):
        relative = relative or path.relative_to(ROOT)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        originals[str(relative)] = sha(path)

    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).decode().split("\0")
    for name in tracked:
        if not name or name in {".gitignore", "README.md"}:
            continue
        path = ROOT / name
        if path.is_file() and path.suffix not in {".log", ".pyc", ".pyo"}:
            copy(path)
    for folder in ("reproduction", "tests", "tools", "experiments", "docs/professor"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".json", ".csv", ".md", ".txt"}:
                copy(path)
    for name in ("reproduce.py", "requirements-reproduction.txt", "requirements.txt"):
        copy(ROOT / name)
    copy(ROOT / "README.md", "README-experiment-reference.md")
    copy(ROOT / "docs/professor/PACKAGE_README.md", "README.md")
    copy(ROOT / "docs/professor/THIRD_PARTY.md", "THIRD_PARTY.md")
    archives = ROOT / "results/reproduction/provenance/sources"
    for path in sorted(archives.glob("*.py")):
        if sha(path) != path.stem:
            raise ValueError(f"Historical source checksum mismatch: {path.name}")
        copy(path, Path("resources/archived_trainers") / path.name)
    required = ("e34348785b55e3a9ebf6b41d582f23f5e36a4e7abd57d2faa7752acb7ba2c426",
                "c4df0f9d7d5702b526670d44ccd65926049658472d0ff356588346aaf7bca9c7",
                "2b1b9d9fa3415bce11312a3ec827e4bf1d19c32547996ed81e29575e8fbb6d6e")
    for digest in required:
        if not (dest / "resources/archived_trainers" / f"{digest}.py").is_file():
            raise FileNotFoundError(f"Required trainer archive missing: {digest}")
    evidence = [
        "professor-validation/Better_Together_Results_and_Extensions.xlsx",
        "prototypes/comparisons.csv", "prototypes/datasets.csv",
        "prototype-holdout/comparisons.csv", "prototype-holdout/datasets.csv",
        "prototype-holdout/decision.json", "prototype-holdout/paired-seeds.csv",
    ]
    for name in evidence:
        copy(ROOT / "results/reproduction" / name, Path("reference_results") / name)
    copy(ROOT / "results/reproduction/professor-validation/baseline_comparison.csv",
         "reference_results/baseline_comparison.csv")
    (dest / ".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n.venv/\nvenv/\n.env\n.env.*\n.env/\n"
        "results/\nvision_language/data/\nvision_language/indices/\nMultiBench/data_files/\n"
        "*.log\n*.pt\n*.pth\n*.safetensors\n*.zip\n.DS_Store\nwandb/\n"
    )
    source = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  upstream_url="https://github.com/Sharut/Unpaired-Multimodal-Learning/",
                  upstream_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                  paper="https://arxiv.org/abs/2510.08492v1",
                  source_files_sha256=originals,
                  note="Current working source including local reproduction and extension changes. No datasets, model weights, Git history, or local environment.")
    (dest / "SOURCE_INFO.json").write_text(json.dumps(source, indent=2) + "\n")
    files = {str(p.relative_to(dest)): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    (dest / "PACKAGE_MANIFEST.json").write_text(json.dumps(dict(algorithm="sha256", files=files), indent=2) + "\n")
    archive = dest.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as output:
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                output.write(path, Path(dest.name) / path.relative_to(dest))
    checksum = archive.with_suffix(".zip.sha256")
    checksum.write_text(f"{sha(archive)}  {archive.name}\n")
    print(f"Folder: {dest}\nZIP: {archive}\nSHA-256: {checksum}\nFiles: {len(files)+1}; ZIP bytes: {archive.stat().st_size}")


if __name__ == "__main__":
    main()
