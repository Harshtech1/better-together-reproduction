"""Replay completed public paper-grid reports as they appear during long training runs."""
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from .coverage import PUBLIC_VISION, methods_for


def paper_jobs():
    for ds in ("mustard", "mosi", "ur_funny", "mosei"):
        yield f"{ds}-paper-x-100-0_1_2.json", ["audit-multibench", "--dataset", ds, "--profile", "paper"]
    for ds in PUBLIC_VISION:
        for shots in (1, 2, 4):
            methods = "_".join(methods_for(shots))
            name = f"{ds}-{shots}shot-paper-12800-{methods}-1_2_3.json"
            yield name, ["audit-table2", "--datasets", ds, "--shots", str(shots), "--profile", "paper"]


def verified_reports(root):
    verified = set()
    for path in (root/"checks"/"multibench").glob("*/summary.json"):
        audit = json.loads(path.read_text())
        if (audit["success"] and audit["matched"] == audit["checkpoints"] == 6
                and (path.parent/"per-checkpoint.csv").is_file()):
            verified.add((path.parent.name + ".json", audit["report_sha256"]))
    for path in (root/"checks"/"table2").glob("*/summary.json"):
        audit = json.loads(path.read_text())
        if (audit["profile"] == "paper" and audit["success"] and
                audit["matched"] == audit["checkpoints"] == audit.get("verified_selections")
                and (path.parent/"per-checkpoint.csv").is_file() and (path.parent/"validation-candidates.csv").is_file()):
            verified.update(audit.get("report_sha256s", {}).items())
    return verified


def ready_reports(root):
    ready = {}
    for name, args in paper_jobs():
        path = root/"reports"/name
        if path.is_file():
            ready[name, hashlib.sha256(path.read_bytes()).hexdigest()] = args
    return ready


def run(wait=False):
    repo = Path(__file__).resolve().parents[1]
    root = repo/"results"/"reproduction"
    total = sum(1 for _ in paper_jobs())
    failed = set()
    cli = [sys.executable, "-u", "reproduce.py"]
    while True:
        ready = ready_reports(root)
        verified = verified_reports(root)
        changed = False
        for key, args in ready.items():
            if key in verified or key in failed:
                continue
            print(f"Checking {key[0]}", flush=True)
            result = subprocess.run([*cli, *args], cwd=repo)
            if result.returncode or key not in verified_reports(root):
                print(f"Replay requires attention for {key[0]} ({key[1]})", flush=True)
                failed.add(key)
            else:
                changed = True
        if changed:
            subprocess.run([*cli, "report"], cwd=repo, check=True)
        if len(ready) == total or not wait:
            break
        units = ("better-together-fewshot-grids", "better-together-public-tables", "better-together-benchmarks",
                 "better-together-oxford-grid", "better-together-mustard",
                 "better-together-mosi-retry", "better-together-ur_funny-retry", "better-together-mosei-retry")
        if not any(subprocess.run(["systemctl", "--user", "is-active", "--quiet", u]).returncode == 0 for u in units):
            # A final report can be committed between the directory scan and its producer exiting.
            if ready.keys() != ready_reports(root).keys():
                continue
            raise SystemExit(f"Training services exited with {len(ready)}/{total} paper-grid reports available")
        time.sleep(30)
    ready = ready_reports(root)
    missing = ready.keys() - verified_reports(root)
    print(f"Verified {len(ready) - len(missing)}/{len(ready)} completed reports across {total} planned comparisons", flush=True)
    if missing:
        raise SystemExit("Reports requiring replay: " + ", ".join(sorted(name for name, _ in missing)))


def prototype_progress(root):
    from .prototypes import PROTOCOL, source_report
    protocol_digest = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    verified = verified_reports(root)
    ready, checked = [], []
    for ds in PUBLIC_VISION:
        for shots in (1,2,4):
            source = source_report(root, ds, shots, "paper")
            if not source.is_file():
                continue
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if (source.name, digest) not in verified:
                continue
            folder = root / "prototypes/paper" / ds / f"{shots}shot"
            summary = folder / "summary.json"
            inputs = json.loads(summary.read_text())["inputs"] if summary.is_file() else {}
            if (inputs.get("source_report_sha256") == digest and inputs.get("protocol_sha256") == protocol_digest and
                    (folder / "per-seed.csv").is_file() and (folder / "predictions.pt").is_file()):
                checked.append((ds, shots))
            else:
                ready.append((ds, shots))
    return ready, checked


def prototype_audit_current(root, cells):
    from .common import file_hash
    folder = root / "checks/prototypes/paper"
    if not (folder / "summary.json").is_file() or not (folder / "per-dataset-shot.csv").is_file():
        return not cells
    with (folder / "per-dataset-shot.csv").open(newline="") as stream:
        checked = {(r["dataset"], int(r["shots"])): r["summary_sha256"] for r in csv.DictReader(stream)}
    return (json.loads((folder / "summary.json").read_text())["dataset_shot_cells"] == len(cells)
            and set(cells) == set(checked)
            and all(file_hash(root / "prototypes/paper" / ds / f"{s}shot/summary.json") == digest
                    for (ds,s),digest in checked.items()))


def follow_prototypes(wait=False):
    from .common import OUT, run_lock
    from .prototype_audit import run as audit
    from .prototypes import run as score
    from .report import report
    total = len(PUBLIC_VISION) * 3
    with run_lock(OUT / "checks/prototype-follow"):
        while True:
            ready, checked = prototype_progress(OUT)
            for ds, shots in ready:
                score([ds], [shots], "paper", "cuda")
            cells = ready + checked
            count = len(cells)
            existing = sum(1 for _ in (OUT / "prototypes/paper").glob("*/*shot/summary.json"))
            if count and existing == count and not prototype_audit_current(OUT, cells):
                audit("paper")
                report()
            if count == total or not wait:
                return
            producers = ("better-together-paper-checks", "better-together-fewshot-grids", "better-together-public-tables")
            if not any(subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode == 0 for unit in producers):
                if prototype_progress(OUT) != (ready, checked):
                    continue
                raise SystemExit(f"Training and replay services exited with {count}/{total} verified prototype comparisons")
            time.sleep(30)
