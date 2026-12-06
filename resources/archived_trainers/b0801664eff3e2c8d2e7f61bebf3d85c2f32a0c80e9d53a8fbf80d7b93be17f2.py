"""Replay completed public paper-grid reports as they appear during long training runs."""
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
                 "better-together-oxford-grid", "better-together-mustard")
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
