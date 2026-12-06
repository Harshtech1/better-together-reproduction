"""Read the persisted experiment evidence and user-service states without starting any work."""
import json
import subprocess
from pathlib import Path


def show():
    root = Path(__file__).resolve().parents[1] / "results" / "reproduction"
    candidates = set()
    for path in (root / "multibench" / "candidates").glob("*/validation.json"):
        c = json.loads(path.read_text())["config"]
        if (c["dataset"] == "mustard" and c["implementation"] == "c4df0f9d7d5702b526670d44ccd65926049658472d0ff356588346aaf7bca9c7" and
                c["epochs"] == 100 and c["warm_modality"] in ("none", "x") and (path.parent / "model.pt").is_file()):
            candidates.add((c["method"], c["lr"], c["zdim"], c["warm_epochs"], c["seed"]))
    print(f"MUStARD paper grid: {len(candidates)}/180 completed fits")
    if (root / "reports" / "mustard-paper-x-100-0_1_2.json").exists():
        print("MUStARD validation selection and three-seed test report are complete")
    for ds in ("oxford_pets", "dtd", "caltech101", "oxford_flowers", "ucf101",
               "fgvc_aircraft", "stanford_cars", "food101", "sun397"):
        counts = []
        for shot in (1, 2, 4):
            methods = ["unimodal", "uml", "uml_init"] + (["trimmed", "capacity_control"] if shot == 1 else [])
            path = root / "reports" / f"{ds}-{shot}shot-pilot-12800-{'_'.join(methods)}-1_2_3.json"
            if path.exists():
                rows = json.loads(path.read_text())["records"]
                if {(r["seed"], r["method"]) for r in rows} == {(s, m) for s in (1,2,3) for m in methods}:
                    counts.append(str(shot))
        print(f"{ds}: completed three-seed pilot shots {', '.join(counts) if counts else 'pending'}")
    for path in sorted((root / "queue").rglob("status.json")):
        jobs = json.loads(path.read_text())
        print(f"{path.relative_to(root)}: " + ", ".join(f"{k} {v['state']}" for k, v in jobs.items() if v["state"] != "queued")
              + f" ({sum(v['state'] == 'queued' for v in jobs.values())} queued)")
    names = ("mustard", "benchmarks", "projection", "oxford-ratio", "sun-geometry", "ssl", "public-tables", "aligned")
    try:
        proc = subprocess.run(["systemctl", "--user", "is-active", *["better-together-"+n for n in names]],
                              capture_output=True, text=True)
        states = proc.stdout.splitlines()
        if len(states) == len(names):
            print("User services: " + ", ".join(f"{n} {s}" for n,s in zip(names,states)))
    except FileNotFoundError:
        pass
    print(f"Report: {root / 'report.md'}")
