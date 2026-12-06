"""Read the persisted experiment evidence and user-service states without starting any work."""
import json
import hashlib
import statistics
import subprocess
from pathlib import Path


def show():
    root = Path(__file__).resolve().parents[1] / "results" / "reproduction"
    original = "c4df0f9d7d5702b526670d44ccd65926049658472d0ff356588346aaf7bca9c7"
    source = original if (root/"provenance"/"sources"/(original+".py")).is_file() else hashlib.sha256(
        Path(__file__).with_name("multibench.py").read_bytes()).hexdigest()
    candidates = set()
    for path in (root / "multibench" / "candidates").glob("*/validation.json"):
        c = json.loads(path.read_text())["config"]
        if (c["dataset"] == "mustard" and c["implementation"] == source and
                c["epochs"] == 100 and c["warm_modality"] in ("none", "x") and (path.parent / "model.pt").is_file()):
            candidates.add((c["method"], c["lr"], c["zdim"], c["warm_epochs"], c["seed"]))
    print(f"MUStARD paper grid: {len(candidates)}/180 completed fits")
    final = root / "reports" / "mustard-paper-x-100-0_1_2.json"
    if final.exists():
        rows = json.loads(final.read_text())["records"]
        means = [statistics.mean(r["test_pct"] for r in rows if r["method"] == m) for m in ("unimodal", "uml")]
        print(f"MUStARD validation-selected test accuracy: {means[0]:.2f}% target only, {means[1]:.2f}% UML")
    oxford = set()
    trainer = hashlib.sha256(Path(__file__).with_name("vision.py").read_bytes()).hexdigest()
    for path in (root/"vision"/"candidates").glob("*/validation.json"):
        c = json.loads(path.read_text())["config"]
        if (c["dataset"]=="oxford_pets" and c["shots"]==1 and c["max_steps"]==12800 and c["implementation"]==trainer
                and c["seed"] in (1,2,3) and c["environment"]["device"]!="cpu" and (path.parent/"model.pt").is_file()):
            oxford.add(tuple(c[k] for k in ("method","seed","lr","wd","batch_size","learn_scale","alpha","text_shots")))
    print(f"Oxford Pets 1-shot validation grid: {len(oxford)}/1587 current-runner fits")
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
    trials = sorted((root/"projection").glob("*/summary.json"))
    print(f"Ridge initialization: {len(trials)}/9 three-seed comparisons")
    for path in sorted((root/"checks/table2").glob("*/summary.json")):
        check = json.loads(path.read_text())
        print(f"Table 2 checkpoint replay ({check['profile']}): {check['matched']}/{check['checkpoints']} test scores matched")
    for folder, name in (("audio", "Aligned audio"), ("audio-unaligned", "OpenLLaMA audio")):
        n = sum((root/folder/f"esc-{k}-{s}shot-pilot-0_1_2"/"summary.json").is_file()
                for k in (19,27) for s in (1,2,4))
        print(f"{name}: {n}/6 five-fold, three-seed pilot comparisons")
    for path in sorted((root / "queue").rglob("status.json")):
        jobs = json.loads(path.read_text())
        complete = sum(v["state"] == "complete" for v in jobs.values())
        active = [f"{k} {v['state']}" for k,v in jobs.items() if v["state"] in ("running","failed")]
        phase = path.parent.name if path.parent != root/"queue" else "benchmarks"
        previous = {"ssl":"MUStARD", "public-tables":"benchmark pilots", "batch-ratios":"aligned CLIP", "oxford-grid":"projection trial"}
        suffix = ", " + ", ".join(active) if active else ""
        if not active and complete==0 and phase in previous:
            suffix = ", scheduled after " + previous[phase]
        print(f"{phase}: {complete}/{len(jobs)} jobs completed{suffix}")
    names = ("mustard", "benchmarks", "projection", "oxford-grid", "sun-geometry", "ssl", "public-tables",
             "aligned", "ratios", "clip-ratios", "ratio-heads", "batch-ratios", "audio-unaligned", "table2-audit")
    try:
        proc = subprocess.run(["systemctl", "--user", "is-active", *["better-together-"+n for n in names]],
                              capture_output=True, text=True)
        states = proc.stdout.splitlines()
        if len(states) == len(names):
            print("User services: " + ", ".join(f"{n} {s}" for n,s in zip(names,states)))
    except FileNotFoundError:
        pass
    print(f"Report: {root / 'report.md'}")
