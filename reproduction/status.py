"""Read the persisted experiment evidence and user-service states without starting any work."""
import csv
import json
import hashlib
import statistics
import subprocess
import shutil
from pathlib import Path

from .coverage import project_counts
from .paper_checks import prototype_progress, ready_reports, verified_reports
from .queue import recovered_grid


def show():
    root = Path(__file__).resolve().parents[1] / "results" / "reproduction"
    for experiment, done, total, _ in project_counts(root):
        print(f"{experiment}: {done}/{total}")
    ready = ready_reports(root)
    print(f"Independent replay of the public paper grids: {len(ready.keys() & verified_reports(root))}/{len(ready)} completed reports")
    to_score, scored = prototype_progress(root)
    print(f"Validation-selected prototype comparisons: {len(scored)}/27 scored, {len(to_score)} verified reports ready")
    from .replay import training_source
    sources = {ds: training_source(ds, "paper") for ds in ("mustard","mosi","ur_funny","mosei")}
    candidates = {ds: set() for ds in sources}
    for path in (root / "multibench" / "candidates").glob("*/validation.json"):
        c = json.loads(path.read_text())["config"]
        ds = c["dataset"]
        if (sources.get(ds) == c["implementation"] and c["environment"]["device"] != "cpu" and c["epochs"] == 100
                and c["seed"] in (0,1,2) and c["lr"] in (.0001,.001,.01) and c["zdim"] in (10,40,150,300)
                and (c["warm_epochs"], c["warm_modality"]) in ((0,"none"),(30,"x"),(50,"x"),(70,"x"))
                and (path.parent / "model.pt").is_file()):
            candidates[ds].add((c["method"], c["lr"], c["zdim"], c["warm_epochs"], c["seed"]))
    for ds, fits in candidates.items():
        if fits:
            print(f"{ds} paper grid: {len(fits)}/180 compatible completed fits")
    for failure in sorted((root/"multibench/candidates").glob("*/nonfinite.json")):
        c = json.loads(failure.read_text())["config"]
        if c["implementation"] == sources.get(c["dataset"]) and c["epochs"] == 100:
            print(f"{c['dataset']} rejected non-finite probe input: {c['method']}, width {c['zdim']}, "
                  f"lr {c['lr']}, warmup {c['warm_epochs']}, seed {c['seed']}")
    final = root / "reports" / "mustard-paper-x-100-0_1_2.json"
    if final.exists():
        saved = final.read_bytes()
        rows = json.loads(saved)["records"]
        means = [statistics.mean(r["test_pct"] for r in rows if r["method"] == m) for m in ("unimodal", "uml")]
        print(f"MUStARD validation-selected test accuracy: {means[0]:.2f}% target only, {means[1]:.2f}% UML")
        check = root/"checks"/"mustard-curriculum"/hashlib.sha256(saved).hexdigest()
        if (check/"protocol.json").is_file():
            paired = 0
            if (check/"per-seed.csv").is_file():
                with (check/"per-seed.csv").open(newline="") as stream:
                    paired = sum(1 for _ in csv.DictReader(stream))
            print(f"MUStARD warmup direction: {paired}/3 paired validation scores")
    tracking = {("oxford_pets", 1): set()}
    for path in (root/"suites").glob("*/progress.json"):
        suite = json.loads(path.read_text())
        if suite["settings"]["profile"] == "paper":
            for ds, task in suite["tasks"].items():
                if task["phase"] == "training":
                    tracking.setdefault((ds, task["shot"]), set())
    trainer = hashlib.sha256(Path(__file__).with_name("vision.py").read_bytes()).hexdigest()
    for path in (root/"vision"/"candidates").glob("*/validation.json"):
        c = json.loads(path.read_text())["config"]
        key = (c["dataset"], c["shots"])
        if (key in tracking and c["max_steps"]==12800 and c["implementation"]==trainer
                and c["seed"] in (1,2,3) and c["environment"]["device"]!="cpu" and (path.parent/"model.pt").is_file()):
            tracking[key].add(tuple(c[k] for k in ("method","seed","lr","wd","batch_size","learn_scale","alpha","text_shots")))
    for (dataset, shots), fits in tracking.items():
        print(f"{dataset} {shots}-shot: {len(fits)} distinct frozen-probe fits saved, including reusable pilot fits")
    trials = sorted((root/"projection").glob("*/summary.json"))
    print(f"Ridge initialization: {len(trials)}/9 three-seed comparisons")
    for path in sorted((root/"checks/table2").glob("*/summary.json")):
        check = json.loads(path.read_text())
        print(f"Table 2 checkpoint replay ({check['profile']}): {check['matched']}/{check['checkpoints']} test scores matched")
    for path in sorted((root / "queue").rglob("status.json")):
        jobs = json.loads(path.read_text())
        phase = path.parent.name if path.parent != root/"queue" else "benchmarks"
        if phase == "prototype-paper":
            continue  # The live follower uses independently verified source reports.
        states = {k: v["state"] for k, v in jobs.items()}
        for name, state in list(states.items()):
            if phase == "public-tables" and state == "failed":
                if recovered_grid(phase, name):
                    states[name] = "complete"
                elif (root / (name + "-retry.log")).is_file() and shutil.which("systemctl"):
                    ds = name.removesuffix("-paper")
                    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", f"better-together-{ds}-retry"],
                                      capture_output=True).returncode == 0:
                        states[name] = "retry running"
        complete = sum(s == "complete" for s in states.values())
        active = [f"{k} {s}" for k, s in states.items() if s in ("running", "failed", "retry running")]
        previous = {"ssl":"MUStARD", "public-tables":"SUN397 batch-ratio runs", "batch-ratios":"aligned CLIP",
                    "oxford-grid":"projection trial", "fewshot-grids":"Oxford Pets grid",
                    "backbone-probes":"8-shot, 16-shot and full-data frozen probes", "clip-full":"aligned CLIP feature extraction",
                    "unrelated-text":"SUN397 scene-caption probes", "clip-full-grid":"fixed-settings full-data CLIP probes",
                    "appendix-probe-grids":"8-shot, 16-shot and full-data fixed settings", "language-grid":"language-encoder pilots",
                    "ssl-grid":"fixed-settings Table 1 patch and token training", "clip-tuning":"the first Oxford Pets Table 1 paired comparison",
                    "backbone-tuning":"Oxford Pets Table 1 learning-rate search","prompt-grid":"Table 24's unrelated-text validation search",
                    "backbone-probe-grid":"Table 21 full-data CLIP validation grid"}
        suffix = ", " + ", ".join(active) if active else ""
        if not active and complete==0 and phase in previous:
            suffix = ", scheduled after " + previous[phase]
        print(f"{phase}: {complete}/{len(jobs)} jobs completed{suffix}")
    names = ("mustard", "benchmarks", "projection", "oxford-grid", "fewshot-grids", "sun-geometry", "ssl", "public-tables",
             "aligned", "ratios", "clip-ratios", "ratio-heads", "batch-ratios", "audio-unaligned", "table2-audit", "paper-checks",
             "mustard-curriculum", "prompt-granularity", "prompt-counts", "additional-shots", "appendix-probe-audit",
             "prototype-paper", "prototype-holdout", "backbone-probes", "clip-full", "clip-full-grid", "unrelated-text", "language-encoders", "language-grid",
             "appendix-probe-grids", "audio-audit", "audio-grid", "audio-primary", "audio-transfer", "ssl-audit", "table1-paired",
             "finetune-ratios", "clip-tuning", "ssl-grid", "oxford-ssl-grid", "geometry-grid", "audio-unaligned-grid", "unrelated-grid", "clip-fewshot-grid", "clip-fewshot-audit", "neuron-figures", "clip-prototypes", "backbone-tuning", "prompt-grid", "prompt-audit",
             "mosi-retry", "ur_funny-retry", "mosei-retry", "appendix-ratios", "text-tuning", "backbone-probe-grid",
             "esc-three-modal-audio", "esc-three-modal-image", "esc-three-modal-audit", "esc-imagenetv2", "esc-initialization-grid",
             "imagenet-vit-table23", "native-clip-normalization")
    try:
        proc = subprocess.run(["systemctl", "--user", "is-active", *["better-together-"+n for n in names]],
                              capture_output=True, text=True)
        states = proc.stdout.splitlines()
        if len(states) == len(names):
            print("User services: " + ", ".join(f"{n} {s}" for n,s in zip(names,states)))
    except FileNotFoundError:
        pass
    print(f"Report: {root / 'report.md'}")
