"""Independently verified three-seed Table 1 patch/token experiments."""
import csv
import json
import math
import statistics

from .common import file_hash


def completed(root, profile="pilot", epochs=100):
    results = {}
    for ds in ("oxford_pets","dtd","ucf101"):
        for arm in ("unimodal","uml"):
            directory = root / "checks/ssl" / f"{ds}-{profile}-{epochs}epochs" / arm
            if not (directory / "summary.json").is_file():
                continue
            run = json.loads((directory / "summary.json").read_text())
            with (directory / "per-seed.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if ((run["dataset"],run["method"],run["profile"],run["epochs"],run["seeds"])!=(ds,arm,profile,epochs,[0,1,2])
                    or run["per_seed_sha256"]!=file_hash(directory / "per-seed.csv")
                    or run["validation_sha256"]!=file_hash(directory / "validation.csv")
                    or len(rows)!=3 or {int(r["seed"]) for r in rows}!=set(range(3))
                    or run["predictions"]!=sum(int(r["n_test"]) for r in rows)
                    or not math.isclose(statistics.mean(float(r["test_pct"]) for r in rows),run["test_pct"],abs_tol=1e-9)):
                raise ValueError(f"Table 1 replay evidence disagrees at {directory}")
            results[ds,arm] = (run, directory)
    return results


def report_lines(root):
    from .ssl_vision import TARGETS
    profiles = {profile:completed(root,profile) for profile in ("pilot", "lr-grid")}
    if not any(profiles.values()):
        return []
    lines = ["## Table 1 self-supervised vision results with checkpoint replay", "",
             "Each entry requires all three 100-epoch checkpoints for that arm. The fixed reconstruction uses Adam at 0.0001 "
             "and a logistic classifier on mean visual token embeddings. The three-rate reconstruction selects 0.0001, 0.001 or "
             "0.01 by mean validation accuracy across the three seeds. The paper gives limited optimizer detail for this vision row.", "",
             "| Dataset | Search | Method | Local | Paper | Difference in pp | Per-seed predictions |",
             "|---|---|---|---:|---:|---:|---|"]
    for profile, rows in profiles.items():
        search = "Fixed" if profile == "pilot" else "Three rates"
        for (ds,arm),(run,path) in rows.items():
            target = TARGETS[ds][arm=="uml"]
            label = "Image only" if arm=="unimodal" else "UML"
            lines.append(f"| {ds} | {search} | {label} | {run['test_pct']:.2f}% | {target:.2f}% | {run['test_pct']-target:+.2f} | "
                         f"[{run['predictions']:,} predictions]({(path/'per-seed.csv').relative_to(root)}) |")
    return lines+[""]
