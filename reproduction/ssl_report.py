"""Independently verified three-seed Table 1 patch/token experiments."""
import csv
import itertools
import json
import math
import statistics

from .common import file_hash, fingerprint


def selection(root, dataset, method, profile, epochs):
    from .ssl_grid import best_rate, failure
    lrs = (.0001,) if profile == "pilot" else (.0001,.001,.01)
    options = {}
    groups = set()
    folder = root / "ssl/candidates"
    for path in itertools.chain(folder.glob("*/validation.json"), folder.glob("*/nonfinite.json")):
        fit = json.loads(path.read_text())
        c = fit["config"]
        if (c["dataset"],c["method"],c["epochs"]) != (dataset,method,epochs) or c["lr"] not in lrs or c["seed"] not in (0,1,2):
            continue
        if path.name == "nonfinite.json":
            failure(path.parent, c)
        key = (c["lr"],c["seed"])
        if fingerprint(c)!=path.parent.name or key in options:
            raise ValueError(f"Ambiguous Table 1 checkpoint at {path}")
        groups.add(fingerprint({k:v for k,v in c.items() if k not in ("lr","method","seed")}))
        options[key] = (path.parent,fit)
    if len(groups)>1:
        raise ValueError(f"Mixed Table 1 training settings for {dataset} {method}")
    if set(options) != set(itertools.product(lrs,range(3))):
        return None
    winner = best_rate(options, lrs, range(3))
    if not all((options[winner,s][0] / "test.json").is_file() for s in range(3)):
        return None
    return options, winner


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


def oxford_grid_rows(root):
    import torch
    pilot = root/"ssl/oxford_pets-pilot-100epochs-0_1_2.json"
    if not pilot.is_file():
        return []
    original = json.loads(pilot.read_text())["records"]
    if {(r["method"],r["seed"]) for r in original} != {(m,s) for m in ("unimodal","uml") for s in range(3)} or len(original)!=6:
        raise ValueError("The original Oxford Pets comparison lacks one of its six fits")
    rows = []
    for r in original:
        for rate in (.0001,.001,.01):
            config = dict(r["config"],lr=rate)
            folder = root/"ssl/candidates"/fingerprint(config)
            validation = folder/"validation.json"
            progress = folder/"training-state.pt"
            completed_epochs, score, evidence = 0, None, ""
            if validation.is_file():
                fit = json.loads(validation.read_text())
                if fit["config"] != config or not (folder/"model.pt").is_file():
                    raise ValueError("An Oxford Pets grid fit has a different encoder or configuration")
                completed_epochs,score,evidence = config["epochs"],fit["validation_pct"],file_hash(validation)
            elif (folder / "nonfinite.json").is_file():
                from .ssl_grid import failure
                rejected = failure(folder, config)
                completed_epochs, evidence = rejected["completed_epochs"], file_hash(folder / "nonfinite.json")
            else:
                try:
                    # Read only the scalar from the memory-mapped checkpoint. The trainer replaces it atomically.
                    completed_epochs = torch.load(progress,weights_only=True,map_location="cpu",mmap=True)["completed_epochs"]
                except FileNotFoundError:
                    pass
            rows.append(dict(method=r["method"],seed=r["seed"],learning_rate=rate,candidate=folder.name,
                             completed_epochs=completed_epochs,validation_pct=score,validation_sha256=evidence,
                             outcome="finite" if score is not None else "nonfinite" if evidence else "training" if completed_epochs else "queued"))
    return rows


def report_lines(root):
    from .ssl_vision import TARGETS
    profiles = {profile:completed(root,profile) for profile in ("pilot", "lr-grid")}
    if not any(profiles.values()):
        return []
    lines = ["## Table 1 self-supervised vision results with checkpoint replay", "",
             "Each entry requires all three 100-epoch checkpoints for that arm. The fixed reconstruction uses Adam at 0.0001 "
             "and a logistic classifier on mean visual token embeddings. The three-rate reconstruction selects 0.0001, 0.001 or "
             "0.01 by mean validation accuracy across the three seeds. These are the three pretraining rates listed for MultiBench. "
             "The standard vision–text subsection refers to Table 5, which lists AdamW and rates of 0.001 and 0.0001 for linear probing. "
             "The local pretraining schedule and downstream logistic classifier are reconstruction choices.", "",
             "| Dataset | Search | Method | Local | Paper | Difference in pp | Per-seed predictions |",
             "|---|---|---|---:|---:|---:|---|"]
    for profile, rows in profiles.items():
        search = "Fixed" if profile == "pilot" else "Three rates"
        for (ds,arm),(run,path) in rows.items():
            target = TARGETS[ds][arm=="uml"]
            label = "Image only" if arm=="unimodal" else "UML"
            lines.append(f"| {ds} | {search} | {label} | {run['test_pct']:.2f}% | {target:.2f}% | {run['test_pct']-target:+.2f} | "
                         f"[{run['predictions']:,} predictions]({(path/'per-seed.csv').relative_to(root)}) |")
    grid = oxford_grid_rows(root)
    if grid:
        from .report import write_csv
        write_csv(root/"ssl/oxford-pets-grid-progress.csv",grid,list(grid[0]))
        finished = sum(r["validation_pct"] is not None for r in grid)
        invalid = sum(r["outcome"] == "nonfinite" for r in grid)
        lines += ["",f"Oxford Pets has {finished}/18 finite validation results and {invalid} verified numerical failures after 100 epochs. "
                  "The candidate ledger records saved epochs and validation scores for each rate, method and seed. "
                  "[Oxford Pets validation progress](ssl/oxford-pets-grid-progress.csv)"]
        from .ssl_identified_arm import report_lines as identified_results
        lines += identified_results(root)
        from .oxford_table5 import report_lines as head_results
        lines += head_results(root)
    return lines+[""]
