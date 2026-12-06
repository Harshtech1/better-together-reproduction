"""Table 20 references and completed three-seed raw-image fine-tuning arms."""
import csv
import json
import math
import statistics
from pathlib import Path

from .common import file_hash
from .coverage import PROBE_METHODS, PUBLIC_VISION


def reference():
    with Path(__file__).with_name("clip_finetune_reference.csv").open(newline="") as stream:
        return {r["dataset"]: {m:float(r[m]) for m in PROBE_METHODS} for r in csv.DictReader(stream)}


def completed(root, profile):
    cells = {}
    for path in (root / "clip-finetune" / profile).glob("*/*/summary.json"):
        run = json.loads(path.read_text())
        method, ds = path.parent.name, path.parent.parent.name
        candidates = 30 if profile == "paper" and method != "unimodal" else 3
        if (ds not in PUBLIC_VISION or method not in PROBE_METHODS or run["profile"] != profile
                or run["method"] != method or run["protocol"]["dataset"] != ds or run["protocol"]["encoder"] != "clip_rn50"
                or run["seeds"] != [1,2,3] or run["candidates"] != candidates
                or run["per_seed_sha256"] != file_hash(path.parent / "per-seed.csv")
                or run["validation_sha256"] != file_hash(path.parent / "validation.csv")):
            raise ValueError(f"Table 20 arm evidence disagrees at {path}")
        with (path.parent / "per-seed.csv").open(newline="") as stream:
            selected = list(csv.DictReader(stream))
        with (path.parent / "validation.csv").open(newline="") as stream:
            grid = list(csv.DictReader(stream))
        if (len(grid) != candidates or [int(r["seed"]) for r in selected] != [1,2,3]
                or not math.isclose(statistics.mean(float(r["test_pct"]) for r in selected), run["test_pct"], abs_tol=1e-9)):
            raise ValueError(f"Table 20 three-seed mean or grid size differs at {path}")
        for row in selected:
            winner = max((r for r in grid if r["seed"] == row["seed"]), key=lambda r:int(r["validation_correct"]))
            if (winner["candidate"] != row["candidate"] or winner["selected"] != "True"
                    or winner["checkpoint_sha256"] != row["checkpoint_sha256"]
                    or not math.isclose(100*int(row["correct"])/int(row["n_test"]),float(row["test_pct"]),abs_tol=1e-9)):
                raise ValueError(f"Table 20 validation selection or test counts differ at {path}")
        cells[ds,method] = (run, path.parent)
    return cells


def report_lines(root):
    rows = []
    paper = reference()
    for profile in ("pilot", "paper"):
        for (ds, method),(run, folder) in sorted(completed(root,profile).items()):
            target = paper[ds][method]
            rows.append(f"| {ds} | {profile} | {method} | {run['test_pct']:.2f} | {target:.2f} | {run['test_pct']-target:+.2f} "
                        f"| [Per seed]({(folder/'per-seed.csv').relative_to(root)}) |")
    if not rows:
        return []
    return ["## Table 20 full fine-tuning with CLIP ResNet-50", "",
            "The visual encoder and classifier learn from raw images. The CLIP text embeddings stay frozen. The release's "
            "five auxiliary loss weights and two caption choices determine the validation search. Fixed settings use weight 1 and average captions.", "",
            "| Dataset | Settings | Method | Local % | Paper % | Difference in pp | Evidence |", "|---|---|---|---:|---:|---:|---|", *rows, ""]
