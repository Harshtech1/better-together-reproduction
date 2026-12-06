"""Report each completed full-data DINO fine-tuning arm after checking its three validation selections."""
import csv
import json
import math
from pathlib import Path

from .common import file_hash
from .coverage import PROBE_METHODS, PUBLIC_VISION


REFERENCE = Path(__file__).with_name("backbone_tune_reference.csv")


def completed(root, profile):
    with REFERENCE.open(newline="") as f:
        refs = {(r["backbone"],r["method"]):r for r in csv.DictReader(f)}
    results = {}
    for path in (root/"backbone-tuning"/profile).glob("*/*/*/summary.json"):
        r = json.loads(path.read_text())
        enc,ds,method = path.parts[-4:-1]
        ref = refs[enc,method]
        cfg = r["protocol"]
        if (ds not in PUBLIC_VISION or method not in PROBE_METHODS or enc=="dinov2_s14"
                or r["profile"]!=profile or r["seeds"]!=[1,2,3] or (cfg["encoder"],cfg["dataset"],r["method"])!=(enc,ds,method)
                or cfg["reference_sha256"]!=file_hash(REFERENCE) or r["paper_pct"]!=float(ref[ds]) or r["paper_table"]!=int(ref["table"])
                or any(file_hash(path.parent/k)!=h for k,h in r["evidence_sha256"].items())):
            raise ValueError(f"Full DINO tuning references or evidence changed at {path}")
        with (path.parent/"per-seed.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        with (path.parent/"validation.csv").open(newline="") as f:
            grid = list(csv.DictReader(f))
        n = 10 if profile=="paper" and method!="unimodal" else 1
        if (len(grid)!=3*n or len(grid)!=r["candidates"] or [int(v["seed"]) for v in rows]!=[1,2,3]
                or not math.isclose(sum(float(v["test_pct"]) for v in rows)/3,r["local_pct"],abs_tol=1e-9)):
            raise ValueError(f"Incomplete three-seed DINO validation grid at {path}")
        for v in rows:
            options = [c for c in grid if c["seed"]==v["seed"]]
            winner = max(options,key=lambda c:int(c["correct"]))
            if (len(options)!=n or sum(c["selected"]=="True" for c in options)!=1 or winner["selected"]!="True"
                    or (v["checkpoint_sha256"],v["candidate"])!=(winner["checkpoint_sha256"],winner["candidate"])
                    or not math.isclose(100*int(v["correct"])/int(v["n_test"]),float(v["test_pct"]),abs_tol=1e-9)):
                raise ValueError(f"Validation winner or held-out count disagrees at {path}")
        results[enc,ds,method] = (r,path.parent)
    return results


def report_lines(root):
    lines = []
    for profile in ("pilot","paper"):
        for (enc,ds,method),(r,p) in sorted(completed(root,profile).items()):
            lines.append(f"| {r['paper_table']} | {enc} | {ds} | {method} | {profile} | {r['local_pct']:.2f}% | "
                         f"{r['paper_pct']:.2f}% | [Seeds and weight hashes]({(p/'per-seed.csv').relative_to(root)}) |")
    if not lines:
        return []
    return ["## Full fine-tuning across DINO image encoders", "",
            "The released DINO image encoders train on raw images with fixed OpenLLaMA class descriptions, batch size 64 and learning rate 0.00005. "
            "Each seed selects its checkpoint and caption setting on validation before scoring its official held-out images. "
            "[Published full-data tables](../../reproduction/backbone_tune_reference.csv)", "",
            "| Table | Backbone | Dataset | Method | Settings | Local | Paper | Evidence |",
            "|---:|---|---|---|---|---:|---:|---|", *lines, ""]
