"""Pair Table 21 predictions across all nine public benchmarks and three initialization seeds."""
import json
from pathlib import Path

import numpy as np
import torch

from .aligned import reference
from .common import file_hash, run_lock, save_json
from .coverage import PUBLIC_VISION
from .report import write_csv
from .table1_pairs import digest, read_csv


METHODS = ("unimodal", "uml", "uml_init")
COMPARISONS = ((0, 1), (0, 2), (1, 2))
DRAWS = 20000


def image_draws(correct, rng, draws=DRAWS):
    """An image contributes 0..3 correct decisions per method; resample that joint count vector."""
    codes = correct.sum(1).T
    values, counts = np.unique(codes, axis=0, return_counts=True)
    resampled = rng.multinomial(len(codes), counts / len(codes), size=draws)
    return 100 * (resampled @ values) / (3 * len(codes))


def run(root, profile):
    dest = root / "checks/clip-full/paired" / profile
    sources = root / "appendix-inputs/duplicates" / profile
    parents = [sources / ds / "summary.json" for ds in PUBLIC_VISION]
    if not all(p.is_file() for p in parents):
        return None
    with run_lock(dest):
        identity = dict(profile=profile, sources={p.parent.name:file_hash(p) for p in parents},
                        implementation=file_hash(Path(__file__)), paper=file_hash(Path(__file__).with_name("clip_reference.csv")))
        saved = dest / "summary.json"
        if saved.is_file():
            previous = json.loads(saved.read_text())
            if previous["identity"] == identity and all(file_hash(dest / f) == h for f,h in previous["files"].items()):
                return previous
        rng = np.random.default_rng(251008492)
        dataset_rows, per_seed, aggregate = [], [], []
        samples, decisions = 0, 0
        all_draws = np.zeros((DRAWS, len(METHODS)))
        for ds, path in zip(PUBLIC_VISION, parents, strict=True):
            record = json.loads(path.read_text())
            audit = root / "checks/clip-full" / profile / ds
            source = path.parent / "decisions.pt"
            if (file_hash(source) != record["decisions_sha256"] or file_hash(audit/"summary.json") != record["original_audit_sha256"]
                    or record["dataset"] != ds or record["profile"] != profile):
                raise ValueError("The Table 21 replay cannot be traced to its original decisions")
            refs = {(r["method"],int(r["seed"])):r for r in read_csv(audit / "per-checkpoint.csv")}
            data = torch.load(source, weights_only=True, map_location="cpu")
            truth = data["truth"].numpy()
            correct = np.empty((3,3,len(truth)),dtype=bool)
            for m, method in enumerate(METHODS):
                for i, seed in enumerate((1,2,3)):
                    pred = data["predictions"][f"{method}-{seed}"].numpy()
                    ref = refs[method,seed]
                    correct[m,i] = pred == truth
                    if digest(pred) != ref["predictions_sha256"] or correct[m,i].sum() != int(ref["correct"]):
                        raise ValueError("A Table 21 item no longer matches its checkpoint replay")
            if len(set(data["paths"])) != len(truth) or 9*len(truth) != record["original_test_predictions"]:
                raise ValueError("Table 21 must contain one test row per path in each of nine classifiers")
            means = 100 * correct.mean(axis=(1,2))
            expected = [record["means"][m]["official_pct"] for m in METHODS]
            np.testing.assert_allclose(means, expected, atol=1e-9)
            bootstrap = image_draws(correct, rng)
            all_draws += bootstrap / len(parents)
            samples += len(truth)
            decisions += correct.size
            paper = [reference("clip_rn50", ds, -1, m) for m in METHODS]
            for a,b in COMPARISONS:
                lo,hi = np.quantile(bootstrap[:,b] - bootstrap[:,a], [.025,.975])
                dataset_rows.append(dict(dataset=ds, baseline=METHODS[a], treatment=METHODS[b], images=len(truth),
                                         baseline_pct=means[a], treatment_pct=means[b], gain_pp=means[b]-means[a],
                                         low_pp=lo, high_pp=hi, paper_gain_pp=paper[b]-paper[a]))
                for i,seed in enumerate((1,2,3)):
                    delta = correct[b,i].astype(int) - correct[a,i]
                    per_seed.append(dict(dataset=ds, seed=seed, baseline=METHODS[a], treatment=METHODS[b],
                                         baseline_correct=int(correct[a,i].sum()), treatment_correct=int(correct[b,i].sum()),
                                         corrected=int((delta==1).sum()), lost=int((delta==-1).sum()), images=len(truth),
                                         decisions_sha256=record["decisions_sha256"]))
        for a,b in COMPARISONS:
            rows = [r for r in dataset_rows if (r["baseline"],r["treatment"]) == (METHODS[a], METHODS[b])]
            diffs = np.array([r["gain_pp"] for r in rows])
            lo,hi = np.quantile(all_draws[:,b]-all_draws[:,a], [.025,.975])
            aggregate.append(dict(baseline=METHODS[a], treatment=METHODS[b], datasets=len(rows),
                                  baseline_pct=np.mean([r["baseline_pct"] for r in rows]), treatment_pct=np.mean([r["treatment_pct"] for r in rows]),
                                  gain_pp=diffs.mean(), low_pp=lo, high_pp=hi, paper_gain_pp=np.mean([r["paper_gain_pp"] for r in rows]),
                                  improved=int((diffs>1e-12).sum()), tied=int((np.abs(diffs)<=1e-12).sum()),
                                  paper_improved=sum(r["paper_gain_pp"]>1e-12 for r in rows)))
        files = {}
        for name, rows in (("per-seed.csv",per_seed),("per-dataset.csv",dataset_rows),("comparison.csv",aggregate)):
            write_csv(dest / name, rows, list(rows[0]))
            files[name] = file_hash(dest / name)
        result = dict(identity=identity, files=files, estimates=aggregate, test_images=samples, decisions=decisions,
                      draws=DRAWS, bootstrap_seed=251008492)
        save_json(saved, result)
        return result


def report_lines(root):
    labels = dict(unimodal="Image only", uml="UML", uml_init="Text-initialized UML")
    lines = []
    for profile, label in (("pilot","Fixed"),("paper","Validation grid")):
        record = run(root, profile)
        if not record:
            continue
        path = f"checks/clip-full/paired/{profile}"
        for r in record["estimates"]:
            lines.append(f"| {label} | {labels[r['baseline']]} → {labels[r['treatment']]} | {r['paper_gain_pp']:+.2f} | "
                         f"{r['gain_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] | "
                         f"{r['improved']}/{r['datasets']} | {r['paper_improved']}/{r['datasets']} | [Per dataset]({path}/per-dataset.csv) · "
                         f"[Per seed]({path}/per-seed.csv) |")
    if not lines:
        return []
    return ["### Paired Table 21 gains on nine datasets", "",
            "Each estimate weights the nine benchmarks equally. A 20,000-draw bootstrap resamples held-out images within each "
            "benchmark and keeps all methods and seed decisions for each sampled image together. Intervals condition on these "
            "nine datasets and trained classifiers. The last two counts measure strict increases in the dataset mean.", "",
            "| Settings | Comparison | Paper gain (pp) | GB10 gain (95% image interval, pp) | GB10 improved | Paper improved | Evidence |",
            "|---|---|---:|---:|---:|---:|---|", *lines, ""]
