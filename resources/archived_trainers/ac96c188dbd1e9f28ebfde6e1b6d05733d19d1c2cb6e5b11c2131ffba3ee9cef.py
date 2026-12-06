"""Test the Tables 25–26 third-modality claim against the pair selected on target validation."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .audio_prototypes import bootstrap_classes, prediction_hash
from .common import file_hash, run_lock, save_json
from .esc_image_report import completed
from .report import write_csv


def nested_interval(small, large):
    """Weight the two nested subsets equally and resample each shared class only once per draw."""
    common = sorted(small)
    extra = sorted(set(large) - set(common))
    if not extra or not set(common) < set(large):
        raise ValueError("The two ESC class sets must be strictly nested")
    rng = np.random.default_rng(251008492)
    a = rng.integers(len(common), size=(20000, len(common)))
    b = rng.integers(len(extra), size=(20000, len(extra)))
    small_shared = np.array([small[k] for k in common])[a]
    large_shared = np.array([large[k] for k in common])[a]
    large_extra = np.array([large[k] for k in extra])[b]
    draws = .5 * (small_shared.mean(1) + (large_shared.sum(1) + large_extra.sum(1)) / len(large))
    return np.quantile(draws, [.025,.975]).tolist()


def run(root):
    dest = root / "imagenet-esc/validation-selected-pair"
    with run_lock(dest):
        cells = {profile: completed(root, profile) for profile in ("pilot", "paper")}
        identity = {"implementation": file_hash(Path(__file__)),
                    "audited": {f"{p}/{path.parent.name}/{path.name}": file_hash(path / "summary.json")
                                for p, found in cells.items() for _, _, path in found.values()}}
        marker = dest / "summary.json"
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["identity"] == identity and all((dest / p).is_file() and file_hash(dest / p) == h for p, h in old["files"].items()):
                return old
        per_run, per_class, effects, aggregates = [], [], [], []
        for profile, found in cells.items():
            for (target, n, k), (_, source, audit) in sorted(found.items()):
                base = root / "imagenet-esc/three-modal" / profile / audit.name
                if any(file_hash(base / p) != source["evidence_sha256"][p] for p in ("decisions.pt","per-run.csv")):
                    raise ValueError("The original three-modality decisions or validation scores changed")
                saved = torch.load(base / "decisions.pt", weights_only=True, map_location="cpu")
                keys = saved["imagenet_class_ids"]
                with (base / "per-run.csv").open() as stream:
                    fitted = {(int(r["fold"]), int(r["seed"]), r["method"]): r for r in csv.DictReader(stream)}
                other = "image" if target == "audio" else "audio"
                sensor, text, joint = target + "_" + other, target + "_text", target + "_" + other + "_text"
                columns = ("sensor", "text", "selected_pair", "all_three")
                rates = defaultdict(list)
                ties = 0
                for fold in range(1, 6):
                    y = saved["truth_by_fold"][str(fold)].numpy()
                    counts = np.bincount(y, minlength=n)
                    for seed in range(3):
                        r = {m: fitted[fold, seed, m] for m in (sensor, text, joint)}
                        a, b = float(r[sensor]["validation_pct"]), float(r[text]["validation_pct"])
                        wt = 1. if a > b else 0. if a < b else .5
                        ties += wt == .5
                        correct = {}
                        for label, method in (("sensor", sensor), ("text", text), ("all_three", joint)):
                            prediction = saved["predictions"][f"{fold}/{seed}/{method}"]
                            pred = prediction.numpy()
                            if prediction_hash(prediction) != r[method]["predictions_sha256"] or np.count_nonzero(pred == y) != int(r[method]["correct"]):
                                raise ValueError("A stored ESC prediction differs from its audited checkpoint")
                            correct[label] = pred == y
                        correct["selected_pair"] = wt * correct["sensor"] + (1-wt) * correct["text"]
                        for c in columns:
                            rates[c].append(100 * np.bincount(y, weights=correct[c], minlength=n) / counts)
                        per_run.append(dict(target=target, profile=profile, subset=n, shots=k, fold=fold, seed=seed,
                                            sensor_validation_pct=a, text_validation_pct=b, sensor_weight=wt, items=len(y),
                                            pair_pct=100*correct["selected_pair"].mean(), all_three_pct=100*correct["all_three"].mean(),
                                            sensor_candidate=r[sensor]["candidate"], text_candidate=r[text]["candidate"],
                                            all_three_candidate=r[joint]["candidate"]))
                avg = {c: np.mean(v, axis=0) for c,v in rates.items()}
                difference = avg["all_three"] - avg["selected_pair"]
                paper = {r["method"]:r["paper_pct"] for r in source["comparison"]}
                local = {r["method"]:r["local_pct"] for r in source["comparison"]}
                for arm, m in (("sensor", sensor), ("text", text), ("all_three", joint)):
                    np.testing.assert_allclose(avg[arm].mean(), local[m], atol=1e-9)
                lo, hi = bootstrap_classes(difference)
                effects.append(dict(target=target, profile=profile, subset=n, shots=k,
                                    paper_above_both=paper[joint]>max(paper[sensor], paper[text]),
                                    local_above_both=local[joint]>max(local[sensor], local[text]), ties=ties,
                                    **{c:float(avg[c].mean()) for c in columns}, gain_pp=float(difference.mean()), low_pp=lo, high_pp=hi))
                per_class.extend(dict(target=target, profile=profile, subset=n, shots=k, imagenet_class=cl,
                                      gain_pp=float(difference[i]), **{c:float(avg[c][i]) for c in columns}) for i, cl in enumerate(keys))
            for target in ("audio","image"):
                selected = [r for r in effects if r["profile"] == profile and r["target"] == target]
                if len(selected) != 6:
                    continue
                strata = {}
                for n in (19, 27):
                    values = defaultdict(list)
                    for row in per_class:
                        if (row["profile"],row["target"],row["subset"]) == (profile,target,n):
                            values[row["imagenet_class"]].append(row["gain_pp"])
                    if len(values) != n or any(len(v) != 3 for v in values.values()):
                        raise ValueError("The nested comparison requires all classes and three shot counts")
                    strata[n] = {c:float(np.mean(v)) for c,v in values.items()}
                lo, hi = nested_interval(strata[19], strata[27])
                aggregates.append(dict(profile=profile, target=target, settings=6, paper_above_both=sum(r["paper_above_both"] for r in selected),
                                       local_above_both=sum(r["local_above_both"] for r in selected),
                                       selected_pair_pct=float(np.mean([r["selected_pair"] for r in selected])),
                                       all_three_pct=float(np.mean([r["all_three"] for r in selected])),
                                       gain_pp=float(np.mean([r["gain_pp"] for r in selected])), low_pp=lo, high_pp=hi,
                                       tied_fits=sum(r["ties"] for r in selected), validation_selections=90))
        if not effects:
            return {}
        files = {}
        for name, data in (("per-fold-seed.csv",per_run),("per-class.csv",per_class),("per-setting.csv",effects),("aggregate.csv",aggregates)):
            if data:
                write_csv(dest / name, data, list(data[0]))
                files[name] = file_hash(dest / name)
        result = dict(identity=identity, aggregates=aggregates, cohort_count=len(effects), files=files)
        save_json(marker,result)
        return result


def report_lines(root):
    result = run(root)
    if not result or not result["aggregates"]:
        return []
    lines = ["### Three modalities compared with the pair chosen on validation", "",
             "For each fold and optimizer seed, target validation chooses between the target-plus-text and target-plus-other-sensor "
             "classifiers. For an exact tie, the score averages the two held-out accuracies, giving the expected accuracy under random tie-breaking. "
             "The same held-out examples score the chosen pair and the three-modality model. "
             "This reanalysis follows the published comparisons on the same test data. It gives each of the six subset and shot combinations equal weight. "
             "The interval resamples the 19 shared classes and eight additional classes separately, keeping repeated classes, shots, folds and seeds together.", "",
             "| Target | Settings | Paper all three above both pairs | GB10 all three above both pairs | Selected pair | All three | Gain in points (95% class interval) | Validation ties |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in result["aggregates"]:
        label = "Fixed" if r["profile"] == "pilot" else "Validation grid"
        lines.append(f"| {r['target']} | {label} | {r['paper_above_both']}/6 | {r['local_above_both']}/6 | "
                     f"{r['selected_pair_pct']:.2f}% | {r['all_three_pct']:.2f}% | {r['gain_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] "
                     f"| {r['tied_fits']}/90 |")
    lines += ["", "[Choices for every validation fold and seed](imagenet-esc/validation-selected-pair/per-fold-seed.csv) · "
              "[Results by target, subset and shot count](imagenet-esc/validation-selected-pair/per-setting.csv) · "
              "[Six-setting estimates](imagenet-esc/validation-selected-pair/aggregate.csv)", ""]
    return lines
