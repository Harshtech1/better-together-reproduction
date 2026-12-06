"""Compare ImageNet training budgets on identical held-out photographs across all four domains."""
import json
from pathlib import Path

import numpy as np
import torch

from .audio_prototypes import prediction_hash, write_predictions
from .common import file_hash, run_lock, save_json
from .report import write_csv
from .shift_budget_inputs import FULL_DOMAINS, SHOTS, rows, target_name
from .shift_evaluation import paired_gain


def run(root, profile="pilot"):
    base = root / "imagenet-shifts"
    small = base / "dino/supplemental"
    large = base / "dino/supplemental-budgets"
    out = large / "common-test" / profile
    budgets = (1, *SHOTS)
    inputs, paths = {}, {}
    for domain in (*FULL_DOMAINS, "imagenetv2"):
        for k in budgets:
            name = target_name(k) if domain == "imagenetv2" and k != 1 else domain
            features = base / "features" / name / "dinov2_small"
            cohort = (small if k == 1 else large) / "transfer" / name / profile / f"{k}shot"
            if not (cohort / "summary.json").is_file():
                return {}
            paths[domain, k] = (features, cohort)
            inputs[f"{domain}/{k}"] = file_hash(cohort / "summary.json")
    source_splits = {k: (small if k == 1 else large) / "splits.json" for k in budgets}
    identity = dict(implementation=file_hash(Path(__file__)), cohorts=inputs, bootstrap=file_hash(Path(__file__).with_name("shift_evaluation.py")),
                    splits={str(k):file_hash(p) for k, p in source_splits.items()})
    with run_lock(out):
        marker = out / "summary.json"
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["identity"] == identity and all((out / p).is_file() and file_hash(out / p) == sha for p, sha in old["files"].items()):
                return old
        splits = {p:json.loads(p.read_text()) for p in set(source_splits.values())}
        per_run, comparisons, manifest = [], [], []
        for domain in (*FULL_DOMAINS, "imagenetv2"):
            by_budget = {}
            for k in budgets:
                features, cohort = paths[domain, k]
                source = json.loads((cohort / "summary.json").read_text())
                feat = json.loads((features / "summary.json").read_text())
                if source["identity"]["features"] != file_hash(features / "summary.json") or feat["files"]["images.csv"] != file_hash(features / "images.csv"):
                    raise ValueError("The cross-budget image labels differ from their feature bank")
                if any(file_hash(cohort / p) != sha for p, sha in source["files"].items()):
                    raise ValueError("A source decision changed before matching the held-out images")
                photos = rows(features / "images.csv")
                bank = torch.load(cohort / "decisions.pt", map_location="cpu", weights_only=True, mmap=True)
                names = {r["path"]:i for i,r in enumerate(photos)}
                labels = bank["y"].numpy()
                if len(photos) != len(names) or not np.array_equal(labels, [int(r["imagenet_class"]) for r in photos]):
                    raise ValueError("A frozen decision has a missing image name or a different label")
                runs = {(int(r["seed"]),r["method"]):r for r in rows(cohort / "per-run.csv") if r["label_space"] == "domain"}
                by_budget[k] = (source, photos, names, labels, bank["predictions"], runs)
            shared = sorted(set.intersection(*(set(b[2]) for b in by_budget.values())))
            narrowest = set(by_budget[max(budgets)][2])
            if set(shared) != narrowest or any(not set(by_budget[b][2]) <= set(by_budget[a][2]) for a,b in zip(budgets,budgets[1:])):
                raise ValueError("The registered held-out sets must be nested for cross-budget matching")
            if domain != "imagenetv2" and any(len(b[2]) != len(shared) for b in by_budget.values()):
                raise ValueError("The entire external domain must be common to every training budget")
            if domain == "imagenetv2":
                ids = {Path(p).stem for p in shared}
                for k in budgets:
                    for seed in (1, 2, 3):
                        src = splits[source_splits[k]]
                        if any(ids.intersection(src[f"{k}/{seed}/{part}"]) for part in ("train", "val")):
                            raise ValueError("An ImageNetV2 test candidate was used to train or select a cross-budget classifier")
            indices = {k: np.array([v[2][name] for name in shared]) for k,v in by_budget.items()}
            y = by_budget[1][3][indices[1]]
            digests = [by_budget[1][1][i]["sha256"] for i in indices[1]]
            for k, v in by_budget.items():
                if not np.array_equal(y, v[3][indices[k]]) or digests != [v[1][i]["sha256"] for i in indices[k]]:
                    raise ValueError("The pixels or class of a common photograph changed between runs")
            manifest.extend(dict(domain=domain, path=p, imagenet_class=int(c), sha256=h) for p,c,h in zip(shared,y,digests,strict=True))
            arms = sorted(set.intersection(*(set(v[0]["identity"]["fits"]) for v in by_budget.values())))
            for arm in arms:
                matched = {}
                for k in budgets:
                    source, _, _, labels, predictions, runs = by_budget[k]
                    selected = []
                    for seed in (1, 2, 3):
                        pred = predictions[f"{seed}/{arm}/domain"]
                        row = runs[seed,arm]
                        native_correct = int(np.count_nonzero(pred.numpy() == labels))
                        if prediction_hash(pred) != row["prediction_sha256"] or native_correct != int(row["correct"]):
                            raise ValueError("Archival hits differ from the saved held-out predictions")
                        p = pred.numpy()[indices[k]]
                        selected.append(p)
                        per_run.append(dict(domain=domain, shots=k, method=arm, seed=seed, native_images=len(labels),
                                            native_correct=native_correct, common_images=len(y), common_correct=int(np.count_nonzero(p == y)),
                                            checkpoint_sha256=row["checkpoint_sha256"], prediction_sha256=row["prediction_sha256"],
                                            source=(paths[domain,k][1]/"per-run.csv").relative_to(root).as_posix()))
                    matched[k] = np.stack(selected)
                    native = next(r["mean_pct"] for r in source["comparison"] if r["method"] == arm and r["label_space"] == "domain")
                    pct = float(100*(matched[k] == y).mean())
                    gain = paired_gain(y, matched[1], matched[k])
                    comparisons.append(dict(domain=domain, profile=profile, method=arm, shots=k, native_images=len(labels),
                                            common_images=len(y), native_pct=native, common_pct=pct, composition_pp=pct-native,
                                            **gain))
        write_csv(out / "per-seed.csv", per_run, list(per_run[0]))
        write_csv(out / "comparison.csv", comparisons, list(comparisons[0]))
        write_predictions(out / "common-images.csv.gz", manifest)
        data = dict(identity=identity, comparisons=comparisons, unique_domain_image_pairs=len(manifest), selected_seed_domain_budgets=len(per_run),
                    files={p:file_hash(out / p) for p in ("per-seed.csv","comparison.csv","common-images.csv.gz")})
        save_json(marker, data)
        return data


def report_lines(root, names):
    data = run(root)
    if not data:
        return []
    rows = data["comparisons"]
    lines = ["### Shot counts evaluated on the same test photographs", "",
             "Each comparison keeps the same filenames, image bytes and labels at one, two, four and eight shots. "
             "Every matched-frequency photo below is absent from training and validation for every seed and budget. "
             "The 95% intervals resample target classes 10,000 times, keeping images from each class and predictions from all three seeds together.", "",
             "| Domain | Method | Common images | 1 shot | 2 shots | 4 shots | 8 shots | 1 to 8 shots, points (95% interval) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for domain, arm in sorted({(r["domain"],r["method"]) for r in rows}):
        points = {r["shots"]:r for r in rows if (r["domain"], r["method"]) == (domain, arm)}
        end = points[8]
        accuracy = " | ".join(f"{points[k]['common_pct']:.2f}%" for k in (1, 2, 4, 8))
        lines.append(f"| {names[domain]} | {arm} | {end['common_images']:,} | {accuracy} | "
                     f"{end['gain_pp']:+.2f} [{end['low_pp']:+.2f}, {end['high_pp']:+.2f}] |")
    prefix = "imagenet-shifts/dino/supplemental-budgets/common-test/pilot"
    lines += ["", f"[Source and common-set scores]({prefix}/comparison.csv) · [Seed counts and selected checkpoints]({prefix}/per-seed.csv) · "
              f"[Matched photographs and checksums]({prefix}/common-images.csv.gz)", ""]
    return lines
