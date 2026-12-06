"""Verify stored prototype predictions against image labels and the separate checkpoint replay."""
import csv
import hashlib
import json
import math
from collections import defaultdict

import torch

from .common import OUT, file_hash, run_lock, save_json, status
from .coverage import PUBLIC_VISION
from .features import load_features
from .prototypes import PROTOCOL, SEEDS, source_report
from .report import write_csv


def run(profile):
    baselines = {}
    for path in (OUT / "checks/table2").glob("*/summary.json"):
        saved = json.loads(path.read_text())
        if not saved["success"] or saved["profile"] != profile:
            continue
        with (path.parent / "per-checkpoint.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                ds, shot = row["dataset"], int(row["shots"])
                name = source_report(OUT, ds, shot, profile).name
                # Early pilot audits identify a model by its exact weight and prediction hashes.
                source = saved.get("report_sha256s", {}).get(name)
                key = (ds, shot, int(row["seed"]), row["method"], row["checkpoint_sha256"], row["prediction_sha256"])
                baselines.setdefault(key, set()).add(source)
    checks = []
    destination = OUT / "checks" / "prototypes" / profile
    with run_lock(destination):
        for dataset in PUBLIC_VISION:
            folders = sorted((OUT / "prototypes" / profile / dataset).glob("*/summary.json"))
            if not folders:
                continue
            image, meta = load_features(dataset, "image")
            labels = image["test"]["y"]
            for path in folders:
                summary = json.loads(path.read_text())
                inputs = summary["inputs"]
                shot = inputs["shots"]
                source = file_hash(source_report(OUT, dataset, shot, profile))
                if ((inputs["dataset"], inputs["profile"], inputs["image_sha256"], inputs["source_report_sha256"],
                     inputs["protocol_sha256"]) != (dataset, profile, meta["sha256"], source, file_hash(PROTOCOL))):
                    raise ValueError(f"Inconsistent study inputs in {path}")
                base_arms = {"unimodal", "uml_init"} | ({"capacity_control"} if shot == 1 else set())
                all_arms = base_arms | {arm + "_prototype" for arm in base_arms} | {"prototype"}
                pending = {(seed, arm) for seed in SEEDS for arm in all_arms}
                guesses = torch.load(path.parent / "predictions.pt", weights_only=True, map_location="cpu")
                if set(guesses) != set(SEEDS) or any(set(arms) != all_arms for arms in guesses.values()):
                    raise ValueError(f"Incomplete prediction vectors in {path.parent}")
                totals = defaultdict(int)
                with (path.parent / "per-seed.csv").open(newline="") as stream:
                    for row in csv.DictReader(stream):
                        seed, arm = int(row["seed"]), row["arm"]
                        pending.remove((seed, arm))
                        pred = guesses[seed][arm]
                        digest = hashlib.sha256(pred.numpy().tobytes()).hexdigest()
                        correct = int((pred == labels).sum())
                        if (pred.shape != labels.shape or digest != row["prediction_sha256"] or
                                (correct, len(labels)) != (int(row["correct"]), int(row["n_test"])) or
                                not math.isclose(float(row["test_pct"]), 100 * correct / len(labels), abs_tol=1e-10)):
                            raise ValueError(f"Stored predictions differ from the score for {dataset} {shot} {seed} {arm}")
                        if arm in base_arms:
                            sources = baselines.get((dataset, shot, seed, arm, row["checkpoint_sha256"], digest), set())
                            if source not in sources and None not in sources:
                                raise ValueError(f"Independent checkpoint replay missing or different for {dataset} {shot} {seed} {arm}")
                        totals[arm] += correct
                if pending or set(summary["mean_test_pct"]) != all_arms or any(
                        not math.isclose(summary["mean_test_pct"][arm], 100 * n / (len(SEEDS) * len(labels)), abs_tol=1e-10)
                        for arm, n in totals.items()):
                    raise ValueError(f"Aggregate accuracy differs from the per-seed counts in {path}")
                checks.append(dict(dataset=dataset, shots=shot, source_report_sha256=source, summary_sha256=file_hash(path),
                                   vectors=len(SEEDS)*len(all_arms), independent_baselines=len(SEEDS)*len(base_arms),
                                   predictions=len(SEEDS)*len(all_arms)*len(labels)))
        if not checks:
            raise FileNotFoundError(f"No completed {profile} prototype comparison")
        write_csv(destination / "per-dataset-shot.csv", checks, list(checks[0]))
        totals = {key: sum(r[key] for r in checks) for key in ("vectors", "independent_baselines", "predictions")}
        save_json(destination / "summary.json", dict(profile=profile, dataset_shot_cells=len(checks), **totals))
        status(f"Verified {totals['predictions']:,} {profile} predictions across {len(checks)} comparisons. "
               f"All {totals['independent_baselines']} baseline vectors match the independent checkpoint replay.")
