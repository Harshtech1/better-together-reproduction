"""Evaluate a fixed image-prototype readout against the original few-shot classifiers."""
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .coverage import PUBLIC_VISION, methods_for
from .features import load_features
from .vision import make_probe, split_for_seed


PROTOCOL = Path(__file__).with_name("prototype_trial.json")
SEEDS = (1, 2, 3)


def fit_centroids(support, nclasses):
    x, labels = support["x"], support["y"]
    center = x.mean(dim=0)
    counts = torch.bincount(labels, minlength=nclasses)
    if len(counts) != nclasses or not counts.all():
        raise ValueError("The official support split must contain every image class")
    sums = x.new_zeros(nclasses, x.shape[1])
    sums.index_add_(0, labels, F.normalize(x - center, dim=1))
    return center, F.normalize(sums / counts[:, None], dim=1)


def normalize_scores(scores):
    return F.normalize(scores - scores.mean(dim=1, keepdim=True), dim=1)


@torch.inference_mode()
def predict(query, center, centroids, models, device):
    center, centroids = center.to(device), centroids.to(device)
    batches = {"prototype": []}
    for name in models:
        batches[name] = []
        batches[name + "_prototype"] = []
    for x in query.split(512):
        x = x.to(device)
        proto = F.normalize(x - center, dim=1) @ centroids.T
        batches["prototype"].append(proto.argmax(dim=1).cpu())
        unit_proto = normalize_scores(proto)
        for name, model in models.items():
            scores = model(x)
            batches[name].append(scores.argmax(dim=1).cpu())
            batches[name + "_prototype"].append((normalize_scores(scores) + unit_proto).argmax(dim=1).cpu())
    return {name: torch.cat(parts) for name, parts in batches.items()}


def source_report(root, dataset, shot, profile):
    methods = "_".join(methods_for(shot))
    return root / "reports" / f"{dataset}-{shot}shot-{profile}-12800-{methods}-1_2_3.json"


def run_cell(dataset, shot, profile, image, meta, device):
    from .report import write_csv

    source = source_report(OUT, dataset, shot, profile)
    report = json.loads(source.read_text())
    if (report["experiment"], report["shots"], report["profile"]) != (dataset, shot, profile):
        raise ValueError(f"Unexpected experiment in {source}")
    methods = ["unimodal", "uml_init"] + (["capacity_control"] if shot == 1 else [])
    records = {(r["seed"], r["method"]): r for r in report["records"] if r["method"] in methods}
    if set(records) != {(s, m) for s in SEEDS for m in methods}:
        raise ValueError(f"Missing control checkpoints in {source}")
    folder = OUT / "prototypes" / profile / dataset / f"{shot}shot"
    with run_lock(folder):
        protocol = dict(protocol_sha256=file_hash(PROTOCOL), implementation_sha256=file_hash(Path(__file__)),
                        source_report_sha256=file_hash(source), image_sha256=meta["sha256"], image_cache=meta["cache"],
                        runtime=environment(device), dataset=dataset, shots=shot, profile=profile)
        save_json(folder / "inputs.json", protocol)
        rows, saved_predictions = [], {}
        test = image["test"]
        nclasses = len(meta["config"]["classes"])
        for seed in SEEDS:
            support, _, split_hash = split_for_seed(image, dataset, shot, seed)
            center, centroids = fit_centroids(support, nclasses)
            models, identities = {}, {}
            for method in methods:
                row = records[seed, method]
                config = row["config"]
                if ((config["dataset"], config["shots"], config["seed"], config["method"]) != (dataset, shot, seed, method)
                        or config["image_sha256"] != meta["sha256"] or config["split_sha256"] != split_hash
                        or config["classes"] != nclasses):
                    raise ValueError(f"Image features or support identities differ for {dataset}, seed {seed}, {method}")
                candidate = fingerprint(config)
                checkpoint = OUT / "vision" / "candidates" / candidate / "model.pt"
                model = make_probe(config, device).eval()
                model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                models[method] = model
                identities[method] = (candidate, file_hash(checkpoint))
            preds = predict(test["x"], center, centroids, models, device)
            for arm, predictions in preds.items():
                correct = int((predictions == test["y"]).sum())
                if arm in methods:
                    expected = records[seed, arm]
                    if (correct, len(predictions)) != (expected["correct"], expected["n_test"]):
                        raise ValueError(f"Original test count differs for {dataset}, {shot}-shot, seed {seed}, {arm}")
                candidate, checkpoint_hash = identities.get(arm.removesuffix("_prototype"), ("", ""))
                rows.append(dict(dataset=dataset, shots=shot, profile=profile, seed=seed, arm=arm,
                                 correct=correct, n_test=len(predictions), test_pct=100 * correct / len(predictions),
                                 support_sha256=split_hash, candidate=candidate, checkpoint_sha256=checkpoint_hash,
                                 prediction_sha256=hashlib.sha256(predictions.numpy().tobytes()).hexdigest()))
            saved_predictions[seed] = preds
        save_tensor(folder / "predictions.pt", saved_predictions)
        write_csv(folder / "per-seed.csv", rows, list(rows[0]))
        means = {arm: statistics.mean(r["test_pct"] for r in rows if r["arm"] == arm) for arm in saved_predictions[1]}
        save_json(folder / "summary.json", dict(inputs=protocol, mean_test_pct=means, seeds=SEEDS))
        status(f"{dataset} {shot}-shot {profile}: UML {means['uml_init']:.2f}%, "
               f"prototype {means['prototype']:.2f}%, combined {means['uml_init_prototype']:.2f}%")


def run(datasets, shots, profile, device_name):
    device = resolve_device(device_name)
    for dataset in datasets:
        image, meta = load_features(dataset, "image")
        for shot in shots:
            run_cell(dataset, shot, profile, image, meta, device)
    from .report import report
    report()


def paired_summary(cells, comparator):
    diffs = np.array([c["uml_init_prototype"] - c[comparator] for c in cells])
    diffs[np.abs(diffs) < 1e-10] = 0  # Equal total correct across seeds can round differently.
    draws = np.random.default_rng(2025).choice(diffs, (20000, len(diffs)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return dict(change_pp=float(diffs.mean()), lower_95_pp=float(low), upper_95_pp=float(high),
                datasets_improved=int((diffs > 0).sum()))


def report_lines(root):
    from .report import write_csv

    directory = root / "prototypes"
    lines = []
    macro_rows, dataset_rows = [], []
    for profile in ("pilot", "paper"):
        for shot in (1, 2, 4):
            cells = []
            for dataset in PUBLIC_VISION:
                folder = directory / profile / dataset / f"{shot}shot"
                if not (folder / "summary.json").is_file():
                    continue
                run = json.loads((folder / "summary.json").read_text())
                inputs = run["inputs"]
                if ((inputs["dataset"], inputs["shots"], inputs["profile"]) != (dataset, shot, profile)
                        or inputs["protocol_sha256"] != file_hash(PROTOCOL) or run["seeds"] != list(SEEDS)
                        or inputs["source_report_sha256"] != file_hash(source_report(root, dataset, shot, profile))):
                    raise ValueError(f"Prototype evidence disagrees with its inputs in {folder}")
                means = run["mean_test_pct"]
                cells.append(means)
                dataset_rows.append(dict(profile=profile, shots=shot, dataset=dataset, **means,
                                         gain_over_uml_pp=means["uml_init_prototype"] - means["uml_init"],
                                         per_seed=str((folder / "per-seed.csv").relative_to(directory))))
            if len(cells) != len(PUBLIC_VISION):
                if cells:
                    lines.append(f"| {profile} | {shot} | {len(cells)}/9 | — | — | — | — | — |")
                continue
            macro = {arm: statistics.mean(c[arm] for c in cells) for arm in cells[0]}
            for comparator in cells[0]:
                if comparator != "uml_init_prototype":
                    result = paired_summary(cells, comparator)
                    macro_rows.append(dict(profile=profile, shots=shot, comparator=comparator,
                                           combined_pct=macro["uml_init_prototype"], comparator_pct=macro[comparator], **result))
            delta = next(r for r in macro_rows if (r["profile"], r["shots"], r["comparator"]) == (profile, shot, "uml_init"))
            lines.append(f"| {profile} | {shot} | 9/9 | {macro['uml_init']:.2f}% | {macro['prototype']:.2f}% | "
                         f"{macro['unimodal_prototype']:.2f}% | {macro['uml_init_prototype']:.2f}% | "
                         f"{delta['change_pp']:+.2f} [{delta['lower_95_pp']:+.2f}, {delta['upper_95_pp']:+.2f}] |")
    if not dataset_rows:
        return []
    fields = list(dict.fromkeys(k for row in dataset_rows for k in row))
    write_csv(directory / "datasets.csv", dataset_rows, fields)
    links = "[Dataset scores](prototypes/datasets.csv) · [Trial protocol](../../reproduction/prototype_trial.json)"
    if macro_rows:
        write_csv(directory / "comparisons.csv", macro_rows, list(macro_rows[0]))
        links += " · [Paired comparisons against every control](prototypes/comparisons.csv)"
    for profile in ("pilot", "paper"):
        verified = root / "checks" / "prototypes" / profile / "summary.json"
        if verified.is_file():
            audit = json.loads(verified.read_text())
            detail = verified.parent.relative_to(root) / "per-dataset-shot.csv"
            links += f" · [{audit['predictions']:,} checked {profile} predictions]({detail})"
    primary = next((r for r in macro_rows if (r["profile"], r["shots"], r["comparator"]) == ("pilot", 1, "uml_init")), None)
    decision = []
    if primary:
        passed = primary["change_pp"] >= 1 and primary["lower_95_pp"] > 0
        decision = ["", f"One-shot accuracy improved on {primary['datasets_improved']} of the nine datasets. The "
                    f"{primary['change_pp']:+.2f}-point mean gain {'met' if passed else 'fell short of'} the preset "
                    "criterion of at least one point and a positive lower bootstrap bound."]
    return ["", "## Image prototypes with text-initialized UML", "",
            "The class prototypes use only labeled images from the official support split. Each test image receives two "
            "equally weighted scores after centering and normalizing each score vector across classes. The primary endpoint "
            "uses the one-shot fixed-settings UML checkpoint and the same three seeds on all nine datasets. The interval "
            "resamples datasets after pairing methods by split. This experiment was designed after the original baseline scores were known.", "",
            "| Profile | Shots | Datasets | UML | Prototype alone | Image-only classifier + prototype | UML + prototype | Gain over UML in pp [95% interval] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|", *lines, *decision, "", links, ""]
