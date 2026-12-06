"""Apply the locked target-support readout to the original ESC Table 25 checkpoints."""
import csv
import gzip
import hashlib
import io
import itertools
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import prototypes
from .audio import class_maps, split_fold
from .common import OUT, atomic_write, file_hash, fingerprint, run_lock, save_json, status
from .report import write_csv


PROTOCOL = Path(__file__).with_name("prototype_audio_trial.json")
PROTOCOL_SHA = "7fbc574c150457e209fb9880b24ab796a86366c5dd6acbefacefc8e3bb06fb11"
BASELINES = ("audio_only", "audio_text")
ARMS = ("audio_only", "audio_only_prototype", "audio_text", "audio_text_prototype", "prototype")


def bootstrap_classes(gains):
    values = np.asarray(gains, dtype=np.float64)
    rng = np.random.default_rng(2025)
    means = rng.choice(values, size=(20000, len(values)), replace=True).mean(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def independent_predictions(support, labels, query, weights):
    def unit(x):
        return x / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(1e-12)

    def scores(x):
        return unit(x - x.mean(dim=1, keepdim=True))

    mean = support.mean(0)
    directions = unit(support - mean)
    classes = torch.unique(labels, sorted=True)
    centers = unit(torch.stack([directions[labels == c].mean(0) for c in classes]))
    proto = unit(query - mean) @ centers.T
    result = {"prototype": proto.argmax(1)}
    for method, weight in weights.items():
        linear = query @ weight.T
        result[method] = linear.argmax(1)
        result[method + "_prototype"] = (scores(linear) + scores(proto)).argmax(1)
    return result


def prediction_hash(pred):
    return hashlib.sha256(pred.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def load_inputs(subset, shots, profile):
    audit = OUT / "checks/audio" / profile / f"esc-{subset}-{shots}shot"
    source = OUT / "audio" / f"esc-{subset}-{shots}shot-{profile}-0_1_2"
    meta = json.loads((audit / "summary.json").read_text())
    candidates = 360 if profile == "paper" else 30
    if (meta["subset"], meta["shots"], meta["profile"], meta["checkpoints"], meta["candidates"]) != (subset, shots, profile, 30, candidates):
        raise ValueError(f"Expected an audited five-fold, three-seed ESC selection at {audit}")
    evidence = {audit / "per-checkpoint.csv": "replay_sha256", audit / "validation.csv": "grid_sha256",
                source / "summary.json": "source_sha256", source / "per-fold-seed.csv": "seed_sha256"}
    if any(file_hash(path) != meta[field] for path, field in evidence.items()):
        raise ValueError(f"ESC baseline evidence changed at {audit}")
    with (audit / "per-checkpoint.csv").open(newline="") as stream:
        selected = {(int(r["fold"]), int(r["seed"]), r["method"]): r for r in csv.DictReader(stream)}
    if set(selected) != set(itertools.product(range(1, 6), range(3), BASELINES)):
        raise ValueError(f"Incomplete ESC baseline roster in {audit}")
    for manifest in (OUT / "audio/features").glob("*/source.json"):
        info = json.loads(manifest.read_text())
        features = manifest.parent / "features.pt"
        if info["sha256"] == meta["feature_sha256"] and file_hash(features) == info["sha256"]:
            return torch.load(features, weights_only=True, map_location="cpu"), selected, source, meta
    raise ValueError(f"Missing audited ESC features {meta['feature_sha256']}")


def load_weights(selected, fold, seed, data_id, split_id):
    weights = {}
    for method in BASELINES:
        ref = selected[fold, seed, method]
        folder = OUT / "audio/candidates" / ref["candidate"]
        config = json.loads((folder / "validation.json").read_text())["config"]
        if (fingerprint(config) != folder.name or (config["data"], config["split"]) != (data_id, split_id)
                or file_hash(folder / "model.pt") != ref["checkpoint_sha256"]):
            raise ValueError(f"Changed ESC checkpoint or fold identity at {folder}")
        weights[method] = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    return weights


def class_results(rows, class_names):
    by_class = defaultdict(list)
    appearances = defaultdict(set)
    for row in rows:
        key = (row["label"], row["file"])
        pair = (row["train_fold"], row["seed"])
        if row["file_fold"] == row["train_fold"] or pair in appearances[key]:
            raise ValueError(f"Duplicate evaluation or training-fold leak for {key}")
        appearances[key].add(pair)
        by_class[row["label"]].append(row)
    if (any(len(v) != 12 for v in appearances.values()) or set(by_class) != set(range(len(class_names)))
            or len({name for _, name in appearances}) != 40 * len(class_names)):
        raise ValueError("Expected 40 distinct recordings per class, four evaluation appearances per seed")
    per_class = []
    for label, name in enumerate(class_names):
        clips = by_class[label]
        if len(clips) != 480 or len({r["file"] for r in clips}) != 40:
            raise ValueError(f"Incorrect ESC class size for {name}")
        acc = {arm: 100 * sum(r[arm] == label for r in clips) / len(clips) for arm in ARMS}
        gain = acc["audio_text_prototype"] - acc["audio_text"]
        per_class.append(dict(label=label, category=name, recordings=40, observations=len(clips), **acc, gain_pp=gain))
    return per_class


def write_predictions(path, rows):
    def write(temp):
        with temp.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    atomic_write(path, write)


def paths(subset, shots, profile):
    name = f"esc-{subset}-{shots}shot"
    return OUT / "checks/audio" / profile / name / "summary.json", OUT / "audio-prototypes" / profile / name


def current(subset, shots, profile):
    audit, dest = paths(subset, shots, profile)
    if not audit.is_file() or not (dest / "summary.json").is_file():
        return False
    saved = json.loads((dest / "summary.json").read_text())
    if saved["primary"] and not (OUT / "audio-prototypes/decision.json").is_file():
        return False
    return (saved["protocol_sha256"] == file_hash(PROTOCOL) and saved["implementation_sha256"] == file_hash(Path(__file__))
            and saved["baseline_audit_sha256"] == file_hash(audit) and all((dest / p).is_file() and file_hash(dest / p) == digest
            for p, digest in saved["evidence_sha256"].items()))


@torch.inference_mode()
def run_cell(subset, shots, profile):
    audit, dest = paths(subset, shots, profile)
    with run_lock(dest):
        if current(subset, shots, profile):
            return False
        protocol = json.loads(PROTOCOL.read_text())
        if file_hash(PROTOCOL) != PROTOCOL_SHA or file_hash(Path(prototypes.__file__)) != protocol["readout_source_sha256"]:
            raise ValueError("The locked audio protocol or target-support readout has changed")
        data, selected, source, meta = load_inputs(subset, shots, profile)
        maps = class_maps()
        mapping = maps[subset]
        class_names = [mapping[i] for i in sorted(mapping)]
        file_folds = dict(zip(data["files"], data["folds"].tolist()))
        observations, metrics = [], []
        for fold in range(1, 6):
            parts, _, files = split_fold(data, mapping, fold, shots)
            if dict(zip(("train", "validation", "test"), files)) != json.loads((source / f"split-{fold}.json").read_text()):
                raise ValueError(f"Support or evaluation file identities changed for fold {fold}")
            split_id = fingerprint(files)
            support, labels = parts[0]
            query, truth = parts[2]
            support, query = F.normalize(support), F.normalize(query)
            center, centroids = prototypes.fit_centroids({"x": support, "y": labels}, subset)
            for seed in range(3):
                weights = load_weights(selected, fold, seed, meta["feature_sha256"], split_id)
                models = {m: partial(F.linear, weight=w) for m, w in weights.items()}
                pred = prototypes.predict(query, center, centroids, models, "cpu")
                replay = independent_predictions(support, labels, query, weights)
                if any(not torch.equal(pred[m], replay[m]) for m in ARMS):
                    raise ValueError(f"Independent audio readout differs at fold {fold}, seed {seed}")
                for arm in ARMS:
                    correct = int((pred[arm] == truth).sum())
                    digest = prediction_hash(pred[arm])
                    base = selected.get((fold, seed, arm.removesuffix("_prototype")), {})
                    if arm in BASELINES and (digest != base["predictions_sha256"] or correct != int(base["correct"])):
                        raise ValueError(f"Held-out baseline predictions differ for {arm}, fold {fold}, seed {seed}")
                    metrics.append(dict(fold=fold, seed=seed, arm=arm, correct=correct, n_test=len(truth),
                                        test_pct=100 * correct / len(truth), split_id=split_id,
                                        checkpoint_sha256=base.get("checkpoint_sha256", ""), candidate=base.get("candidate", ""),
                                        prediction_sha256=digest))
                columns = {arm: pred[arm].tolist() for arm in ARMS}
                for i, (name, y) in enumerate(zip(files[2], truth.tolist())):
                    observations.append(dict(file=name, file_fold=file_folds[name], train_fold=fold, seed=seed,
                                             category=class_names[y], label=y, **{m: col[i] for m, col in columns.items()}))
        per_class = class_results(observations, class_names)
        means = {arm: float(np.mean([r[arm] for r in per_class])) for arm in ARMS}
        gains = [r["gain_pp"] for r in per_class]
        gain = float(np.mean(gains))
        ci = bootstrap_classes(gains)
        write_predictions(dest / "predictions.csv.gz", observations)
        write_csv(dest / "per-class.csv", per_class, list(per_class[0]))
        write_csv(dest / "per-fold-seed.csv", metrics, list(metrics[0]))
        primary = (subset, shots, profile) == (27, 1, "paper")
        outcome = dict(subset=subset, shots=shots, profile=profile, primary=primary, mean_test_pct=means,
                       gain_pp=gain, class_bootstrap_95_pp=ci, positive_classes=sum(g > 0 for g in gains),
                       unchanged_classes=sum(g == 0 for g in gains), unique_recordings=subset * 40,
                       observations=len(observations), replayed_arm_predictions=len(observations)*len(ARMS),
                       overlap_classes=len(set(maps[19].values()) & set(maps[27].values())),
                       matched_baselines=30, validation_candidates=meta["candidates"], baseline_audit_sha256=file_hash(audit),
                       feature_sha256=meta["feature_sha256"], protocol_sha256=PROTOCOL_SHA, implementation_sha256=file_hash(Path(__file__)),
                       recorded_utc=datetime.now(timezone.utc).isoformat(),
                       evidence_sha256={p: file_hash(dest / p) for p in ("predictions.csv.gz", "per-class.csv", "per-fold-seed.csv")})
        if primary:
            outcome["criterion_met"] = gain >= 1.0 and ci[0] > 0
            save_json(OUT / "audio-prototypes/decision.json", outcome)
        save_json(dest / "summary.json", outcome)
        status(f"ESC-{subset} {shots}-shot {profile}, UML {means['audio_text']:.3f}%, combined {means['audio_text_prototype']:.3f}%, gain {gain:+.3f} pp, class interval {ci}")
        return True


def run(subsets, shots, profile, wait=False):
    pending = set(itertools.product(subsets, shots))
    while pending:
        changed = False
        for subset, shot in sorted(pending):
            audit, _ = paths(subset, shot, profile)
            if wait and not audit.is_file():
                continue
            changed = run_cell(subset, shot, profile) or changed
            pending.remove((subset, shot))
        if changed:
            from .report import report
            report()
        if pending:
            time.sleep(30)
