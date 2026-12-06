"""Independently replay unaligned ESC decisions by filename using one float64 matrix per head."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .audio import class_maps
from .audio_audit import fold_members
from .audio_prototypes import bootstrap_classes, prediction_hash
from .common import OUT, file_hash, run_lock, save_json
from .esc_dino import load_inputs, read_csv, settings
from .esc_dino_inputs import BASE
from .esc_dino_report import completed, current_audit
from .report import write_csv


def audit(source, profile, folder, result, loaded):
    images, image_splits, banks, inputs = loaded
    dest = folder / "audit"
    with run_lock(dest):
        source_hash = file_hash(folder / "summary.json")
        identity = dict(source=source_hash, implementation=file_hash(Path(__file__)))
        marker = dest / "summary.json"
        if current_audit(folder, result):
            return
        config = result["identity"]
        if any(config[k] != h for k, h in inputs.items()):
            raise ValueError("The input features differ from the trained unaligned classifiers")
        target, n, k = config["target"], config["subset"], config["shots"]
        mapping = class_maps()[n]
        global_labels = sorted(mapping)
        category = {mapping[c]: i for i, c in enumerate(global_labels)}
        sound = banks["acoustic_manifest"]
        files = {f: i for i, f in enumerate(sound["files"])}
        metadata = [dict(filename=f, category=c, fold=int(z)) for f,c,z in
                    zip(sound["files"], sound["categories"], sound["folds"], strict=True)]
        recorded = defaultdict(list)
        with gzip.open(folder / "predictions.csv.gz", "rt") as fh:
            for row in csv.DictReader(fh):
                recorded[int(row["fold"]), int(row["seed"])].append(row)
        splits = json.loads((folder / "splits.json").read_text())
        candidates = defaultdict(list)
        for row in read_csv(folder / "validation.csv"):
            candidates[int(row["fold"]), int(row["seed"]), row["arm"]].append(row)
        verified, near, scores = [], [], defaultdict(list)
        for row in read_csv(folder / "per-run.csv"):
            arm, fold, seed = row["arm"], int(row["fold"]), int(row["seed"])
            recorded_split = splits[str(fold)]
            sound_split = fold_members(metadata, mapping, fold, k)
            if any(sound_split[p] != recorded_split["audio"][q] for p, q in (("train","train"),("validation","val"),("test","test"))):
                raise ValueError("An original waveform filename moved between ESC folds")
            photo_split = {part: [key for key in keys if int(images["y"][images["index"][key]]) in mapping]
                           for part, keys in image_splits[f"{k}/{fold}"].items()}
            if photo_split != recorded_split["image"]:
                raise ValueError("A DINOv2 photo identifier differs from the precomputed split")
            observations = recorded[fold, seed]
            if target == "audio":
                names = sound_split["test"]
                ids = [files[name] for name in names]
                x = sound["x"][ids].numpy()
                y = np.array([category[sound["categories"][i]] for i in ids])
            else:
                names = photo_split["test"]
                ids = [images["index"][name] for name in names]
                x = images["x"][ids].numpy()
                y = np.array([global_labels.index(int(images["y"][i])) for i in ids])
            if names != [r["item"] for r in observations] or not np.array_equal(y, [int(r["label"]) for r in observations]):
                raise ValueError("Held-out IDs or labels disagree with their original recordings or photos")
            original = np.array([int(r[arm]) for r in observations])
            archived = row["original_figure6"] == "True"
            model_dir = (OUT / "audio-unaligned/candidates" if archived else BASE / "candidates") / row["candidate"]
            model_file = model_dir / "model.pt"
            if file_hash(model_file) != row["checkpoint_sha256"] or prediction_hash(torch.from_numpy(original)) != row["test_predictions_sha256"]:
                raise ValueError("Selected ESC model or original held-out predictions changed")
            if not archived:
                grid = candidates.pop((fold, seed, arm))
                auxiliary = None if arm.endswith("_only") else arm.split("_")[1]
                if len(grid) != len(settings(profile, auxiliary)):
                    raise ValueError("The declared search omitted validation candidates")
                for candidate in grid:
                    path = BASE / "candidates" / candidate["candidate"] / "validation.json"
                    if (file_hash(path) != candidate["validation_sha256"] or
                            float(candidate["validation_pct"]) != json.loads(path.read_text())["validation_pct"]):
                        raise ValueError("The recorded validation objective differs from the fitted probe")
                if max(grid, key=lambda c: float(c["validation_pct"]))["candidate"] != row["candidate"]:
                    raise ValueError("Held-out decisions used a different validation winner")
            weights = torch.load(model_file, weights_only=True, map_location="cpu")
            head = weights["head.weight"].numpy().astype(np.float64)
            if "project.weight" in weights:
                head = head @ weights["project.weight"].numpy().astype(np.float64)
            logits = (x.astype(np.float64) @ head.T) * float(weights["img_scale"])
            replay = logits.argmax(1)
            for i in np.flatnonzero(original != replay):
                gap = float(logits[i, replay[i]] - logits[i, original[i]])
                if gap > 1e-4 * max(1., float(abs(logits[i]).max())):
                    raise ValueError(f"Unexplained prediction difference for {arm} on {names[i]}")
                near.append(dict(arm=arm, fold=fold, seed=seed, item=names[i], original=original[i], float64=replay[i], logit_gap=gap))
            counts = np.bincount(y, minlength=n)
            correct = np.bincount(y, weights=original == y, minlength=n)
            if int(correct.sum()) != int(row["correct"]) or len(y) != int(row["total"]):
                raise ValueError("Per-run ESC counts differ from the archived decisions")
            scores[arm].append(100 * correct / counts)
            verified.append(dict(arm=arm, fold=fold, seed=seed, items=len(y), float64_agreements=int((original==replay).sum()),
                                 checkpoint_sha256=row["checkpoint_sha256"], float64_predictions_sha256=prediction_hash(torch.from_numpy(replay))))
        if candidates or len(verified) != 75:
            raise ValueError("The unaligned ESC audit must cover all 75 selected heads and their validation grids")
        means = {arm: np.mean(values, axis=0) for arm, values in scores.items()}
        for effect in result["effects"]:
            mu = means[effect["arm"]]
            gains = mu - means[target + "_only"]
            lo, hi = bootstrap_classes(gains)
            np.testing.assert_allclose([mu.mean(), gains.mean(), lo, hi],
                                       [effect[v] for v in ("macro_pct", "gain_pp", "low_pp", "high_pp")], atol=1e-10)
        write_csv(dest / "per-run.csv", verified, list(verified[0]))
        write_csv(dest / "near-ties.csv", near, ["arm","fold","seed","item","original","float64","logit_gap"])
        total = sum(r["items"] for r in verified)
        save_json(marker, dict(identity=identity, heads=len(verified), decisions=total, float64_agreements=total-len(near),
                               files={p:file_hash(dest / p) for p in ("per-run.csv", "near-ties.csv")}))
        print(f"{source} {profile} {target} ESC-{n} {k}-shot: {total-len(near):,}/{total:,} float64 agreements", flush=True)


def run(source, profiles):
    inputs = load_inputs(source)
    for profile in profiles:
        for folder, record in completed(OUT, source, profile).values():
            audit(source, profile, folder, record, inputs)
