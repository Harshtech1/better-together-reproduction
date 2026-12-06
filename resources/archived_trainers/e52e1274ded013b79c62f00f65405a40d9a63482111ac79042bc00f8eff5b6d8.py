"""Recover Table 23 differences from paired decisions on two releases of the same images."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import vision
from .audio_prototypes import prediction_hash
from .common import file_hash, fingerprint, run_lock, save_json, save_tensor
from .report import write_csv


METHODS = ("unimodal", "uml", "uml_init")
RELEASES = ("test", "second")


@torch.inference_mode()
def initial_predictions(base, config):
    mode = config["text_shots"]
    if mode not in ("average", "15"):
        raise ValueError("Unexpected Table 23 text initialization")
    identity = dict(inputs=config["features"], mode=mode, seed=config["seed"] if mode == "15" else None,
                    trainer=config["trainer"], implementation=file_hash(Path(__file__)))
    location = base / "text-priors" / fingerprint(identity)
    if config["trainer"] != file_hash(Path(vision.__file__)):
        raise ValueError("The native definition of the ImageNet text initializer changed")
    with run_lock(location):
        marker = location / "summary.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved["identity"] == identity and file_hash(location / "decisions.pt") == saved["sha256"]:
                return torch.load(location / "decisions.pt", weights_only=True, map_location="cpu")
        sources = {}
        for part, key in (("inputs","image"), ("text","text")):
            meta = base / part / "summary.json"
            features = base / part / "features.pt"
            if file_hash(meta) != identity["inputs"][key] or file_hash(features) != json.loads(meta.read_text())["files"]["features.pt"]:
                raise ValueError("The image or caption source used for the initialization control changed")
            sources[key] = torch.load(features, weights_only=True, map_location="cpu", mmap=True)
        text, image = sources["text"], sources["image"]
        tx, ty = text["x"], text["y"]
        if mode == "15":
            sampler = torch.Generator().manual_seed(config["seed"])
            members = [(ty == i).nonzero().flatten() for i in range(1000)]
            indices = torch.cat([group[torch.randperm(len(group), generator=sampler)[:15]] for group in members])
            tx, ty = tx[indices], ty[indices]
        weights = F.normalize(vision.class_means(tx, ty, 1000), dim=1)
        scale = torch.tensor(config["logit"]).exp().item()
        predictions = {"weights": weights, "labels": image["test_y"]}
        for name, x in (("test", image["test_x"]), ("second", image["second_test"])):
            predictions[name] = torch.cat([(F.linear(batch, weights) * scale).argmax(1)
                                           for batch in x.split(512)]).to(torch.int16)
        save_tensor(location / "decisions.pt", predictions)
        save_json(marker, dict(identity=identity, sha256=file_hash(location / "decisions.pt")))
        return predictions


def recover(root, folder):
    destination = folder / "paired"
    with run_lock(destination):
        identity = dict(source=file_hash(folder / "summary.json"), implementation=file_hash(Path(__file__)))
        marker = destination / "summary.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved["identity"] == identity and all(file_hash(destination / p) == h for p, h in saved["files"].items()):
                return saved
        decisions = torch.load(folder / "decisions.pt", weights_only=True, map_location="cpu")
        labels = decisions["y"].numpy().astype(np.int64)
        counts = np.bincount(labels)
        if len(decisions["paths"]) != 50000 or len(set(decisions["paths"])) != 50000 or not np.array_equal(counts, np.full(1000, 50)):
            raise ValueError("ImageNet paired comparison requires each of the 50,000 official test images")
        with (folder / "per-run.csv").open(newline="") as stream:
            runs = list(csv.DictReader(stream))
        keys = [(int(row["seed"]), row["method"]) for row in runs]
        expected = set(itertools.product((1, 2, 3), METHODS))
        if len(keys) != len(expected) or set(keys) != expected or set(decisions["predictions"]) != {f"{s}/{m}" for s, m in expected}:
            raise ValueError("Incomplete ImageNet seed and method pairing")

        # Each class mean retains the same 50 photographs and the same three trained seeds.
        rates = {(release, method): np.zeros(len(counts)) for release, method in itertools.product(RELEASES, (*METHODS, "text_prior"))}
        class_rows = []
        prior_runs = []
        for row in runs:
            seed, method = int(row["seed"]), row["method"]
            predictions = decisions["predictions"][f"{seed}/{method}"]
            checkpoint = root / row["candidate"] / "model.pt"
            if file_hash(checkpoint) != row["checkpoint_sha256"] or prediction_hash(predictions["test"]) != row["predictions_sha256"]:
                raise ValueError("The ImageNet checkpoint or its test decisions differ from the run record")
            agreement = (predictions["test"].numpy() == predictions["second"].numpy()).sum()
            if agreement != int(row["second_agrees"]):
                raise ValueError("Disagreement across image preprocessing releases differs from the run record")
            for release, field in (("test", "test_pct"), ("second", "second_test_pct")):
                values = predictions[release].numpy()
                if values.shape != labels.shape or np.any((values < 0) | (values >= len(counts))):
                    raise ValueError("Unexpected ImageNet classification decisions")
                hits = values == labels
                if abs(hits.mean() * 100 - float(row[field])) > 1e-9:
                    raise ValueError("The per-run ImageNet accuracy differs from the saved decisions")
                if release == "test" and (hits.sum() != int(row["correct"]) or len(hits) != int(row["total"])):
                    raise ValueError("The ImageNet run counts differ from its recorded predictions")
                correct = np.bincount(labels[hits], minlength=len(counts))
                rates[release, method] += correct / counts * (100 / 3)
                class_rows.extend(dict(seed=seed, method=method, release=release, label=i, correct=int(n), total=int(counts[i]))
                                  for i, n in enumerate(correct))
            if method == "uml_init":
                config = json.loads(checkpoint.with_name("validation.json").read_text())["config"]
                if fingerprint(config) != checkpoint.parent.name or config["seed"] != seed or config["method"] != method:
                    raise ValueError("The selected initialization configuration differs from the trained checkpoint")
                initial = initial_predictions(root / "imagenet-vitb16", config)
                if not np.array_equal(initial["labels"].numpy(), labels):
                    raise ValueError("Caption-only decisions refer to different ImageNet labels")
                for release in RELEASES:
                    zero = initial[release].numpy()
                    correct = np.bincount(labels[zero == labels], minlength=len(counts))
                    rates[release, "text_prior"] += correct / counts * (100 / 3)
                    class_rows.extend(dict(seed=seed, method="text_prior", release=release, label=i, correct=int(n), total=int(counts[i]))
                                      for i, n in enumerate(correct))
                    prior_runs.append(dict(seed=seed, release=release, text_shots=config["text_shots"], selected_step=int(row["selected_step"]),
                                           zero_correct=int(correct.sum()), fitted_correct=int((predictions[release].numpy() == labels).sum()),
                                           changed_predictions=int((zero != predictions[release].numpy()).sum()), images=len(labels),
                                           zero_predictions_sha256=prediction_hash(initial[release]),
                                           fitted_predictions_sha256=prediction_hash(predictions[release])))

        pairs = [((release, a), (release, b)) for release in RELEASES for a, b in itertools.combinations(METHODS, 2)]
        pairs.extend((("test", m), ("second", m)) for m in METHODS)
        pairs.extend(((release, "text_prior"), (release, "uml_init")) for release in RELEASES)
        differences = np.stack([rates[b] - rates[a] for a, b in pairs], axis=1)
        rng = np.random.default_rng(2025)
        bootstrap = np.empty((20000, len(pairs)))
        for start in range(0, len(bootstrap), 100):
            sampled_classes = rng.integers(len(counts), size=(100, len(counts)))
            bootstrap[start:start + 100] = differences[sampled_classes].mean(axis=1)
        bounds = np.quantile(bootstrap, [.025, .975], axis=0)
        comparisons = []
        for j, (a, b) in enumerate(pairs):
            comparisons.append(dict(before_release=a[0], before_method=a[1], after_release=b[0], after_method=b[1],
                                    before_pct=float(rates[a].mean()), after_pct=float(rates[b].mean()),
                                    gain_pp=float(rates[b].mean() - rates[a].mean()), lower_pp=float(bounds[0, j]),
                                    upper_pp=float(bounds[1, j])))
        write_csv(destination / "by-class.csv", class_rows, list(class_rows[0]))
        write_csv(destination / "comparison.csv", comparisons, list(comparisons[0]))
        write_csv(destination / "initialization.csv", prior_runs, list(prior_runs[0]))
        result = dict(identity=identity, images=len(labels), classes=len(counts), decisions=len(labels)*len(runs)*len(RELEASES),
                      interval="20,000 paired bootstrap samples of classes conditional on the three trained seeds",
                      comparisons=comparisons, files={p: file_hash(destination / p) for p in ("by-class.csv", "comparison.csv", "initialization.csv")})
        save_json(marker, result)
        return result
