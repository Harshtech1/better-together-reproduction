"""Figure 32. Compare frozen caption encoders on the same few-shot SUN397 image probes."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch

from . import vision
from .audit import predictions
from .common import OUT, VISION, environment, file_hash, resolve_device, run_lock, save_json, status
from .coverage import CLIP_SHOTS, LANGUAGE_ENCODERS
from .features import benchmark, load_features, text_examples
from .prompts import fit_condition
from .report import write_csv


REFERENCE = Path(__file__).with_name("language_reference.csv")
SEEDS = (1,2,3)


def references():
    with REFERENCE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    points = {(r["encoder"],int(r["shots"])): float(r["paper_plot_pct"]) for r in rows}
    expected = {(name, s) for name in LANGUAGE_ENCODERS for s in CLIP_SHOTS}
    if len(rows) != len(expected) or set(points) != expected:
        raise ValueError("Figure 32 needs five shot counts and five plotted series")
    return points


def study_inputs(name, feature_device):
    if name == "image_only":
        return None, None, None
    if name == "openllama":
        text, meta = load_features("sun397", "text")
        descriptor = VISION / "descriptions/cupl/descriptors_sun397.json"
        if meta["config"]["data"] != file_hash(descriptor):
            raise ValueError("OpenLLaMA embeddings use different class descriptions")
        manifest = OUT / "features/sun397/text.json"
    else:
        from .language_features import extract
        text, meta, manifest = extract(name, resolve_device(feature_device))
    _, expected_labels, missing = text_examples(benchmark("sun397"), "sun397")
    if missing or text["y"].tolist() != expected_labels:
        raise ValueError(f"Figure 32 caption rows differ for {name}")
    return text, meta, manifest


def run(name, shots_list, profile, device_name, feature_device):
    device = resolve_device(device_name)
    published = references()
    text, tmeta, manifest = study_inputs(name, feature_device)
    images, imeta = load_features("sun397", "image")
    classes = imeta["config"]["classes"]
    if tmeta and classes != tmeta["config"]["classes"]:
        raise ValueError("Image and caption class IDs differ")
    method = "unimodal" if text is None else "uml_init"
    base = dict(dataset="sun397", method=method, max_steps=12800, classes=len(classes),
                image_dim=images["train"]["x"].shape[1], text_dim=0 if text is None else text["x"].shape[1],
                image_sha256=imeta["sha256"], text_sha256=None if tmeta is None else tmeta["sha256"],
                implementation=file_hash(Path(vision.__file__)), environment=environment(device))
    for shots in shots_list:
        folder = OUT / "language-encoders" / profile / name / f"{shots}shot"
        with run_lock(folder):
            split = {s: vision.split_for_seed(images, "sun397", shots, s) for s in SEEDS}
            info = dict(dataset="sun397", encoder=name, shots=shots, seeds=list(SEEDS), profile=profile,
                        image_manifest="features/sun397/image.json", text_manifest=str(manifest.relative_to(OUT)) if manifest else None,
                        text_manifest_sha256=file_hash(manifest) if manifest else None, base=base,
                        descriptor_sha256=file_hash(VISION / "descriptions/cupl/descriptors_sun397.json") if tmeta else None,
                        split_sha256={str(s): split[s][2] for s in SEEDS}, reference_sha256=file_hash(REFERENCE),
                        study_sha256=file_hash(Path(__file__)), probe_selection_sha256=file_hash(Path(fit_condition.__code__.co_filename)))
            save_json(folder / "protocol.json", info)
            records, validation = [], []
            for seed in SEEDS:
                tr, val, split_id = split[seed]
                config = dict(base, shots=shots, seed=seed, split_sha256=split_id)
                row, candidates = fit_condition(config, tr, val, images["test"], text, "cupl" if text is not None else "none",
                                                None, profile, device)
                winner = max(candidates, key=lambda c: c["validation_pct"])
                if winner["candidate"] != row["candidate"] or sum(r["selected"] for r in candidates) != 1:
                    raise ValueError(f"Validation winner differs for {name}, {shots} shots, seed {seed}")
                checkpoint = OUT / row["candidate"] / "model.pt"
                weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                pred = predictions(images["test"]["x"], weights, device)
                digest = hashlib.sha256(pred.numpy().astype("<i8",copy=False).tobytes()).hexdigest()
                if (digest != row["prediction_sha256"] or int((pred == images["test"]["y"]).sum()) != row["correct"]
                        or len(pred) != row["n_test"]):
                    raise ValueError(f"Figure 32 checkpoint replay differs for {name}, {shots} shots, seed {seed}")
                records.append(dict(encoder=name, shots=shots, **row))
                validation.extend(dict(encoder=name, shots=shots, **c) for c in candidates)
                write_csv(folder / "per-seed.csv", records, list(records[0]))
                status(f"SUN397 {name}, {shots}-shot seed {seed}: {row['test_pct']:.2f}%")
            write_csv(folder / "validation.csv", validation, list(validation[0]))
            values = [r["test_pct"] for r in records]
            local, target = statistics.mean(values), published[name, shots]
            save_json(folder / "summary.json", dict(protocol=info, local_pct=local, sample_sd=statistics.stdev(values),
                      paper_plot_pct=target, gap_pp=local-target, fits=len(validation),
                      predictions=sum(row["n_test"] for row in records), per_seed_sha256=file_hash(folder / "per-seed.csv"),
                      validation_sha256=file_hash(folder / "validation.csv")))
