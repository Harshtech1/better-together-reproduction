"""Evaluate audio-selected Table 25 heads on the matched, held-out ImageNet-ESC photographs."""
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import imagenet_embeddings
from .audio import class_maps, split_fold
from .audio_prototypes import BASELINES, bootstrap_classes, load_inputs, load_weights, prediction_hash, write_predictions
from .common import file_hash, fingerprint, run_lock, save_json, status
from .report import write_csv


def test_images(images, classes):
    remap = torch.full((1000,), -1)
    remap[classes] = torch.arange(len(classes))
    labels = remap[images["test_label"]]
    keep = labels >= 0
    paths = [p for p, ok in zip(images["test_path"], keep.tolist(), strict=True) if ok]
    if len(set(paths)) != 50 * len(classes) or not torch.all(labels[keep].bincount() == 50):
        raise ValueError("Expected fifty distinct held-out images per target class")
    return images["test"][keep], images["tarp_test"][keep], labels[keep], paths


@torch.inference_mode()
def run():
    images, source_id = imagenet_embeddings.load()
    directory = imagenet_embeddings.DEST / "audio-to-image"
    with run_lock(directory):
        summaries, runs, classes_rows, observations = [], [], [], []
        for (subset,mapping), shots in itertools.product(class_maps().items(), (1, 2, 4)):
            ids = sorted(mapping)
            x, independent, y, paths = test_images(images, ids)
            data, selected, source, meta = load_inputs(subset, shots, "paper")
            by_method = {m: [] for m in ("audio_only", "audio_text", "class_name")}
            for fold, seed in itertools.product(range(1,6), range(3)):
                _, text, files = split_fold(data, mapping, fold, shots)
                if dict(zip(("train","validation","test"), files)) != json.loads((source/f"split-{fold}.json").read_text()):
                    raise ValueError("Audio checkpoint training membership changed")
                weights = load_weights(selected, fold, seed, meta["feature_sha256"], fingerprint(files))
                weights["class_name"] = F.normalize(text)
                decisions = {}
                for m, w in weights.items():
                    pred = F.linear(x, w).argmax(1)
                    decisions[m] = pred
                    repeat = F.linear(independent, w).argmax(1)
                    by_method[m].append((pred == y).numpy())
                    ref = selected.get((fold, seed, m), {})
                    runs.append(dict(subset=subset, audio_shots=shots, audio_fold=fold, seed=seed, method=m,
                                     correct=int((pred==y).sum()), total=len(y), match_second_encoder=int((pred==repeat).sum()),
                                     predictions_sha256=prediction_hash(pred), second_release_sha256=prediction_hash(repeat),
                                     candidate=ref.get("candidate",""), checkpoint_sha256=ref.get("checkpoint_sha256","")))
                columns = {m:d.tolist() for m,d in decisions.items()}
                for i,(name,label) in enumerate(zip(paths,y.tolist(),strict=True)):
                    observations.append(dict(subset=subset, audio_shots=shots, audio_fold=fold, seed=seed,
                                             filename=name, imagenet_class=ids[label], target_label=label,
                                             **{m:v[i] for m,v in columns.items()}))
            correct = {m:np.mean(v, axis=0) for m,v in by_method.items()}
            per_class = []
            for c, raw in enumerate(ids):
                rows = y.numpy() == c
                values = {m:100*float(v[rows].mean()) for m,v in correct.items()}
                per_class.append(dict(subset=subset, audio_shots=shots, imagenet_class=raw, category=mapping[raw], **values))
            classes_rows.extend(per_class)
            gains = [r["audio_text"]-r["audio_only"] for r in per_class]
            summaries.append(dict(subset=subset, audio_shots=shots, test_images=len(y),
                                  **{m:100*float(v.mean()) for m,v in correct.items()},
                                  gain_pp=float(np.mean(gains)), class_bootstrap_95_pp=bootstrap_classes(gains)))
        write_predictions(directory / "predictions.csv.gz", observations)
        write_csv(directory / "per-run.csv", runs, list(runs[0]))
        write_csv(directory / "per-class.csv", classes_rows, list(classes_rows[0]))
        write_csv(directory / "comparison.csv", summaries, list(summaries[0]))
        trained = [r for r in runs if r["method"] in BASELINES]
        files = ("comparison.csv", "predictions.csv.gz", "per-run.csv", "per-class.csv")
        save_json(directory / "summary.json", dict(input_manifest_sha256=source_id, implementation_sha256=file_hash(Path(__file__)),
                  audio_selection="12-setting validation search using audio only", image_training_examples=0,
                  comparison=summaries, trained_checkpoints=len(trained), trained_head_decisions=sum(r["total"] for r in trained),
                  second_release_agreement=sum(r["match_second_encoder"] for r in trained),
                  evidence_sha256={p:file_hash(directory/p) for p in files}))
        status(f"Transferred {len(trained)} audio-selected heads to the official ImageNet-ESC test images")
