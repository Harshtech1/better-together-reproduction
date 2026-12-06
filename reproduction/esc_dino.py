"""Run the unaligned image and audio arms using the same target splits and optimizer as Figure 6."""
import csv
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import audio, audio_figure_audit, vision
from .audio_prototypes import bootstrap_classes, prediction_hash, write_predictions
from .audit import predictions
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .esc_dino_inputs import BASE, FOLDS
from .report import write_csv


SEEDS = (0, 1, 2)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_inputs(source):
    folder = BASE / source / "inputs"
    meta = json.loads((folder / "summary.json").read_text())
    if any(file_hash(folder / p) != h for p, h in meta["files"].items()):
        raise ValueError("The DINOv2 source photos or their signed splits have changed")
    images = torch.load(folder / "features.pt", map_location="cpu", weights_only=True)
    images["index"] = {key: i for i, key in enumerate(images["ids"])}
    roster = read_csv(folder / "images.csv")
    if [r["id"] for r in roster] != images["ids"] or [int(r["class"]) for r in roster] != images["y"].tolist():
        raise ValueError("The DINOv2 embeddings disagree with their photograph labels")
    sample_audit = OUT / "checks/figure6/pilot/esc-19-1shot/summary.json"
    pinned = json.loads(sample_audit.read_text())["original_inputs"]
    banks, digests = {}, {}
    for name, kind in (("acoustic_manifest", "audio/features"), ("text_manifest", "audio-unaligned/text")):
        path, = (p for p in (OUT / kind).glob("*/source.json") if file_hash(p) == pinned[name])
        digest = json.loads(path.read_text())["sha256"]
        if file_hash(path.parent / "features.pt") != digest:
            raise ValueError("The Figure 6 embedding bank has changed")
        banks[name] = torch.load(path.parent / "features.pt", map_location="cpu", weights_only=True)
        digests[name] = digest
    _, _, audited = audio_figure_audit.caches(digests["acoustic_manifest"], digests["text_manifest"])
    if audited != pinned:
        raise ValueError("The published ESC files and CuPL captions differ from the previous checkpoint replay")
    return images, json.loads((folder / "splits.json").read_text()), banks, dict(
        image_manifest=file_hash(folder / "summary.json"), **digests)


def remap(bank, names, labels):
    ids = [bank["index"][key] for key in names if int(bank["y"][bank["index"][key]]) in labels]
    return dict(x=bank["x"][ids], y=torch.tensor([labels[int(bank["y"][i])] for i in ids])), [bank["ids"][i] for i in ids]


def settings(profile, auxiliary):
    if profile == "pilot":
        return [(.001, 0., 8, True, 1. if auxiliary else 0., "average" if auxiliary == "text" else "all" if auxiliary else "none")]
    options = list(vision.hyperparams("paper", bool(auxiliary)))
    if auxiliary and auxiliary != "text":
        options = list(dict.fromkeys((*row[:5], "all") for row in options))
    return options


def fit(base, train, valid, aux, auxiliary, profile, device, rows):
    candidates = []
    for lr, wd, batch, learn_scale, alpha, sampling in settings(profile, auxiliary):
        config = dict(base, lr=lr, wd=wd, batch_size=batch, learn_scale=learn_scale, alpha=alpha, text_shots=sampling)
        folder = BASE / "candidates" / fingerprint(config)
        result = vision.fit(config, train, valid, aux, device, folder)
        if result["config"] != config:
            raise ValueError("An unaligned ESC candidate differs from its requested optimization")
        candidates.append((result, folder))
    best, location = max(candidates, key=lambda c: c[0]["validation_pct"])
    rows.extend(dict(fold=base["fold"], seed=base["seed"], arm=base["arm"], candidate=folder.name,
                     selected=folder == location, validation_pct=v["validation_pct"], selected_step=v["selected_step"],
                     validation_sha256=file_hash(folder / "validation.json")) for v, folder in candidates)
    return best, location


def score(folder, result, valid, test, device):
    model = vision.make_probe(result["config"], device)
    head = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(head)
    valid_pred, accuracy = vision.classify(model, valid, device)
    if abs(accuracy - result["validation_pct"]) > 1e-8:
        raise ValueError(f"The selected validation accuracy differs at {folder}")
    pred, _ = vision.classify(model, test, device)
    if not torch.equal(pred, predictions(test["x"], head, device)):
        raise ValueError(f"The independent held-out checkpoint replay differs at {folder}")
    return pred, prediction_hash(valid_pred), file_hash(folder / "model.pt")


def cell(source, target, n, shots, profile, device, loaded):
    image_bank, photo_splits, banks, inputs = loaded
    audio_data, caption_bank = banks["acoustic_manifest"], banks["text_manifest"]
    mapping = audio.class_maps()[n]
    labels = {c: i for i, c in enumerate(sorted(mapping))}
    blocks = [torch.where(caption_bank["y"] == c)[0] for c in labels]
    captions = dict(x=caption_bank["x"][torch.cat(blocks)], y=torch.arange(n).repeat_interleave(torch.tensor([len(b) for b in blocks])))
    dest = BASE / source / profile / f"{target}-{n}-{shots}shot"
    other = "image" if target == "audio" else "audio"
    arms = [(target + "_only", None, "unimodal"), (target + "_" + other, other, "uml"),
            (target + "_" + other + "_init", other, "uml_init"), (target + "_text", "text", "uml"),
            (target + "_text_init", "text", "uml_init")]
    audit = OUT / "checks/figure6" / profile / f"esc-{n}-{shots}shot"
    references = {}
    identities = dict(inputs, target=target, subset=n, shots=shots, profile=profile, device=environment(device),
                      runner=file_hash(Path(__file__)), trainer=file_hash(Path(vision.__file__)))
    if target == "audio":
        previous = json.loads((audit / "summary.json").read_text())
        if any(file_hash(audit / p) != h for p, h in previous["evidence_sha256"].items()):
            raise ValueError("The Figure 6 reference predictions changed")
        references = {(int(r["fold"]), int(r["seed"]), r["method"]): r for r in read_csv(audit / "per-checkpoint.csv")}
        identities["audio_reference"] = file_hash(audit / "summary.json")
    with run_lock(dest):
        marker = dest / "summary.json"
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["identity"] == identities and all(file_hash(dest / p) == h for p, h in old["files"].items()):
                return
        runs, candidates, individual, split_records = [], [], [], {}
        by_class = defaultdict(list)
        for fold in FOLDS:
            photo, photo_ids = {}, {}
            for part, keys in photo_splits[f"{shots}/{fold}"].items():
                photo[part], photo_ids[part] = remap(image_bank, keys, labels)
            audio_parts, _, audio_ids = audio.split_fold(audio_data, mapping, fold, shots)
            sound = {p: dict(x=x, y=y) for p, (x, y) in zip(("train", "val", "test"), audio_parts, strict=True)}
            sound_ids = dict(zip(("train", "val", "test"), audio_ids, strict=True))
            parts, names = (sound, sound_ids) if target == "audio" else (photo, photo_ids)
            stream = photo["train"] if target == "audio" else sound["train"]
            split_records[fold] = dict(image=photo_ids, audio=sound_ids)
            for seed in SEEDS:
                pred_by_arm = {}
                for arm, auxiliary, method in arms:
                    archived = target == "audio" and auxiliary in (None, "text")
                    if archived:
                        ref = references[fold, seed, method]
                        folder = OUT / "audio-unaligned/candidates" / ref["candidate"]
                        result = json.loads((folder / "validation.json").read_text())
                    else:
                        aux = captions if auxiliary == "text" else stream if auxiliary else None
                        base = dict(dataset=f"imagenet_esc_{n}", source=source, target=target, arm=arm, method=method,
                                    shots=shots, fold=fold, seed=seed, classes=n, image_dim=parts["train"]["x"].shape[1],
                                    text_dim=aux["x"].shape[1] if auxiliary else 0, max_steps=12800,
                                    split=fingerprint(dict(target_train=names["train"], target_val=names["val"],
                                                     aux_train=(photo_ids if target == "audio" else sound_ids)["train"] if auxiliary == other else None)),
                                    inputs=inputs, implementation=identities["runner"], trainer=identities["trainer"], environment=identities["device"])
                        result, folder = fit(base, parts["train"], parts["val"], aux, auxiliary, profile, device, candidates)
                    pred, valid_hash, model_hash = score(folder, result, parts["val"], parts["test"], device)
                    correct = pred == parts["test"]["y"]
                    if archived and (prediction_hash(pred) != ref["predictions_sha256"] or model_hash != ref["checkpoint_sha256"]):
                        raise ValueError("The retained Figure 6 audio-only or text predictions differ")
                    per_class = [100 * correct[parts["test"]["y"] == c].double().mean().item() for c in range(n)]
                    by_class[arm].append(per_class)
                    runs.append(dict(fold=fold, seed=seed, arm=arm, correct=int(correct.sum()), total=len(pred),
                                     test_pct=100 * correct.double().mean().item(), macro_pct=float(np.mean(per_class)),
                                     validation_pct=result["validation_pct"], selected_step=result["selected_step"],
                                     candidate=folder.name, checkpoint_sha256=model_hash, validation_predictions_sha256=valid_hash,
                                     test_predictions_sha256=prediction_hash(pred), original_figure6=archived))
                    pred_by_arm[arm] = pred.tolist()
                for i, key in enumerate(names["test"]):
                    individual.append(dict(fold=fold, seed=seed, item=key, label=int(parts["test"]["y"][i]),
                                           **{arm: pred[i] for arm, pred in pred_by_arm.items()}))
            status(f"DINOv2 ESC {n} {shots}-shot {target} {profile}: completed fold {fold}/5")
        avgs = {arm: np.asarray(data).mean(0) for arm, data in by_class.items()}
        baseline = avgs[target + "_only"]
        effects = []
        for arm, aux, method in arms:
            mean = avgs[arm].mean()
            difference = avgs[arm] - baseline
            lo, hi = bootstrap_classes(difference)
            effects.append(dict(arm=arm, auxiliary=aux or "", initialization="auxiliary" if method == "uml_init" else "random",
                                macro_pct=mean, item_weighted_pct=statistics.mean(r["test_pct"] for r in runs if r["arm"] == arm),
                                gain_pp=difference.mean(), low_pp=lo, high_pp=hi, relative_pct=100 * (mean / baseline.mean() - 1)))
        per_class = [dict(imagenet_label=c, sound=mapping[c], **{m: values[i] for m, values in avgs.items()}) for c, i in labels.items()]
        for name, rows in (("per-run.csv", runs), ("validation.csv", candidates), ("comparison.csv", effects), ("per-class.csv", per_class)):
            write_csv(dest / name, rows, list(rows[0]))
        write_predictions(dest / "predictions.csv.gz", individual)
        save_json(dest / "splits.json", split_records)
        files = ("per-run.csv", "validation.csv", "comparison.csv", "per-class.csv", "predictions.csv.gz", "splits.json")
        save_json(marker, dict(identity=identities, total_runs=len(runs), held_out_items=len({r["item"] for r in individual}),
                               decisions=len(individual) * len(arms), effects=effects, files={p: file_hash(dest / p) for p in files}))
        status(f"ESC {n} {shots}-shot, {target} as target: " + ", ".join(f"{r['arm']} {r['macro_pct']:.2f}%" for r in effects))


def run(source, targets, subsets, shots, profile, device_name):
    torch.set_num_threads(2)
    device = resolve_device(device_name)
    inputs = load_inputs(source)
    for k, n, target in itertools.product(shots, subsets, targets):
        cell(source, target, n, k, profile, device, inputs)
        from .report import report
        report()
