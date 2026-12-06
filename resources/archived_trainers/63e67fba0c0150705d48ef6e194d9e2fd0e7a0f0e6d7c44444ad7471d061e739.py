"""Repeat the fixed initialization intervention after full validation-only optimizer selection."""
import csv
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import esc_initialization as trial, esc_initialization_holdout as heldout, esc_three_audit, esc_three_modal
from . import esc_v2_holdout, imagenet_embeddings
from .audio import class_maps, split_fold
from .audio_prototypes import load_inputs, prediction_hash
from .common import OUT, file_hash, fingerprint, run_lock, save_json, save_tensor, status
from .esc_image_transfer import test_images
from .esc_initialization_audit import paired
from .report import write_csv


DEST = trial.DEST / "validation-grid"
SETTINGS = tuple(itertools.product((.1, .01, .001, .0001), (0., .01, .0001)))
COHORT = tuple(itertools.product(range(1, 6), range(3)))


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def register(input_hash):
    fixed = json.loads((trial.DEST / "summary.json").read_text())
    if fixed["protocol_sha256"] != trial.LOCKED or fixed["training_sha256"] != file_hash(trial.DEST / "training.json"):
        raise ValueError("The full-grid comparison requires the completed fixed-settings trial")
    design = dict(
        fixed_result_sha256=file_hash(trial.DEST / "summary.json"), fixed_outcomes_known=True,
        inputs_sha256=input_hash, trainer_sha256=file_hash(Path(esc_three_modal.__file__)),
        settings=[list(setting) for setting in SETTINGS], folds=[1, 2, 3, 4, 5], seeds=[0, 1, 2],
        setting_selection="First maximum of target validation correct count, separately for each fold, seed and arm.",
        treatment="Apply the original class-name initialization and retain all three training modalities.",
        evaluation="Sensitivity analysis on the same three test sets as the completed fixed-settings trial.",
    )
    path = DEST / "design.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if any(saved.get(key) != value for key, value in design.items()):
            raise ValueError("The full-grid sensitivity design or its frozen inputs changed")
    else:
        save_json(path, dict(design, utc=datetime.now(timezone.utc).isoformat()))


def fit_treatment(pool, input_hash):
    fixed = {(int(r["fold"]), int(r["seed"])): r for r in read_rows(trial.DEST / "models.csv")}
    mapping = class_maps()[27]
    audio, _, _, _ = load_inputs(27, 1, "pilot")
    selections, trials = {}, []
    for fold, seed in COHORT:
        reference = fixed[fold, seed]
        original = OUT / reference["treatment"]
        config = json.loads((original / "validation.json").read_text())["config"]
        parts, paths, _ = esc_three_modal.image_split(*pool, sorted(mapping), 1, fold)
        sounds, text, names = split_fold(audio, mapping, seed + 1, 1)
        text = F.normalize(text)
        auxiliary, _ = esc_three_modal.auxiliary("image_audio_text", sounds[0], text, 27)
        if (fingerprint(config) != original.name or config["inputs"] != input_hash or
                config["split"] != fingerprint([*paths, names[0]]) or config["trial"] != trial.LOCKED or
                config["implementation"] != file_hash(Path(esc_three_modal.__file__)) or
                config["initialization"] != "class-name text only" or
                file_hash(original / "model.pt") != reference["treatment_sha256"]):
            raise ValueError("The support or initialization differs from the fixed-settings treatment")
        candidates = []
        validation_x, validation_y = parts[1]
        for lr, wd in SETTINGS:
            fitted, folder = esc_three_modal.candidate(dict(config, lr=lr, wd=wd), *parts, auxiliary, text)
            weight = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
            correct = int(((validation_x @ weight.T).argmax(1) == validation_y).sum())
            if correct != fitted["validation_correct"] or ((lr, wd) == (.001, 0.) and folder != original):
                raise ValueError("Full-grid validation disagrees with saved candidate weights")
            candidates.append(dict(fold=fold, seed=seed, lr=lr, wd=wd, validation_correct=correct,
                                   validation_total=len(validation_y), selected_step=fitted["selected_step"],
                                   candidate=folder.relative_to(OUT).as_posix(), checkpoint_sha256=fitted["checkpoint_sha256"]))
        winner = max(candidates, key=lambda row: row["validation_correct"])
        for candidate in candidates:
            candidate["selected"] = candidate is winner
        selections[fold, seed] = winner
        trials.extend(candidates)
        save_json(DEST / "progress.json", dict(treatment_candidates=len(trials), total=180, fold=fold, seed=seed))
        status(f"Initialization grid completed {len(trials)}/180 treatment fits")
    write_csv(DEST / "validation.csv", trials, list(trials[0]))
    return selections


def score(images, selections, source, audit):
    comparison = json.loads((source / "summary.json").read_text())
    replay = json.loads((audit / "summary.json").read_text())
    if replay["source_sha256"] != file_hash(source / "summary.json") or replay["validation_candidates"] != 720:
        raise ValueError("The original validation-selected Table 26 cohort requires an independent replay")
    original = {(int(r["fold"]), int(r["seed"]), r["method"]): r for r in read_rows(source / "per-run.csv")}
    native = torch.load(source / "decisions.pt", weights_only=True, map_location="cpu")
    controls = {"baseline": "image_audio_text", "text_pair": "image_text"}
    selections_csv = []
    for fold, seed in COHORT:
        for arm in ("baseline", "treatment", "text_pair"):
            winner = selections[fold, seed] if arm == "treatment" else original[fold, seed, controls[arm]]
            folder = OUT / winner["candidate"]
            config = json.loads((folder / "validation.json").read_text())["config"]
            if file_hash(folder / "model.pt") != winner["checkpoint_sha256"]:
                raise ValueError("A validation winner's classifier changed")
            selections_csv.append(dict(fold=fold, seed=seed, arm=arm, candidate=winner["candidate"],
                                       checkpoint_sha256=winner["checkpoint_sha256"], lr=config["lr"], wd=config["wd"],
                                       selected_step=winner["selected_step"]))
    features, _, labels, paths = test_images(images, sorted(class_maps()[27]))
    datasets = dict(imagenet=(features, labels, paths),
                    imagenetv2=heldout.external(esc_v2_holdout.DEST / "inputs"),
                    sketch=heldout.external(heldout.SKETCH))
    contrasts, runs, decisions = [], [], {}
    for dataset, (features, labels, paths) in datasets.items():
        predictions = {}
        correct = {arm: [] for arm in ("baseline", "treatment", "text_pair")}
        truth = labels.numpy()
        features64 = features.numpy().astype("float64")
        for model in selections_csv:
            fold, seed, arm = model["fold"], model["seed"], model["arm"]
            weights = torch.load(OUT / model["candidate"] / "model.pt", weights_only=True, map_location="cpu")
            pred = (features @ weights.T).argmax(1)
            scores64 = features64 @ weights.numpy().astype("float64").T
            gap = scores64.max(1) - scores64[np.arange(len(truth)), pred.numpy()]
            if np.any(gap > 2e-6):
                raise ValueError("Independent double-precision classification disagrees")
            if dataset == "imagenet" and arm in controls:
                previous = native["predictions"][f"{fold}/{seed}/{controls[arm]}"]
                if not torch.equal(pred, previous.long()):
                    raise ValueError("The original full-grid predictions differ from the Table 26 replay")
            hits = pred.numpy() == truth
            correct[arm].append(hits)
            predictions[f"{fold}/{seed}/{arm}"] = pred.to(torch.int16)
            runs.append(dict(dataset=dataset, fold=fold, seed=seed, arm=arm, correct=int(hits.sum()), images=len(truth),
                             predictions_sha256=prediction_hash(pred), checkpoint_sha256=model["checkpoint_sha256"]))
        for arm in controls:
            effect = paired(np.stack(correct[arm]), np.stack(correct["treatment"]), truth)
            contrasts.append(dict(dataset=dataset, images=len(truth), control=arm, alternative="treatment", **effect))
        decisions[dataset] = dict(paths=paths, labels=labels, predictions=predictions)
    write_csv(DEST / "models.csv", selections_csv, list(selections_csv[0]))
    write_csv(DEST / "comparison.csv", contrasts, list(contrasts[0]))
    write_csv(DEST / "per-run.csv", runs, list(runs[0]))
    save_tensor(DEST / "decisions.pt", decisions)
    files = ("design.json", "validation.csv", "models.csv", "comparison.csv", "per-run.csv", "decisions.pt")
    save_json(DEST / "summary.json", dict(
        files={name: file_hash(DEST / name) for name in files}, implementation_sha256=file_hash(Path(__file__)),
        source_sha256=file_hash(source / "summary.json"), audit_sha256=file_hash(audit / "summary.json"),
        source_runner_sha256=comparison["runner_sha256"], cohorts=len(COHORT), treatment_candidates=180,
        comparison=contrasts,
    ))


def run():
    torch.set_num_threads(1)
    with run_lock(DEST):
        images, input_hash = imagenet_embeddings.load()
        register(input_hash)
        cell = ("image", 27, 1, "paper")
        source, audit = esc_three_audit.locations(*cell)
        marker = DEST / "summary.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if (saved["implementation_sha256"] == file_hash(Path(__file__)) and
                    saved["source_sha256"] == file_hash(source / "summary.json") and
                    saved["audit_sha256"] == file_hash(audit / "summary.json") and
                    all(file_hash(DEST / name) == value for name, value in saved["files"].items())):
                return
        pool = esc_three_modal.support_pool(images)
        selections = fit_treatment(pool, input_hash)
        esc_three_modal.run_cell(images, input_hash, pool, 27, 1, "image", "paper")
        esc_three_audit.audit(images, input_hash, pool, esc_three_audit.paper_reference(), *cell)
        score(images, selections, source, audit)
