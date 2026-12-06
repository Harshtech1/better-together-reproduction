"""Score a completed Table 1 MultiBench arm using its original three-seed validation search."""
import csv
import gzip
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from .assets import AFFECT_SHA
from .audio_prototypes import write_predictions
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json
from .pooling import SEEDS, grid
from .replay import archived_multibench, training_source
from .report import TABLE1, write_csv
from .table1_pairs import digest, read_csv


def validation(root, dataset, profile, method, device):
    from . import multibench
    source = training_source(dataset, profile)
    base = dict(dataset=dataset, batch_size=multibench.DATASETS[dataset][2], epochs=100, data_sha256=AFFECT_SHA[dataset],
                implementation=source, environment=environment(device))
    candidates, settings = [], {}
    for config in grid(base):
        key = config["lr"], config["zdim"], config["warm_epochs"]
        if config["method"] != method or (profile == "pilot" and key != (.0001, 40, 0)):
            continue
        folder = root / "multibench/candidates" / fingerprint(config)
        finite = (folder / "validation.json").is_file()
        path = folder / ("validation.json" if finite else "nonfinite.json")
        if not path.is_file():
            return None
        result = json.loads(path.read_text())
        score = result.get("validation_pct")
        if (result["config"] != config or finite != (score is not None)
                or (finite and (not np.isfinite(score) or not (folder / "model.pt").is_file()))
                or (not finite and result.get("status") != "nonfinite")):
            raise ValueError(f"The MultiBench validation attempt disagrees with its configuration at {folder}")
        settings.setdefault(key, []).append((config, folder, score))
        candidates.append(dict(lr=key[0], width=key[1], warm_epochs=key[2], seed=config["seed"], candidate=folder.name,
                               validation_pct=score, outcome="finite" if finite else "nonfinite", evidence_sha256=file_hash(path)))
    eligible = [group for group in settings.values() if len(group) == len(SEEDS) and all(v is not None for _, _, v in group)]
    if not eligible:
        raise ValueError("No MultiBench setting has a finite validation accuracy on all three seeds")
    selected = max(eligible, key=lambda group: statistics.mean(v for _, _, v in group))
    ids = {folder.name for _, folder, _ in selected}
    for row in candidates:
        row["selected"] = row["candidate"] in ids
    return source, candidates, selected


def verify(root, folder):
    record = json.loads((folder / "summary.json").read_text())
    if any(file_hash(folder / f) != h for f, h in record["files"].items()):
        raise ValueError("The archive of held-out MultiBench decisions changed")
    for row in read_csv(folder / "per-seed.csv"):
        if file_hash(root / "multibench/candidates" / row["candidate"] / "model.pt") != row["checkpoint_sha256"]:
            raise ValueError("A validation-selected MultiBench model changed")
    for row in read_csv(folder / "validation.csv"):
        name = "validation.json" if row["outcome"] == "finite" else "nonfinite.json"
        if file_hash(root / "multibench/candidates" / row["candidate"] / name) != row["evidence_sha256"]:
            raise ValueError("A MultiBench validation decision changed")
    return record


def run(dataset, profile, method, device_name):
    from . import multibench
    from .affect_pairs import test_items
    dest = OUT / "table1-paired" / dataset / "identified-arm" / profile / method
    with run_lock(dest):
        if (dest / "summary.json").is_file():
            return verify(OUT, dest)
        device = resolve_device(device_name)
        experiment = validation(OUT, dataset, profile, method, device)
        if experiment is None:
            return None
        source, candidates, selected = experiment
        write_csv(dest / "validation.csv", candidates, list(candidates[0]))
        setting = {k: selected[0][0][k] for k in ("lr", "zdim", "warm_epochs")}
        save_json(dest / "selection.json", dict(dataset=dataset, method=method, profile=profile, settings=setting,
                  validation_sha256=file_hash(dest / "validation.csv"), candidates=len(candidates), selected=[v[1].name for v in selected]))
        runner = multibench if source == file_hash(Path(multibench.__file__)) else archived_multibench(source)
        items, release_truth = test_items(dataset)
        (train, val, test), data_hash = runner.load_data(dataset, device)
        if data_hash != AFFECT_SHA[dataset] or not np.array_equal(test.labels, release_truth):
            raise ValueError("MultiBench held-out segment IDs differ from the released labels")
        runs, decisions = [], []
        for config, folder, recorded_val in selected:
            batch = config["batch_size"]
            model = runner.build_model(train, config, device)
            checkpoint = folder / "model.pt"
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            probe = runner.fit_probe(model, train, dataset, batch)
            observed = 100 * probe.score(runner.embed_x(model, val, batch), val.labels)
            if not np.isclose(observed, recorded_val, rtol=0, atol=1e-9):
                raise ValueError("The original MultiBench probe did not replay its recorded validation accuracy")
            features = runner.embed_x(model, test, batch)
            pred = probe.predict(features)
            estimator = probe.steps[-1][1] if hasattr(probe, "steps") else probe
            x = probe[:-1].transform(features) if hasattr(probe, "steps") else features
            logits = x.astype(np.float64) @ estimator.coef_.T + estimator.intercept_
            if not (np.isfinite(logits).all() and logits.shape[1] == 1 and
                    np.array_equal(pred, estimator.classes_[(logits[:, 0] > 0).astype(int)])):
                raise ValueError("The independent linear probe disagrees with the historical MultiBench implementation")
            correct = int((pred == test.labels).sum())
            if (folder / "test.json").is_file():
                existing = json.loads((folder / "test.json").read_text())
                if (existing["correct"], existing["n_test"]) != (correct, len(pred)):
                    raise ValueError("An existing MultiBench candidate test score differs on replay")
            runs.append(dict(seed=config["seed"], candidate=folder.name, validation_pct=observed, correct=correct,
                             segments=len(pred), test_pct=100*correct/len(pred), decisions_sha256=digest(pred),
                             checkpoint_sha256=file_hash(checkpoint)))
            decisions.extend(dict(seed=config["seed"], item=r["item"], source_video=r["source_video"], label=int(y), prediction=int(p))
                             for r, y, p in zip(items, release_truth, pred, strict=True))
        write_csv(dest / "per-seed.csv", runs, list(runs[0]))
        write_predictions(dest / "predictions.csv.gz", decisions)
        result = dict(dataset=dataset, method=method, profile=profile, settings=setting, seeds=list(SEEDS), segments=len(items),
                      mean_test_pct=statistics.mean(r["test_pct"] for r in runs), validation_attempts=len(candidates),
                      nonfinite=sum(r["outcome"] == "nonfinite" for r in candidates), decisions=len(decisions),
                      data_sha256=data_hash, trainer_sha256=source, implementation_sha256=file_hash(Path(__file__)),
                      files={p:file_hash(dest / p) for p in ("selection.json", "validation.csv", "per-seed.csv", "predictions.csv.gz")})
        save_json(dest / "summary.json", result)
        return result


def diagnostic(folder, record):
    from .affect_pairs import videos

    dest = folder / "class-diagnostics"
    with run_lock(dest):
        source = file_hash(folder / "summary.json")
        official = folder.parents[2] / "source-splits/summary.json"
        roster_sha = file_hash(official) if record["dataset"] == "mosei" and official.is_file() else None
        marker = dest / "summary.json"
        if marker.is_file():
            previous = json.loads(marker.read_text())
            if (previous["source"] == source and previous.get("official_roster_sha256") == roster_sha
                    and previous["implementation_sha256"] == file_hash(Path(__file__))
                    and all(file_hash(dest / f) == sha for f, sha in previous["files"].items())):
                return previous
        with gzip.open(folder / "predictions.csv.gz", "rt") as stream:
            rows = list(csv.DictReader(stream))
        runs = {int(r["seed"]):r for r in read_csv(folder / "per-seed.csv")}
        roster = [r["item"] for r in rows if int(r["seed"]) == SEEDS[0]]
        if len(set(roster)) != len(roster) or len(roster) != record["segments"] or len(rows) != len(SEEDS)*len(roster):
            raise ValueError("A MultiBench class diagnostic requires the same distinct segments for every seed")
        published_ids = {}
        if roster_sha:
            manifest = json.loads(official.read_text())
            data = official.parent / "all-segments.csv"
            if file_hash(data) != manifest["files"][data.name] or manifest["identity"]["data"] != record["data_sha256"]:
                raise ValueError("The CMU-MOSEI official segment roster changed")
            published_ids = {r["segment_id"]:(r["source_id"], int(r["label"])) for r in read_csv(data)
                             if r["split"] == "test" and r["official_split"] == "test" and r["retained"] == "1"}
            if set(published_ids) != set(roster):
                raise ValueError("A held-out CMU-MOSEI segment is missing from the verified official video groups")
        counts, predicted = [], []
        for seed in SEEDS:
            group = [r for r in rows if int(r["seed"]) == seed]
            label = np.array([int(r["label"]) for r in group])
            pred = np.array([int(r["prediction"]) for r in group])
            items = [{"source_video":r["source_video"]} for r in group]
            if roster_sha:
                for item, row in zip(items, group, strict=True):
                    video, y = published_ids[row["item"]]
                    if int(row["label"]) != y or (item["source_video"] and item["source_video"] != video):
                        raise ValueError("CMU-MOSEI segment metadata disagrees with a reported classifier decision")
                    item["source_video"] = video
            if ([r["item"] for r in group] != roster or digest(pred) != runs[seed]["decisions_sha256"]
                    or not np.array_equal(np.unique(label), [0, 1]) or not np.isin(pred, [0, 1]).all()):
                raise ValueError("MultiBench diagnostic decisions differ from the native replay")
            if seed == SEEDS[0]:
                truth, source_ids = label, items
            elif not np.array_equal(label, truth) or source_ids != items:
                raise ValueError("The released MultiBench labels or video groups changed across seeds")
            tn, fp, fn, tp = np.bincount(2*label + pred, minlength=4).tolist()
            if tn+tp != int(runs[seed]["correct"]):
                raise ValueError("Confusion counts disagree with the native Table 1 accuracy")
            negative, positive = 100*tn/(tn+fp), 100*tp/(tp+fn)
            counts.append(dict(seed=seed, true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp,
                               negative_recall_pct=negative, positive_recall_pct=positive, balanced_accuracy_pct=(negative+positive)/2,
                               always_positive_pct=100*label.mean(), predicted_positive_pct=100*pred.mean()))
            predicted.append(pred)
        constant = np.ones((len(SEEDS), len(truth)), dtype=int)
        grouped, by_video = videos(source_ids, truth, dict(unimodal=constant, uml=predicted))
        write_csv(dest / "per-seed.csv", counts, list(counts[0]))
        files = {"per-seed.csv":file_hash(dest / "per-seed.csv")}
        if by_video:
            video_rows = [dict(source_video=r["source_video"], seed=r["seed"], segments=r["segments"],
                               always_positive_correct=r["unimodal_correct"], classifier_correct=r["uml_correct"]) for r in by_video]
            write_csv(dest / "per-video.csv", video_rows, list(video_rows[0]))
            files["per-video.csv"] = file_hash(dest / "per-video.csv")
        result = dict(source=source, official_roster_sha256=roster_sha, files=files, **{p:statistics.mean(r[p] for r in counts) for p in
                      ("negative_recall_pct","positive_recall_pct","balanced_accuracy_pct","always_positive_pct","predicted_positive_pct")},
                      classifier_minus_always_positive_video_interval=grouped, implementation_sha256=file_hash(Path(__file__)))
        save_json(marker, result)
        return result


def report_lines(root, names):
    records, diagnostics, notes = [], [], []
    for marker in sorted((root / "table1-paired").glob("*/identified-arm/*/*/summary.json")):
        folder = marker.parent
        r = verify(root, folder)
        ds, method, profile = r["dataset"], r["method"], r["profile"]
        later = root / "checks/multibench" / f"{ds}-{profile}-x-100-0_1_2/per-checkpoint.csv"
        if later.is_file():
            old = {int(v["seed"]):v["decisions_sha256"] for v in read_csv(folder / "per-seed.csv")}
            full = {int(v["seed"]):v["prediction_sha256"] for v in read_csv(later) if v["method"] == method}
            if full != old:
                raise ValueError("The full paired MultiBench run disagrees with its previously completed arm")
        s = r["settings"]
        label = "Visual only" if method == "unimodal" else "UML"
        cfg = "Fixed" if profile == "pilot" else "Validation grid"
        path = folder.relative_to(root)
        d = diagnostic(folder, r)
        records.append(f"| {names[ds]} | {cfg} | {label} | {r['validation_attempts']} ({r['nonfinite']} divergent) | "
                       f"{s['lr']:g} / {s['zdim']} / {s['warm_epochs']} | {TABLE1[ds][method == 'uml']:.2f}% | "
                       f"{r['mean_test_pct']:.2f}% | [Three seeds]({path}/per-seed.csv) · [Selection]({path}/validation.csv) |")
        diagnostics.append(f"| {names[ds]} | {cfg}, {label.lower()} | {d['always_positive_pct']:.2f}% | "
                           f"{d['predicted_positive_pct']:.2f}% | {d['negative_recall_pct']:.2f}% | {d['positive_recall_pct']:.2f}% | "
                           f"{d['balanced_accuracy_pct']:.2f}% | [Confusion counts]({path}/class-diagnostics/per-seed.csv) |")
        effect = d["classifier_minus_always_positive_video_interval"]
        if d.get("official_roster_sha256") and effect:
            from .mosei_sources import URL
            roster = json.loads((root / "table1-paired/mosei/source-splits/summary.json").read_text())
            train = next(s for s in roster["splits"] if s["split"] == "train")
            notes += [f"The {names[ds]} {cfg.lower()} {label.lower()} classifier scored {effect['gain_pp']:+.2f} points "
                      f"against always predicting class 1. Resampling {effect['videos']} official recording IDs gave a 95% interval "
                      f"of [{effect['low_pp']:+.2f}, {effect['high_pp']:+.2f}]. The released training set includes "
                      f"{train['retained_unlisted_segments']} segments whose recording ID is absent from the SDK lists. "
                      f"{roster['released_recordings_crossing_splits']} released recording IDs appear in multiple data splits. "
                      f"[Original split counts](table1-paired/mosei/source-splits/split-counts.csv) · "
                      f"[Per-recording decisions]({path}/class-diagnostics/per-video.csv) · [CMU recording splits]({URL})", ""]
    if not records:
        return []
    return ["### Completed MultiBench arms", "", "Each arm finishes its own validation grid across three seeds before scoring test segments. "
            "The table reports the learning rate, shared width and number of visual-only warmup epochs. "
            "Each archive retains its chosen checkpoints and one decision per test segment and seed.", "",
            "| Dataset | Search | Method | Validation fits | LR / width / warmup | Paper | GB10 | Evidence |",
            "|---|---|---|---:|---|---:|---:|---|", *records, "",
            "For CMU-MOSI and CMU-MOSEI, the released binary task assigns neutral and positive sentiment to class 1. "
            "The constant class-1 comparator gives the proportion of held-out segments with that label. Balanced accuracy "
            "gives equal weight to the two class recalls.", "",
            "| Dataset | Classifier | Always class 1 accuracy | Predicted class 1 | Class 0 recall | Class 1 recall | Balanced accuracy | Evidence |",
            "|---|---|---:|---:|---:|---:|---:|---|", *diagnostics, "", *notes]
