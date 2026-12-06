"""Replay the selected Table 2 checkpoints and independently count held-out predictions."""
import hashlib
import json
import math
import subprocess
import time
import warnings
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .features import benchmark, load_features, verify_splits
from .report import write_csv
from .suite import finished, methods_for
from .vision import hyperparams, split_for_seed


@torch.inference_mode()
def predictions(test, weights, device):
    head = weights["head.weight"].to(device)
    scale = weights["img_scale"].to(device)
    project = weights.get("project.weight")
    project = project.to(device) if project is not None else None
    predicted = []
    for batch in test.split(512):
        batch = batch.to(device)
        if project is not None:
            batch = F.linear(batch, project)
        predicted.append((F.linear(batch, head) * scale).argmax(1).cpu())
    return torch.cat(predicted)


def validation_grid(report, candidates):
    fields = ("lr", "wd", "batch_size", "learn_scale", "alpha", "text_shots")
    initialized = {r["seed"]: r["config"] for r in report["records"] if r["method"] == "uml_init"}
    evidence = []
    for record in report["records"]:
        config = record["config"]
        method, seed = record["method"], record["seed"]
        if (config["method"], config["seed"], config["dataset"], config["shots"]) != (
                method, seed, report["experiment"], report["shots"]):
            raise ValueError("Selected configuration differs from the reported experiment")
        if method == "trimmed":
            baseline = initialized[seed]
            if record["matched_baseline_candidate"] != fingerprint(baseline):
                raise ValueError("Trimmed initialization has a different baseline checkpoint")
            grid = [tuple(baseline[k] for k in fields)]
        else:
            grid = hyperparams(report["profile"], method in ("uml", "uml_init"))
        rows = []
        for values in grid:
            settings = dict(zip(fields, values))
            expected = {**config, **settings}
            candidate = fingerprint(expected)
            directory = candidates / candidate
            metrics = json.loads((directory/"validation.json").read_text())
            if metrics["config"] != expected or not (directory/"model.pt").is_file():
                raise ValueError(f"Validation evidence differs for {candidate}")
            if not math.isfinite(metrics["validation_pct"]):
                raise ValueError(f"Invalid validation score for {candidate}")
            rows.append(dict(dataset=expected["dataset"], shots=expected["shots"], seed=seed, method=method,
                             candidate=candidate, **settings, validation_pct=metrics["validation_pct"],
                             selected_step=metrics["selected_step"], selected=False))
        # The training loop retains the first maximum in the published grid traversal.
        winner = max(rows, key=lambda row: row["validation_pct"])
        if (winner["candidate"] != fingerprint(config) or winner["validation_pct"] != record["validation_pct"]
                or winner["selected_step"] != record["selected_step"]):
            raise ValueError(f"Validation winner differs for {config['dataset']} {config['shots']}-shot {method} seed {seed}")
        winner["selected"] = True
        evidence.extend(rows)
    return evidence


def run(datasets, shots_list, profile, device_name, wait=False):
    device = resolve_device(device_name)
    seeds = [1,2,3]
    key = dict(datasets=datasets, shots=shots_list, profile=profile, seeds=seeds)
    dest = OUT / "checks" / "table2" / fingerprint(key)
    with run_lock(dest):
        records = []
        candidates = []
        report_digests = {}
        for ds in datasets:
            for shot in shots_list:
                while not finished(ds, shot, seeds, profile):
                    if not wait:
                        raise FileNotFoundError(f"The selected three-seed report is incomplete for {ds} {shot}-shot {profile}")
                    active = any(subprocess.run(["systemctl", "--user", "is-active", "--quiet", "better-together-"+unit]).returncode == 0
                                 for unit in ("benchmarks","public-tables","fewshot-grids","oxford-grid","additional-shots"))
                    if not active:
                        raise RuntimeError(f"The experiment services exited before {ds} {shot}-shot {profile} finished")
                    time.sleep(20)
            verify_splits(benchmark(ds))
            images, imeta = load_features(ds, "image")
            _, tmeta = load_features(ds, "text")
            for shot in shots_list:
                name = f"{ds}-{shot}shot-{profile}-12800-{'_'.join(methods_for(shot))}-1_2_3.json"
                saved = (OUT/"reports"/name).read_bytes()
                report = json.loads(saved)
                report_digests[name] = hashlib.sha256(saved).hexdigest()
                if profile == "paper":
                    candidates.extend(validation_grid(report, OUT/"vision"/"candidates"))
                splits = {s: split_for_seed(images, ds, shot, s)[2] for s in seeds}
                for row in report["records"]:
                    config = row["config"]
                    if (config["image_sha256"] != imeta["sha256"] or config["split_sha256"] != splits[row["seed"]] or
                            config["text_sha256"] not in (None, tmeta["sha256"])):
                        raise ValueError(f"Input hashes differ for {name}, {row['method']}, seed {row['seed']}")
                    candidate = OUT/"vision"/"candidates"/fingerprint(config)
                    model = candidate/"model.pt"
                    pred = predictions(images["test"]["x"], torch.load(model, weights_only=True, map_location="cpu"), device)
                    correct = int((pred == images["test"]["y"]).sum())
                    pct = 100*correct/len(pred)
                    record = dict(dataset=ds, shots=shot, method=row["method"], seed=row["seed"], n_test=len(pred),
                                  reported_correct=row["correct"], replay_correct=correct,
                                  matches=correct==row["correct"] and len(pred)==row["n_test"] and abs(pct-row["test_pct"])<1e-9,
                                  checkpoint_sha256=file_hash(model), prediction_sha256=hashlib.sha256(pred.numpy().tobytes()).hexdigest())
                    records.append(record)
            write_csv(dest/"per-checkpoint.csv", records, list(records[0]))
            status(f"{ds}: replayed {sum(r['dataset']==ds for r in records)} selected test scores")
        matched = sum(r["matches"] for r in records)
        summary = dict(**key, runtime=environment(device), checkpoints=len(records), matched=matched, report_sha256s=report_digests,
                       predictions=sum(r["n_test"] for r in records), success=matched==len(records),
                       protocol="Published train/validation indices checked against paths and labels. Verified feature hashes. "
                                "Recomputed target-only class predictions from the saved tensors and compared counts with every selected score.")
        if candidates:
            summary["validation_candidates"] = len(candidates)
            summary["verified_selections"] = sum(row["selected"] for row in candidates)
            write_csv(dest/"validation-candidates.csv", candidates, list(candidates[0]))
        save_json(dest/"summary.json", summary)
        status(f"Matched {matched}/{len(records)} selected checkpoints. Evidence: {dest}")
        if not summary["success"]:
            raise ValueError("Some held-out scores differ on replay. See per-checkpoint.csv.")


def multibench(dataset, profile, direction, seeds, device_name, *, collect=False):
    from sklearn.exceptions import ConvergenceWarning
    from . import multibench as live
    from .replay import archived_multibench
    device = resolve_device(device_name)
    name = f"{dataset}-{profile}-{direction}-100-{'_'.join(map(str,seeds))}"
    path = OUT/"reports"/(name+".json")
    saved = path.read_bytes()
    result = json.loads(saved)
    expected = {(m,s) for m in ("unimodal","uml") for s in seeds}
    if (len(result["records"]) != len(expected) or
            {(r["method"],r["seed"]) for r in result["records"]} != expected):
        raise ValueError("The selected report is missing a method/seed combination")
    sources = {r["config"]["implementation"] for r in result["records"]}
    if len(sources) != 1:
        raise ValueError("The selected checkpoints use different MultiBench runners")
    source = sources.pop()
    runner = live if source==file_hash(Path(live.__file__)) else archived_multibench(source)
    splits, digest = runner.load_data(dataset, device)
    train, _, test = splits
    destination = OUT/"checks"/"multibench"/name
    with run_lock(destination):
        rows = []
        paired = {}
        for row in result["records"]:
            c = row["config"]
            if c["data_sha256"] != digest or len(test) != row["n_test"]:
                raise ValueError("The dataset checksum or test count has changed")
            checkpoint = OUT/"multibench"/"candidates"/fingerprint(c)/"model.pt"
            model = runner.build_model(train, c, device)
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter("always", ConvergenceWarning)
                probe = runner.fit_probe(model, train, dataset, c["batch_size"])
            estimator = probe.steps[-1][1] if hasattr(probe, "steps") else probe
            pred = probe.predict(runner.embed_x(model, test, c["batch_size"]))
            if collect:
                paired[c["method"],c["seed"]] = pred.copy()
            correct = int((pred==test.labels).sum())
            rows.append(dict(method=c["method"], seed=c["seed"], reported_correct=row["correct"],
                             replay_correct=correct, n_test=len(pred), matches=correct==row["correct"],
                             logistic_iterations=int(max(estimator.n_iter_)), max_iter=estimator.max_iter,
                             convergence_warning=any(issubclass(w.category,ConvergenceWarning) for w in emitted),
                             checkpoint_sha256=file_hash(checkpoint),
                             prediction_sha256=hashlib.sha256(pred.astype("int64").tobytes()).hexdigest()))
        write_csv(destination/"per-checkpoint.csv", rows, list(rows[0]))
        matched = sum(r["matches"] for r in rows)
        summary = dict(report_sha256=hashlib.sha256(saved).hexdigest(), runner_sha256=source, dataset_sha256=digest, matched=matched,
                       checkpoints=len(rows), converged=sum(not r["convergence_warning"] for r in rows),
                       runtime=environment(device), success=matched==len(rows))
        save_json(destination/"summary.json", summary)
        status(f"{dataset}: replayed {matched}/{len(rows)} selected scores. Evidence: {destination}")
        if not summary["success"]:
            raise ValueError("Selected MultiBench scores differ on replay")
        if collect:
            return test.labels.copy(),paired,destination


def curriculum(device_name):
    """Change only the warmup modality at MUStARD's validation-selected Table 1 settings."""
    from . import multibench as live
    from .replay import archived_multibench

    path = OUT/"reports"/"mustard-paper-x-100-0_1_2.json"
    saved = path.read_bytes()
    source_digest = hashlib.sha256(saved).hexdigest()
    selected = sorted((r for r in json.loads(saved)["records"] if r["method"] == "uml"), key=lambda r: r["seed"])
    if [r["seed"] for r in selected] != [0, 1, 2]:
        raise ValueError("Expected the three selected MUStARD UML seeds")
    base = selected[0]["config"]
    device = resolve_device(device_name)
    if base["warm_modality"] != "x" or base["warm_epochs"] <= 0 or base["environment"] != environment(device):
        raise ValueError("This comparison needs a positive target-first warmup and the original training environment")
    for row in selected:
        if row["config"] != {**base, "seed": row["seed"]}:
            raise ValueError("Selected seeds differ in more than their initialization")
    source = base["implementation"]
    runner = live if source == file_hash(Path(live.__file__)) else archived_multibench(source)
    directory = OUT/"checks"/"mustard-curriculum"/source_digest
    with run_lock(directory):
        plan = dict(source_report_sha256=source_digest, config=base, seeds=[0, 1, 2], warmup_modalities=["x", "y"],
                    metric="Visual-only probe accuracy on the original validation clips after 100 training epochs",
                    protocol="Reuse each target-first fit and change only its warmup modality. The two arms have the same "
                             "number of warmup epochs, optimizer, data order, seed, and model implementation.")
        save_json(directory/"protocol.json", plan)
        splits, data_sha = runner.load_data("mustard", device)
        if data_sha != base["data_sha256"]:
            raise ValueError("The MUStARD data digest differs from the selected run")
        splits = (splits[0], splits[1], None)
        rows = []
        for row in selected:
            config = row["config"]
            target = fingerprint(config)
            target_dir = OUT/"multibench"/"candidates"/target
            original = json.loads((target_dir/"validation.json").read_text())
            if (original["config"] != config or original["validation_pct"] != row["validation_pct"]
                    or not (target_dir/"model.pt").is_file()):
                raise ValueError(f"Original validation evidence differs for seed {row['seed']}")
            comparison = {**config, "warm_modality": "y"}
            aux = fingerprint(comparison)
            fit = runner.fit_candidate(comparison, splits, device, OUT/"multibench"/"candidates"/aux)
            if fit["config"] != comparison:
                raise ValueError(f"Warmup comparison differs for seed {row['seed']}")
            delta = fit["validation_pct"] - original["validation_pct"]
            rows.append(dict(seed=row["seed"], target_first_candidate=target, auxiliary_first_candidate=aux,
                             target_first_validation_pct=original["validation_pct"], auxiliary_first_validation_pct=fit["validation_pct"],
                             difference_pp=delta))
            write_csv(directory/"per-seed.csv", rows, list(rows[0]))
            status(f"MUStARD curriculum seed {row['seed']}: auxiliary-first minus target-first validation {delta:+.2f} points")
        summary = dict(source_report_sha256=source_digest, seeds=plan["seeds"], warm_epochs=base["warm_epochs"],
                       validation_examples=len(splits[1]), target_first_validation_pct=mean(r["target_first_validation_pct"] for r in rows),
                       auxiliary_first_validation_pct=mean(r["auxiliary_first_validation_pct"] for r in rows),
                       difference_pp=mean(r["difference_pp"] for r in rows))
        save_json(directory/"summary.json", summary)
        status(f"Saved the validation-only curriculum comparison to {directory}")
