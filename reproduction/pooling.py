"""Measure the effect of padding in the visual-only MUStARD linear probe."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .report import write_csv
from .replay import archived_multibench


SEEDS = (0, 1, 2)
METHODS = ("unimodal", "uml")


def pool(encoded, lengths):
    positions = torch.arange(encoded.shape[1], device=encoded.device)
    lengths = lengths.to(encoded.device)
    mask = positions[None, :] < lengths[:, None]
    observed = encoded.masked_fill(~mask[:, :, None], 0).sum(dim=1) / lengths[:, None]
    return encoded.mean(dim=1), observed


@torch.inference_mode()
def embeddings(model, split, batch_size):
    model.eval()
    padded, observed = [], []
    for idx in torch.arange(len(split)).split(batch_size):
        values = model.encoder(model.xproj_in(split.batch(0, idx)))
        baseline, masked = pool(values, split.lengths[0][idx])
        padded.append(baseline.cpu().numpy())
        observed.append(masked.cpu().numpy())
    return {"release": np.concatenate(padded), "observed": np.concatenate(observed)}


def padding_counts(split, batch_size):
    lengths = split.lengths[0]
    total = sum(int(batch.max()) * len(batch) for batch in lengths.split(batch_size))
    return dict(clips=len(split), batch_positions=total, padded_positions=total - int(lengths.sum()))


def grid(template):
    for method in METHODS:
        warmups = (0,) if method == "unimodal" else (0, 30, 50, 70)
        for lr, width, warm in itertools.product((1e-4, 1e-3, 1e-2), (10, 40, 150, 300), warmups):
            for seed in SEEDS:
                yield dict(template, method=method, seed=seed, lr=lr, zdim=width, warm_epochs=warm,
                           warm_modality="x" if warm else "none")


def fit_probes(runner, config, train, device):
    directory = OUT / "multibench" / "candidates" / fingerprint(config)
    saved = json.loads((directory / "validation.json").read_text())
    if saved["config"] != config:
        raise ValueError(f"Unexpected training configuration in {directory}")
    checkpoint = directory / "model.pt"
    model = runner.build_model(train, config, device)
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        model.load_state_dict(torch.load(f, map_location=device, weights_only=True))
    features = embeddings(model, train, config["batch_size"])
    probes = {mode: LogisticRegression(max_iter=200).fit(x, train.labels) for mode, x in features.items()}
    return model, probes, saved["validation_pct"], digest


def validate_grid(runner, template, train, val, device):
    rows = []
    for config in grid(template):
        model, probes, saved_pct, digest = fit_probes(runner, config, train, device)
        features = embeddings(model, val, config["batch_size"])
        counts = {mode: int(np.sum(probe.predict(features[mode]) == val.labels)) for mode, probe in probes.items()}
        if counts["release"] != round(saved_pct * len(val) / 100):
            raise ValueError(f"Original validation count differs on replay for {fingerprint(config)}")
        rows.append(dict(method=config["method"], lr=config["lr"], zdim=config["zdim"], warm_epochs=config["warm_epochs"],
                         seed=config["seed"], candidate=fingerprint(config), checkpoint_sha256=digest,
                         release_correct=counts["release"], observed_correct=counts["observed"], n_val=len(val)))
        if len(rows) % 30 == 0:
            status(f"Replayed {len(rows)} of 180 MUStARD validation fits")
    return rows


def selections(rows, original):
    """Select once per method across seeds, preserving the original grid's tie order."""
    selected = []
    for method in METHODS:
        groups = {}
        for row in rows:
            if row["method"] == method:
                groups.setdefault((row["lr"], row["zdim"], row["warm_epochs"]), []).append(row)
        if any([r["seed"] for r in group] != list(SEEDS) for group in groups.values()):
            raise ValueError("Validation selection requires all three seeds of each configuration")
        winner = max(groups.values(), key=lambda g: sum(r["observed_correct"] for r in g))
        for row in winner:
            seed = row["seed"]
            parent = original[method, seed]["config"]
            for arm, readout, candidate in (("release", "release", fingerprint(parent)),
                                            ("observed_same_encoder", "observed", fingerprint(parent)),
                                            ("observed_reselected", "observed", row["candidate"])):
                selected.append(dict(method=method, seed=seed, arm=arm, readout=readout, candidate=candidate))
    return selected


def run(device_name):
    from . import multibench

    source = OUT / "reports" / "mustard-paper-x-100-0_1_2.json"
    report = json.loads(source.read_text())
    original = {(r["method"], r["seed"]): r for r in report["records"]}
    if len(report["records"]) != 6 or set(original) != set(itertools.product(METHODS, SEEDS)):
        raise ValueError("Expected the six selected target-first MUStARD checkpoints")
    template = original["unimodal", 0]["config"]
    source_hash = template["implementation"]
    runner = multibench if source_hash == file_hash(Path(multibench.__file__)) else archived_multibench(source_hash)
    device = resolve_device(device_name)
    directory = OUT / "checks" / "mustard-pooling" / file_hash(source)
    with run_lock(directory):
        runner.set_seed(0)
        (train, val, test), data_hash = runner.load_data("mustard", device)
        if data_hash != template["data_sha256"] or [len(s) for s in (train, val, test)] != report["sizes"]:
            raise ValueError("The data differ from the source MUStARD experiment")
        configs = {fingerprint(c): c for c in grid(template)}
        if any(configs.get(fingerprint(r["config"])) != r["config"] for r in original.values()):
            raise ValueError("The historical selections fall outside the source grid")
        plan = dict(source_report_sha256=file_hash(source), encoder_runner_sha256=source_hash, data_sha256=data_hash,
                    check_source_sha256=file_hash(Path(__file__)), runtime=environment(device), seeds=SEEDS,
                    primary="Held-out UML accuracy change when only the probe pooling changes at the original selected encoders.",
                    control="Replay the batch-padded mean and the scikit-learn logistic probe on train, validation and test.",
                    secondary="Select by total correct on validation over three seeds for each method using observed frames. "
                              "Retain the first maximum in the original grid order. Score these winners on the same test clips.",
                    scope="Exploratory diagnosis after the original test result was known. No encoder is retrained.",
                    padding={name: padding_counts(split, template["batch_size"]) for name, split in
                             (("train", train), ("validation", val), ("test", test))})
        save_json(directory / "protocol.json", plan)
        rows = validate_grid(runner, template, train, val, device)
        write_csv(directory / "validation.csv", rows, list(rows[0]))
        selected = selections(rows, original)
        save_json(directory / "selections.json", selected)
        validation = {r["candidate"]: r for r in rows}
        predictions, scores = [], []
        all_correct = {}
        for candidate in dict.fromkeys(s["candidate"] for s in selected):
            config = configs[candidate]
            model, probes, _, digest = fit_probes(runner, config, train, device)
            if digest != validation[candidate]["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed after validation for {candidate}")
            features = embeddings(model, test, config["batch_size"])
            for choice in (s for s in selected if s["candidate"] == candidate):
                method, seed, arm, readout = (choice[k] for k in ("method", "seed", "arm", "readout"))
                pred = probes[readout].predict(features[readout])
                correct = pred == test.labels
                if arm == "release" and int(correct.sum()) != original[method, seed]["correct"]:
                    raise ValueError(f"Original test count differs for {method} seed {seed}")
                all_correct[method, arm, seed] = correct
                scores.append(dict(**choice, checkpoint_sha256=digest, correct=int(correct.sum()), n_test=len(test),
                                   test_pct=100 * float(correct.mean()), validation_correct=validation[candidate][readout+"_correct"],
                                   n_val=len(val), logistic_iterations=int(probes[readout].n_iter_.max())))
                predictions.extend(dict(method=method, seed=seed, arm=arm, clip=i, label=int(label), prediction=int(y))
                                   for i, (label, y) in enumerate(zip(test.labels, pred)))
        write_csv(directory / "per-seed.csv", scores, list(scores[0]))
        write_csv(directory / "predictions.csv", predictions, list(predictions[0]))
        accuracy = {method: {arm: 100 * float(np.mean([all_correct[method, arm, s] for s in SEEDS]))
                             for arm in ("release", "observed_same_encoder", "observed_reselected")} for method in METHODS}
        delta = np.mean([all_correct["uml", "observed_same_encoder", s].astype(int) -
                         all_correct["uml", "release", s] for s in SEEDS], axis=0)
        draws = np.random.default_rng(2025).choice(delta, (20000, len(test))).mean(axis=1) * 100
        summary = dict(source_report_sha256=file_hash(source), validation_fits=len(rows), accuracies=accuracy,
                       primary_change_pp=100 * float(delta.mean()), clip_bootstrap_95_pp=np.percentile(draws, [2.5, 97.5]).tolist(),
                       interval="Paired percentile bootstrap over test clips, holding the three trained seeds fixed.",
                       n_test=len(test), protocol_sha256=file_hash(directory / "protocol.json"))
        save_json(directory / "summary.json", summary)
        status(f"MUStARD observed-frame pooling at fixed UML encoders: {summary['primary_change_pp']:+.2f} points. {directory}")
