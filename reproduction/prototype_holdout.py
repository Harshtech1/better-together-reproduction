"""Evaluate the fixed prototype readout on new supports and reserved queries within nine benchmarks."""
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from . import vision
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .coverage import PUBLIC_VISION
from .features import benchmark, load_features, names_and_labels, verify_splits
from .prototypes import PROTOCOL as ORIGINAL, SEEDS, fit_centroids, predict
from .report import write_csv


PROTOCOL = Path(__file__).with_name("prototype_holdout.json")
METHODS = ("unimodal","capacity_control","uml_init")


def image_assignment(dataset, train, excluded):
    if len(train) != len({p for p,_ in train}) or not excluded <= {p for p,_ in train}:
        raise ValueError("Expected distinct training paths containing every excluded support")
    by_class = defaultdict(list)
    for index, (path,label) in enumerate(train):
        if path not in excluded:
            by_class[label].append(dict(index=index, path=path, label=label))
    if set(by_class) != {y for _,y in train}:
        raise ValueError("A class has no eligible training images")
    def ordering(role, row):
        return hashlib.sha256(f"better-together-prototype-holdout-v1|{role}|{dataset}|{row['path']}".encode()).digest()
    queries = []
    supports = {str(seed): [] for seed in SEEDS}
    for label in sorted(by_class):
        members = by_class[label]
        if len(members) < 4:
            raise ValueError(f"{dataset} class {label} needs at least four eligible images")
        ordered = sorted(members, key=lambda row: ordering("query",row))
        count = min(len(ordered)-3, max(1,len(ordered)//5))
        queries.extend(ordered[:count])
        by_support = sorted(ordered[count:], key=lambda row: ordering("support",row))
        for seed, row in zip(SEEDS, by_support):
            supports[str(seed)].append(row)
    return sorted(queries, key=lambda r: r["path"]), supports


def frozen_json(path, value):
    if path.is_file():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"The recorded trial assignment differs at {path}")
    else:
        save_json(path, value)


def prepare(root):
    protocol = json.loads(PROTOCOL.read_text())
    if protocol["original_protocol_sha256"] != file_hash(ORIGINAL) or tuple(protocol["datasets"]) != PUBLIC_VISION:
        raise ValueError("The base readout or dataset roster differs from the recorded protocol")
    with run_lock(root / "splits"):
        frozen_json(root / "protocol.json", protocol)
        files = {}
        for ds in PUBLIC_VISION:
            bench = benchmark(ds)
            verify_splits(bench)
            parts = {part: names_and_labels(getattr(bench, part)) for part in ("train","val")}
            meta = {k: dict(paths=[p for p,_ in v], y=torch.tensor([label for _,label in v])) for k,v in parts.items()}
            excluded, validation, sources = set(), {}, {}
            for seed in SEEDS:
                path = VISION / "indices" / ds / f"shot_1-seed_{seed}.json"
                source = json.loads(path.read_text())
                sources[str(seed)] = file_hash(path)
                tr = vision.sampled_indices(meta["train"], source["train"]).tolist()
                va = vision.sampled_indices(meta["val"], source["val"]).tolist()
                excluded.update(parts["train"][i][0] for i in tr)
                validation[str(seed)] = [dict(index=i,path=parts["val"][i][0],label=parts["val"][i][1]) for i in va]
            query, supports = image_assignment(ds, parts["train"], excluded)
            assign = dict(dataset=ds, original_one_shot_sha256=sources, excluded_official_support=sorted(excluded),
                          queries=query, support=supports, validation=validation)
            path = root / "splits" / (ds + ".json")
            frozen_json(path, assign)
            files[ds] = file_hash(path)
        frozen_json(root / "splits/manifest.json", dict(protocol_sha256=file_hash(PROTOCOL), datasets=files))
    return files


def subset(part, rows):
    idx = torch.tensor([r["index"] for r in rows])
    labels = part["y"][idx]
    if ([part["paths"][i] for i in idx.tolist()] != [r["path"] for r in rows] or labels.tolist() != [r["label"] for r in rows]):
        raise ValueError("A reserved path or label differs from the frozen feature cache")
    return dict(x=part["x"][idx], y=labels)


def run(datasets, device_name, prepare_only=False):
    root = OUT / "prototype-holdout"
    assignments = prepare(root)
    if prepare_only:
        status(f"Locked all {len(assignments)} dataset manifests before scoring")
        return
    device = resolve_device(device_name)
    for ds in datasets:
        folder = root / ds
        with run_lock(folder):
            image, imeta = load_features(ds, "image")
            image.pop("test")
            text, tmeta = load_features(ds, "text")
            if imeta["config"]["classes"] != tmeta["config"]["classes"]:
                raise ValueError(f"Caption and image class IDs differ for {ds}")
            classes = len(imeta["config"]["classes"])
            split = json.loads((root / "splits" / (ds + ".json")).read_text())
            query = subset(image["train"], split["queries"])
            records, frozen_predictions = [], {}
            identity = dict(dataset=ds, shots=1, image_dim=image["train"]["x"].shape[1], classes=classes,
                            max_steps=12800, image_sha256=imeta["sha256"], trial_sha256=file_hash(PROTOCOL),
                            split_sha256=assignments[ds], implementation=file_hash(Path(vision.__file__)),
                            environment=environment(device))
            for seed in SEEDS:
                support = subset(image["train"], split["support"][str(seed)])
                val = subset(image["val"], split["validation"][str(seed)])
                models, winners = {}, {}
                for method in METHODS:
                    use_text = method == "uml_init"
                    grid, = vision.hyperparams("pilot", use_text)
                    lr, wd, batch, scale, alpha, text_shots = grid
                    config = dict(identity, seed=seed, method=method, lr=lr, wd=wd, batch_size=batch, learn_scale=scale,
                                  alpha=alpha, text_shots=text_shots, text_sha256=tmeta["sha256"] if use_text else None,
                                  text_dim=text["x"].shape[1] if method != "unimodal" else 0)
                    dest = root / "candidates" / fingerprint(config)
                    fit = vision.fit(config, support, val, text if use_text else None, device, dest)
                    if fit["config"] != config:
                        raise ValueError(f"The selected configuration differs at {dest}")
                    model = vision.make_probe(config, device).eval()
                    model.load_state_dict(torch.load(dest / "model.pt", map_location=device, weights_only=True))
                    models[method] = model
                    winners[method] = dict(candidate=dest.name, checkpoint_sha256=file_hash(dest / "model.pt"),
                                           validation_pct=fit["validation_pct"], selected_step=fit["selected_step"])
                center, centers = fit_centroids(support, classes)
                outcome = predict(query["x"], center, centers, models, device)
                for arm, pred in outcome.items():
                    parent = arm.removesuffix("_prototype")
                    fit = winners.get(parent, dict(candidate="", checkpoint_sha256="", validation_pct=None, selected_step=None))
                    correct = int((pred == query["y"]).sum())
                    records.append(dict(seed=seed, arm=arm, correct=correct, n_query=len(pred), test_pct=100 * correct / len(pred),
                                        **fit, predictions_sha256=hashlib.sha256(pred.numpy().astype("<i8",copy=False).tobytes()).hexdigest()))
                frozen_predictions[seed] = outcome
                write_csv(folder / "per-seed.csv", records, list(records[0]))
                status(f"{ds} prototype holdout seed {seed} scored {len(query['y'])} images")
            save_tensor(folder / "predictions.pt", frozen_predictions)
            means = {arm: statistics.mean(r["test_pct"] for r in records if r["arm"] == arm) for arm in frozen_predictions[1]}
            save_json(folder / "summary.json", dict(inputs=identity, readout_sha256=file_hash(Path(__file__).with_name("prototypes.py")),
                      experiment_sha256=file_hash(Path(__file__)), seed_report_sha256=file_hash(folder / "per-seed.csv"),
                      predictions_sha256=file_hash(folder / "predictions.pt"), n_query=len(query["y"]), seeds=list(SEEDS), means=means))
