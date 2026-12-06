"""Recompute the one-shot holdout predictions directly from saved matrices and image identities."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from .common import OUT, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .features import load_features
from .audit import predictions as validation_predictions
from .prototype_holdout import METHODS, PROTOCOL, SEEDS, prepare, subset
from .report import write_csv
from .vision import hyperparams


@torch.inference_mode()
def replay(support, queries, states, device):
    labels, order = support["y"].sort()
    if labels.tolist() != list(range(len(labels))):
        raise ValueError("The holdout audit requires exactly one labelled support per class")
    def unit(x):
        return x / x.norm(dim=1,keepdim=True).clamp_min(1e-12)
    def score_vector(x):
        return unit(x - x.mean(dim=1,keepdim=True))
    center = support["x"].mean(dim=0)
    prototypes = unit(unit(support["x"][order] - center)).to(device)
    center = center.to(device)
    states = {m:{k:v.to(device) for k,v in state.items()} for m,state in states.items()}
    arms = {"prototype": []}
    for m in states:
        arms[m] = []
        arms[m+"_prototype"] = []
    for batch in queries.split(512):
        x = batch.to(device)
        cosine = unit(x - center) @ prototypes.T
        arms["prototype"].append(cosine.argmax(1).cpu())
        for name, state in states.items():
            projected = F.linear(x,state["project.weight"]) if "project.weight" in state else x
            logits = F.linear(projected,state["head.weight"]) * state["img_scale"]
            arms[name].append(logits.argmax(1).cpu())
            arms[name+"_prototype"].append((score_vector(logits) + score_vector(cosine)).argmax(1).cpu())
    return {name:torch.cat(chunks) for name,chunks in arms.items()}


def run(datasets, device_name):
    root = OUT / "prototype-holdout"
    splits = prepare(root)
    device = resolve_device(device_name)
    for ds in datasets:
        folder = root / ds
        with run_lock(folder):
            run = json.loads((folder / "summary.json").read_text())
            source = run["inputs"]
            image, meta = load_features(ds, "image")
            image.pop("test")
            _, textmeta = load_features(ds, "text")
            if (source["trial_sha256"] != file_hash(PROTOCOL) or source["split_sha256"] != splits[ds]
                    or source["image_sha256"] != meta["sha256"] or run["seeds"] != list(SEEDS)
                    or run["readout_sha256"] != file_hash(Path(__file__).with_name("prototypes.py"))
                    or file_hash(folder / "per-seed.csv") != run["seed_report_sha256"]
                    or file_hash(folder / "predictions.pt") != run["predictions_sha256"]):
                raise ValueError(f"Holdout evidence differs for {ds}")
            split = json.loads((root / "splits" / (ds+".json")).read_text())
            query = subset(image["train"], split["queries"])
            saved = torch.load(folder / "predictions.pt", map_location="cpu", weights_only=True)
            with (folder / "per-seed.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            expected = {"prototype", *METHODS, *(m+"_prototype" for m in METHODS)}
            by_arm = {(int(r["seed"]),r["arm"]):r for r in rows}
            if len(rows) != 3*len(expected) or set(by_arm) != {(s,m) for s in SEEDS for m in expected}:
                raise ValueError(f"Missing holdout seeds or controls for {ds}")
            checks = []
            for seed in SEEDS:
                support = subset(image["train"], split["support"][str(seed)])
                validation = subset(image["val"], split["validation"][str(seed)])
                states = {}
                for m in METHODS:
                    row = by_arm[seed,m]
                    checkpoint = root / "candidates" / row["candidate"] / "model.pt"
                    info = json.loads(checkpoint.with_name("validation.json").read_text())
                    c = info["config"]
                    settings = tuple(c[k] for k in ("lr","wd","batch_size","learn_scale","alpha","text_shots"))
                    fixed, = hyperparams("pilot", m=="uml_init")
                    combined = by_arm[seed,m+"_prototype"]
                    if (fingerprint(c) != row["candidate"] or c["seed"] != seed or c["method"] != m
                            or settings != fixed or any(combined[k]!=row[k] for k in
                                                        ("candidate","checkpoint_sha256","validation_pct","selected_step"))
                            or any(c[k]!=v for k,v in source.items()) or file_hash(checkpoint) != row["checkpoint_sha256"]
                            or float(row["validation_pct"]) != info["validation_pct"] or int(row["selected_step"]) != info["selected_step"]
                            or c["text_sha256"] != (textmeta["sha256"] if m == "uml_init" else None)):
                        raise ValueError(f"Holdout validation or checkpoint mismatch at {checkpoint}")
                    states[m] = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    val_pred = validation_predictions(validation["x"], states[m], device)
                    score = 100 * int((val_pred==validation["y"]).sum()) / len(val_pred)
                    if not math.isclose(score,info["validation_pct"],abs_tol=1e-9):
                        raise ValueError(f"The reserved one-shot validation score differs at {checkpoint}")
                actual = replay(support, query["x"], states, device)
                if set(saved[seed]) != expected:
                    raise ValueError(f"Missing saved predictions for {ds} seed {seed}")
                for arm,pred in actual.items():
                    row = by_arm[seed,arm]
                    correct = int((pred == query["y"]).sum())
                    digest = hashlib.sha256(pred.numpy().astype("<i8",copy=False).tobytes()).hexdigest()
                    if (not torch.equal(pred,saved[seed][arm]) or digest != row["predictions_sha256"]
                            or correct != int(row["correct"]) or len(pred) != int(row["n_query"])
                            or not math.isclose(float(row["test_pct"]),100*correct/len(pred),abs_tol=1e-9)):
                        raise ValueError(f"Independent holdout predictions disagree for {ds} seed {seed} {arm}")
                    checks.append(dict(seed=seed, arm=arm, n_query=len(pred), correct=correct, predictions_sha256=digest))
            if (set(run["means"]) != expected or any(not math.isclose(run["means"][m],statistics.mean(
                100*r["correct"]/r["n_query"] for r in checks if r["arm"]==m),abs_tol=1e-9) for m in expected)):
                raise ValueError(f"Holdout means disagree for {ds}")
            write_csv(folder / "replay.csv", checks, list(checks[0]))
            save_json(folder / "audit.json", dict(summary_sha256=file_hash(folder / "summary.json"), split_sha256=splits[ds],
                      implementation_sha256=file_hash(Path(__file__)), validated_checkpoints=len(METHODS)*len(SEEDS),
                      replay_sha256=file_hash(folder / "replay.csv"), vectors=len(checks), predictions=sum(r["n_query"] for r in checks)))
            status(f"Holdout {ds} matched all {len(checks)} prediction vectors on {len(query['y'])} reserved images")
