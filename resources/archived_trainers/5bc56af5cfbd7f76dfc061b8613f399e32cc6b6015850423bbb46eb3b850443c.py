"""The locked comparison of two initial values for UML's existing image projection."""
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from . import vision
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import load_features
from .report import write_csv

PROTOCOL = Path(__file__).with_name("projection_trial.json")
DATASETS = ("oxford_pets", "dtd", "caltech101", "oxford_flowers", "ucf101", "fgvc_aircraft", "stanford_cars", "food101", "sun397")


@torch.no_grad()
def initialize_projection(projection, x, y, prior, text_labels):
    # Solve only the class-sized system. All inputs are training class means.
    shared = sorted(set(y.tolist()) & set(text_labels.tolist()))
    if not shared:
        return
    image = torch.stack([x[y == c].mean(0) for c in shared]).cpu().double()
    target = prior[shared].cpu().double()
    valid = (image.norm(dim=1) > 0) & (target.norm(dim=1) > 0)
    if not valid.any():
        return
    u = F.normalize(image[valid], dim=1)
    v = F.normalize(target[valid], dim=1)
    original = projection.weight.detach().cpu().double().T
    old = u @ original
    gram = u @ u.T + torch.eye(len(u), dtype=u.dtype)
    residual = v * old.norm(dim=1, keepdim=True) - old
    update = u.T @ torch.linalg.solve(gram, residual)
    projection.weight.copy_((original + update).T)


def run_dataset(name, device):
    image, imeta = load_features(name, "image")
    text, tmeta = load_features(name, "text")
    base = dict(dataset=name, shots=1, method="uml_init", classes=len(imeta["config"]["classes"]),
                image_dim=image["train"]["x"].shape[1], text_dim=text["x"].shape[1],
                lr=.001, wd=0., batch_size=32, learn_scale=True, alpha=1., text_shots="average", max_steps=12800,
                image_sha256=imeta["sha256"], text_sha256=tmeta["sha256"], environment=environment(device),
                implementation=file_hash(Path(__file__)), optimizer_implementation=file_hash(Path(vision.__file__)),
                protocol_sha256=file_hash(PROTOCOL))
    folder = OUT / "projection" / name
    with run_lock(folder):
        rows = []
        for seed in (1, 2, 3):
            train, val, split = vision.split_for_seed(image, name, 1, seed)
            for initialization in ("random", "ridge"):
                config = dict(base, seed=seed, split_sha256=split, projection_init=initialization)
                directory = OUT / "projection" / "candidates" / fingerprint(config)
                metrics = vision.fit(config, train, val, text, device, directory)
                with run_lock(directory):
                    test = directory / "test.json"
                    if not test.exists() or not (directory / "predictions.pt").exists():
                        model = vision.make_probe(config, device)
                        model.load_state_dict(torch.load(directory / "model.pt", weights_only=True, map_location=device))
                        predictions, score = vision.classify(model, image["test"], device)
                        correct = int((predictions == image["test"]["y"]).sum())
                        save_tensor(directory / "predictions.pt", predictions)
                        save_json(test, dict(test_pct=score, n_test=len(predictions), correct=correct))
                    result = json.loads(test.read_text())
                rows.append(dict(dataset=name, seed=seed, projection=initialization, candidate=directory.name,
                                 validation_pct=metrics["validation_pct"], selected_step=metrics["selected_step"], **result))
            write_csv(folder / "per-seed.csv", rows, list(rows[0]))
            status(f"{name} seed={seed} initialized UML {rows[-2]['test_pct']:.2f}, ridge {rows[-1]['test_pct']:.2f}")
        by_seed = {s: {r["projection"]: r["test_pct"] for r in rows if r["seed"]==s} for s in (1,2,3)}
        deltas = [v["ridge"] - v["random"] for v in by_seed.values()]
        save_json(folder / "summary.json", dict(dataset=name, records=rows, config=base, paired_deltas=deltas,
                                               mean_delta_pp=statistics.mean(deltas)))


def run(names, device_name, wait):
    device = resolve_device(device_name)
    for name in names:
        if wait:
            while any(not (OUT / "features" / name / f"{k}.json").exists() for k in ("image","text")):
                active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "better-together-benchmarks.service"])
                if active.returncode:
                    raise FileNotFoundError(f"Feature producer has stopped before creating both caches for {name}")
                time.sleep(30)
        run_dataset(name, device)
        from .report import report
        report()
