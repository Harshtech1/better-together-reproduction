"""Appendix E.11, Table 27. Alternate single-modality optimizer updates on SUN397."""
import json
import statistics
from fractions import Fraction
from pathlib import Path

import torch
from torch.nn import functional as F

from . import vision
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import load_features
from .report import write_csv


RATIOS = (0.25, 0.5, 1.0, 2.0, 4.0)
PAPER = {
    "uml": {2: [49.03,49.23,49.65,49.56,49.97], 4: [59.05,59.06,58.87,58.92,58.70],
            8: [64.63,65.24,64.57,64.98,65.29], 16: [68.55,68.79,68.50,68.86,68.36]},
    "uml_init": {1: [42.60,42.13,41.79,41.95,42.04], 2: [52.83,53.01,53.15,53.04,52.81],
                 4: [61.10,61.09,60.89,60.63,60.99], 8: [65.29,65.32,65.82,65.15,65.21],
                 16: [69.19,68.91,69.19,68.51,68.71]},
}


def cycle(ratio):
    r = Fraction(ratio)
    return ["image"]*r.denominator + ["text"]*r.numerator


def fit(config, tr, val, text, device, directory):
    with run_lock(directory):
        marker = directory/"validation.json"
        if marker.is_file() and (directory/"model.pt").is_file():
            return json.loads(marker.read_text())
        model = vision.make_probe(config, device)
        x, y = tr["x"].to(device), tr["y"].to(device)
        tx, ty = text["x"].to(device), text["y"].to(device)
        means = vision.class_means(tx, ty, config["classes"])
        if config["method"]=="uml_init":
            with torch.no_grad():
                model.head.weight.copy_(F.normalize(means, dim=1))
        ty = torch.unique(ty, sorted=True)
        tx = means[ty]
        batch, seed = config["batch_size"], config["seed"]
        images = vision.Batches(len(y), batch, 1000+2*seed, device)
        texts = vision.Batches(len(ty), batch, 1001+2*seed, device)
        order = cycle(config["ratio"])
        optimizer = vision.build_optimizer(model.parameters(), "adamw", config["lr"], config["wd"])
        sched = vision.build_lr_scheduler(optimizer, "cosine", 50, config["max_steps"], "linear", 1e-5)
        best, stale = -1, 0
        counts = {"image": 0, "text": 0}
        for step in range(config["max_steps"]):
            modality = order[step % len(order)]
            if modality == "image":
                idx = images.next()
                logits, labels = model(x[idx]), y[idx]
            else:
                idx = texts.next()
                logits, labels = model.text_logits(tx[idx]), ty[idx]
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(logits, labels).backward()
            optimizer.step()
            sched.step()
            counts[modality] += 1
            if step % 100 == 0:
                _, accuracy = vision.classify(model, val, device)
                if accuracy > best:
                    best, best_step, stale, selected_counts = accuracy, step+1, 0, counts.copy()
                    weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:
                    stale += 1
                if stale >= 10:
                    break
        save_tensor(directory/"model.pt", weights)
        metrics = dict(config=config, validation_pct=best, selected_step=best_step, selected_batches=selected_counts,
                       total_batches=counts)
        save_json(marker, metrics)
        return metrics


def run(shots_list, seeds, device_name):
    device = resolve_device(device_name)
    images, imeta = load_features("sun397","image")
    text, tmeta = load_features("sun397","text")
    for shots in shots_list:
        dest = OUT/"batch-ratio"/"sun397"/f"{shots}shot-{'_'.join(map(str,seeds))}"
        with run_lock(dest):
            rows, comparison = [], []
            for method, targets in PAPER.items():
                if shots not in targets:
                    continue
                for ratio in (1.0, 0.25, 0.5, 2.0, 4.0):
                    results = []
                    for seed in seeds:
                        tr, val, split = vision.split_for_seed(images, "sun397", shots, seed)
                        config = dict(dataset="sun397", shots=shots, seed=seed, method=method, ratio=ratio, lr=.001, wd=0.,
                                      batch_size=32, learn_scale=True, classes=len(imeta["config"]["classes"]),
                                      max_steps=12800, image_dim=tr["x"].shape[1], text_dim=text["x"].shape[1],
                                      image_sha256=imeta["sha256"], text_sha256=tmeta["sha256"], split_sha256=split,
                                      implementation=file_hash(Path(__file__)), common_trainer=file_hash(Path(vision.__file__)),
                                      environment=environment(device))
                        candidate = OUT/"batch-ratio"/"candidates"/fingerprint(config)
                        info = fit(config, tr, val, text, device, candidate)
                        model = vision.make_probe(config, device)
                        model.load_state_dict(torch.load(candidate/"model.pt", weights_only=True, map_location=device))
                        pred, score = vision.classify(model, images["test"], device)
                        rows.append(dict(method=method, ratio=ratio, seed=seed, test_pct=score, validation_pct=info["validation_pct"],
                                         n_test=len(pred), correct=int((pred==images["test"]["y"]).sum()), candidate=candidate.name,
                                         image_updates=info["selected_batches"]["image"], text_updates=info["selected_batches"]["text"]))
                        results.append(score)
                    published = targets[shots][RATIOS.index(ratio)]
                    comparison.append(dict(method=method, ratio=ratio, local_pct=statistics.mean(results),
                                           seed_sd=statistics.stdev(results) if len(results)>1 else None, paper_pct=published))
                    write_csv(dest/"per-seed.csv", rows, list(rows[0]))
                    write_csv(dest/"comparison.csv", comparison, list(comparison[0]))
                    status(f"SUN397 {shots}-shot {method}, {ratio:g} text/image updates: {statistics.mean(results):.2f}%")
            save_json(dest/"summary.json", dict(shots=shots, seeds=seeds, comparison=comparison,
                      protocol="One optimizer update per modality batch. Each cycle consumes its image batch(es) first, "
                               "then its text batch(es). The optimizer budget and stopping rule count total updates. "
                               "The fixed pilot uses averaged CuPL class features, independent shuffled streams, and validation selection."))
