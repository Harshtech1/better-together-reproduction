"""Fit the Appendix E.4 accuracy plane on nested image and caption budgets."""
import json
import os
import re
import statistics
from pathlib import Path

import numpy as np
import torch

from . import vision
from .common import OUT, atomic_write, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .features import benchmark, load_features, text_examples
from .report import write_csv

PUBLISHED = {"oxford_pets": 1034, "sun397": 1568, "caltech101": 1248, "stanford_cars": 1799,
             "dtd": 2309, "fgvc_aircraft": 3220, "oxford_flowers": 1895, "food101": 2608, "ucf101": 2617}
PUBLISHED_CLIP = {"oxford_pets": 228, "sun397": 221, "caltech101": 256, "stanford_cars": 649,
                  "dtd": 228, "fgvc_aircraft": 691, "oxford_flowers": 851, "food101": 202, "ucf101": 393}


def plane(points, words):
    design = np.array([[1, r["images_per_class"], r["captions_per_class"]] for r in points])
    acc = np.array([r["test_pct"] for r in points])
    coef, _, rank, _ = np.linalg.lstsq(design, acc, rcond=None)
    if rank != 3:
        raise ValueError("The budget grid does not identify both slopes")
    residual = float(np.sum((acc - design @ coef)**2))
    total = float(np.sum((acc - acc.mean())**2))
    ratio = float(coef[1]/coef[2]) if coef[2] > 0 and coef[1] > 0 else None
    return dict(intercept_pct=float(coef[0]), points_per_image=float(coef[1]), points_per_caption=float(coef[2]),
                r_squared=1-residual/total if total else None, words_per_caption=words, captions_per_image=ratio,
                words_per_image=ratio*words if ratio is not None else None)


def draw_indices(labels, seed=None):
    rng = torch.Generator().manual_seed(seed) if seed is not None else None
    order = []
    for label in labels.unique(sorted=True):
        idx = torch.where(labels == label)[0]
        order.append(idx[torch.randperm(len(idx), generator=rng)] if rng is not None else idx)
    return order


def run(name, seeds, device_name, encoder="dino", feature_device=None, head="text"):
    device = resolve_device(device_name)
    if encoder == "clip_rn50":
        from .clip_features import load
        image, text, meta = load(name, encoder, resolve_device(feature_device or device_name))
        image_sha = fingerprint({k: meta["sha256"][k] for k in ("train","val","test")})
        text_sha = meta["sha256"]["text"]
        classes = len(meta["config"]["classes"])
    else:
        image, imeta = load_features(name, "image")
        text, tmeta = load_features(name, "text")
        image_sha, text_sha = imeta["sha256"], tmeta["sha256"]
        classes = len(imeta["config"]["classes"])
    prompts, prompt_labels, missing = text_examples(benchmark(name), name)
    if prompt_labels != text["y"].tolist():
        raise ValueError("The cached text order and CuPL description order disagree")
    words = np.array([len(re.findall(r"\b\w+(?:['’-]\w+)*\b", t)) for t in prompts])
    config = dict(dataset=name, image_sha256=image_sha, text_sha256=text_sha,
                  max_steps=12800, classes=classes, image_dim=image["train"]["x"].shape[1],
                  text_dim=text["x"].shape[1], lr=.001, wd=0., batch_size=32, learn_scale=True,
                  implementation=file_hash(Path(__file__)), optimizer_source=file_hash(Path(vision.__file__)),
                  environment=environment(device))
    if encoder == "clip_rn50":
        config.update(aligned_encoder=encoder, logit=4.60517, patience=5, learn_scale=False)
    directory = OUT / "ratios" / name / fingerprint(dict(config, seeds=seeds, head=head))
    rows, lengths = [], {}
    with run_lock(directory):
        for seed in seeds:
            train, val, split = vision.split_for_seed(image, name, 16, seed)
            images = draw_indices(train["y"])
            captions = draw_indices(text["y"], 1001 + 2*seed)
            if min(map(len, images)) < 5 or min(map(len, captions)) < 5:
                raise ValueError("The plotted budget requires five examples per available class")
            counts = torch.cat([idx[:5] for idx in captions]).numpy()
            lengths[seed] = float(words[counts].mean())
            for n in range(1, 6):
                ix = torch.cat([idx[:n] for idx in images])
                tr = {k: train[k][ix] for k in ("x", "y")}
                for m in range(6):
                    iy = torch.cat([idx[:m] for idx in captions])
                    tx = {k: text[k][iy] for k in ("x", "y")} if m else None
                    # The image mapping has the same dimensions at all 30 coordinates.
                    method = "uml_init" if head == "text" else "uml"
                    if m == 0:
                        method = "unimodal" if encoder == "clip_rn50" else "capacity_control"
                    candidate = dict(config, seed=seed, method=method, images_per_class=n, captions_per_class=m,
                                     alpha=1.0 if m else 0.0, text_shots="selected" if m else "none",
                                     split_sha256=split, image_indices=fingerprint(ix.tolist()),
                                     text_indices=fingerprint(iy.tolist()))
                    dest = OUT / "ratios" / "candidates" / fingerprint(candidate)
                    fit = vision.fit(candidate, tr, val, tx, device, dest)
                    with run_lock(dest):
                        result = dest / "test.json"
                        if not result.exists():
                            model = vision.make_probe(candidate, device)
                            model.load_state_dict(torch.load(dest / "model.pt", weights_only=True, map_location=device))
                            pred, score = vision.classify(model, image["test"], device)
                            correct = int((pred == image["test"]["y"]).sum())
                            save_json(result, dict(test_pct=score, correct=correct, n_test=len(pred)))
                        rows.append(dict(seed=seed, images_per_class=n, captions_per_class=m, selected_step=fit["selected_step"],
                                         validation_pct=fit["validation_pct"], candidate=dest.name, **json.loads(result.read_text())))
                write_csv(directory / "points.csv", rows, list(rows[0]))
                status(f"{name} budget plane seed={seed}, {n} images per class complete")
        per_seed = {s: plane([r for r in rows if r["seed"] == s], lengths[s]) for s in seeds}
        surface = np.array([[statistics.mean(r["test_pct"] for r in rows if r["images_per_class"] == n and
                                              r["captions_per_class"] == m) for n in range(1, 6)] for m in range(6)])
        mean_points = [dict(images_per_class=n, captions_per_class=m, test_pct=surface[m,n-1])
                       for m in range(6) for n in range(1,6)]
        average = plane(mean_points, statistics.mean(lengths.values()))
        result = dict(dataset=name, encoder=encoder, head=head, seeds=seeds, per_seed=per_seed, plane=average, config=config,
                      paper_words_per_image=(PUBLISHED_CLIP if encoder=="clip_rn50" else PUBLISHED)[name], missing_text_classes=missing,
                      protocol="The first 1–5 examples per class from each official 16-shot split are nested. "
                      "Each seed uses a nested random sample of 0–5 released descriptions per available class. "
                      "The validation set and projection dimensions are fixed. UML trains on the selected descriptions. "
                      + ("These descriptions also initialize the class weights. " if head == "text" else "The classifier starts from seeded random weights. ") +
                      "Word counts use the exact selected prompts. The paper does not publish the sampled indices or caption-length conversion.")
        os.environ.setdefault("MPLCONFIGDIR", str(OUT / "matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 4), layout="constrained")
        contours = ax.contourf(range(1,6), range(6), surface, levels=10)
        ax.scatter(*np.meshgrid(range(1,6), range(6)), s=6, color="white")
        ax.set(xticks=range(1,6), yticks=range(6), xlabel="Images per class", ylabel="Captions per available class")
        fig.colorbar(contours, ax=ax, label="Held-out accuracy (%)")
        atomic_write(directory/"surface.png", lambda p: fig.savefig(p, format="png", dpi=170))
        plt.close(fig)
        save_json(directory / "summary.json", result)
    status(f"Saved {directory}")
