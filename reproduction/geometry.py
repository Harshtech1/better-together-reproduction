"""Measure Appendix F.3 geometry on the saved, validation-selected frozen probes."""
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch
from sklearn.metrics import davies_bouldin_score, silhouette_score

from . import vision
from .common import OUT, atomic_write, file_hash, fingerprint, save_json, save_tensor, status
from .features import load_features
from .report import write_csv


def margin(x, labels, weights):
    scores = x @ weights.T
    rows = torch.arange(len(x))
    true_scores = scores[rows, labels].clone()
    scores[rows, labels] = -torch.inf
    rival_scores, rivals = scores.max(1)
    lengths = (weights[labels] - weights[rivals]).norm(dim=1)
    valid = lengths > 0
    return ((true_scores[valid] - rival_scores[valid]) / lengths[valid]), int((~valid).sum())


def separation(x, labels):
    if len(labels.unique()) >= len(labels):
        return dict(silhouette=None, davies_bouldin=None)
    data, y = x.numpy(), labels.numpy()
    return dict(silhouette=float(silhouette_score(data, y, metric="euclidean")),
                davies_bouldin=float(davies_bouldin_score(data, y)))


def figures(output, shots, records):
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    metrics = (("head_margin", "Head-space margin"), ("logit_silhouette", "Logit silhouette"),
               ("logit_davies_bouldin", "Logit Davies–Bouldin"))
    for ax, (metric, title) in zip(axes, metrics):
        for method, label in (("unimodal","Image only"), ("uml","UML"), ("uml_init","Text-initialized UML")):
            x, y, err = [], [], []
            for shot in shots:
                values = [r[metric] for r in records if (r["split"],r["method"],r["shots"]) == ("train",method,shot)
                          and r[metric] is not None]
                if values:
                    x.append(shot)
                    y.append(statistics.mean(values))
                    err.append(statistics.stdev(values))
            ax.errorbar(x, y, yerr=err, marker="o", label=label, capsize=2)
        ax.set(xlabel="Images per class", title=title, xticks=shots)
    axes[0].legend(frameon=False, fontsize=7)
    atomic_write(output / "geometry.png", lambda p: fig.savefig(p, format="png", dpi=160))
    plt.close(fig)
    shot = 2 if 2 in shots else shots[0]
    saved = torch.load(output / f"inner-products-{shot}shot-uml_init-1.pt", weights_only=True)
    ids = saved["classes_with_text"][:30]
    fig, ax = plt.subplots(figsize=(5.2,4), layout="constrained")
    heat = ax.imshow(saved["products"][ids][:,ids].numpy(), cmap="magma", aspect="equal")
    ax.set(xlabel="Class mean text embedding", ylabel="Class head weight", title=f"Text-initialized UML · {shot}-shot · seed 1")
    fig.colorbar(heat, ax=ax, label="Inner product")
    atomic_write(output / "prototype-heatmap.png", lambda p: fig.savefig(p, format="png", dpi=165))
    plt.close(fig)


@torch.inference_mode()
def run(dataset, shots, profile, wait=False):
    if wait:
        from .suite import finished
        while missing := [s for s in shots if not finished(dataset,s,[1,2,3],profile)]:
            small, large = ("fewshot-grids", "appendix-probe-grids") if profile=="paper" else ("benchmarks", "additional-shots")
            for unit in {small if shot<=4 else large for shot in missing}:
                active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", f"better-together-{unit}.service"])
                if active.returncode:
                    raise FileNotFoundError(f"{unit} stopped with {dataset} {profile} reports still pending for {missing}")
            time.sleep(30)
    images, image_meta = load_features(dataset, "image")
    text, text_meta = load_features(dataset, "text")
    output = OUT / "analyses" / "geometry" / dataset / profile
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for shot in shots:
        matches = sorted((OUT / "reports").glob(f"{dataset}-{shot}shot-{profile}-12800-*-1_2_3.json"))
        if not matches:
            raise FileNotFoundError(f"Missing completed three-seed {shot}-shot run for {dataset}")
        seen = set()
        for path in matches:
            for result in json.loads(path.read_text())["records"]:
                method, seed = result["method"], result["seed"]
                if method not in ("unimodal", "uml", "uml_init") or (method, seed) in seen:
                    continue
                c = result["config"]
                if c["image_sha256"] != image_meta["sha256"] or method != "unimodal" and c["text_sha256"] != text_meta["sha256"]:
                    raise ValueError("The selected classifier and current feature cache have different hashes")
                seen.add((method, seed))
                ckpt = OUT / "vision" / "candidates" / fingerprint(c) / "model.pt"
                model = vision.make_probe(c, torch.device("cpu")).eval()
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                train, _, _ = vision.split_for_seed(images, dataset, shot, seed)
                head = model.head.weight * model.img_scale
                effective = head if method == "unimodal" else head @ model.project.weight
                common = dict(shots=shot, seed=seed, method=method, candidate=ckpt.parent.name, model_sha256=file_hash(ckpt))
                for name, part in (("train", train), ("test", images["test"])):
                    measured = {"head": [], "image": []}
                    counts = {"head": 0, "image": 0}
                    projected, logits = [], []
                    for x, y in zip(part["x"].split(256), part["y"].split(256)):
                        shared = model.project(x)
                        for key, features, weight in (("head", shared, head), ("image", x, effective)):
                            values, undefined = margin(features, y, weight)
                            measured[key].append(values)
                            counts[key] += undefined
                        if name == "train":
                            projected.append(shared)
                            logits.append(shared @ head.T)
                    row = dict(**common, split=name, n=len(part["y"]))
                    for key, batches in measured.items():
                        values = torch.cat(batches)
                        row[f"{key}_margin"] = float(values.mean()) if len(values) else None
                        row[f"{key}_undefined"] = counts[key]
                    for key, chunks in (("representation", projected), ("logit", logits)):
                        scores = separation(torch.cat(chunks), part["y"]) if chunks else dict(silhouette=None, davies_bouldin=None)
                        row.update({f"{key}_{k}": v for k, v in scores.items()})
                    records.append(row)
                if method != "unimodal":
                    means = vision.class_means(text["x"], text["y"], c["classes"])
                    present = text["y"].unique(sorted=True)
                    products = model.head.weight @ means.T
                    save_tensor(output / f"inner-products-{shot}shot-{method}-{seed}.pt",
                                {"products": products, "classes_with_text": present})
        if seen != {(m,s) for m in ("unimodal","uml","uml_init") for s in (1,2,3)}:
            raise ValueError(f"Incomplete set of classifiers for {dataset}/{shot}")
    write_csv(output / "metrics.csv", records, list(records[0]))
    figures(output, shots, records)
    save_json(output / "summary.json", dict(dataset=dataset, shots=shots, profile=profile, records=records,
              implementation=file_hash(Path(__file__)),
              measurement="Equation 5 uses the highest incorrect logit. Margins are measured in both the trained head's input coordinates and the common frozen image coordinates. "
                          "Train and test margins are separate. Silhouette and Davies–Bouldin use the labeled few-shot training points, in both projected and logit space. "
                          "One-shot clustering metrics are undefined. The appendix omits the feature-space and split choice."))
    status(f"Saved {output}")
