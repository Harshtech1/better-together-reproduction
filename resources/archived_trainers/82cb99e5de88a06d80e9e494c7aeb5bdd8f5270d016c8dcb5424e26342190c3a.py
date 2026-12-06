"""Frozen shared-space CLIP probes and the class-pair planes in Appendix F.2."""
import csv
import hashlib
import itertools
import os
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from . import clip_features, vision
from .common import OUT, atomic_write, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .report import write_csv


PAIRS = {"oxford_pets": ("Russian Blue", "Abyssinian"), "dtd": ("knitted", "cobwebbed"),
         "oxford_flowers": ("ball moss", "passion flower")}
METHODS = ("unimodal", "uml", "uml_init")
LABELS = {"unimodal": "Image only", "uml": "UML", "uml_init": "Text-initialized UML"}


def reference(encoder, dataset, shots, method):
    with Path(__file__).with_name("clip_reference.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["encoder"] == encoder and int(row["shots"]) == shots and row["method"] == method:
                return float(row[dataset])
    raise ValueError(f"Missing published {encoder}/{dataset}/{shots}/{method} row")


def decision_axes(weights, class_means):
    first = weights[0] - weights[1]
    if first.norm() < 1e-8:
        raise ValueError("The two classes have identical classifier weights")
    first = F.normalize(first, dim=0)
    diff = class_means[0] - class_means[1]
    second = diff - torch.dot(diff, first) * first
    if second.norm() < 1e-8:
        raise ValueError("Training class means do not define the second projection axis")
    return torch.stack((first, F.normalize(second, dim=0)), dim=1)


def plot_pair(dataset, output, seed, tr, test, texts, classes, heads):
    import matplotlib
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / "matplotlib"))
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = PAIRS[dataset]
    by_name = {value.replace("_", " ").lower(): int(key) for key, value in classes.items()}
    labels = [by_name[name.lower()] for name in names]
    means = torch.stack([tr["x"][tr["y"] == label].mean(0) for label in labels])
    fig, plots = plt.subplots(1, 2, figsize=(9.8, 4.3), layout="constrained")
    rows, scores = [], []
    for ax, method in zip(plots, ("unimodal", "uml")):
        weights = heads[method][labels]
        basis = decision_axes(weights, means)
        correct = total = 0
        for j, (label, name, color) in enumerate(zip(labels, names, ("#346d9d", "#b44f28"))):
            for kind, data, marker, size in (("test", test, "o", 12), ("train", tr, "X", 75), ("text", texts, "^", 24)):
                ids = torch.where(data["y"] == label)[0]
                if not len(ids):
                    continue
                coords = data["x"][ids] @ basis
                x, y = coords.unbind(1)
                ax.scatter(x, y, s=size, marker=marker, color=color, alpha=.35 if kind == "test" else .83,
                           label=f"{name}, {kind}", linewidths=.2)
                rows.extend(dict(method=method, seed=seed, group=kind, label=name, row=int(i),
                                 axis_1=float(u), axis_2=float(v)) for i, u, v in zip(ids, x, y))
                if kind == "test":
                    correct += int(((data["x"][ids] @ weights.T).argmax(1) == j).sum())
                    total += len(ids)
        scores.append(dict(method=method, seed=seed, n_pair_test=total, pair_test_pct=100*correct/total))
        ax.axvline(0, color="#353535", lw=1, ls="--")
        ax.set(title=f"{LABELS[method]}  ·  {100*correct/total:.1f}% within pair",
               xlabel="Classifier weight difference", ylabel="Orthogonal training-mean difference")
        ax.spines[["right", "top"]].set_visible(False)
    handles, legends = plots[0].get_legend_handles_labels()
    fig.legend(handles, legends, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.suptitle(f"{names[0]} and {names[1]}  ·  CLIP RN50  ·  2-shot, seed {seed}")
    atomic_write(output / f"decision-seed-{seed}.png", lambda path: fig.savefig(path, format="png", dpi=155))
    plt.close(fig)
    write_csv(output / f"coordinates-seed-{seed}.csv", rows, list(rows[0]))
    return scores


def settings(profile, use_text):
    if profile == "pilot":
        return [(0.001, 0.0, 1.0 if use_text else 0.0, "average" if use_text else "none")]
    return itertools.product((0.001, 0.0001), (0.0, 0.001, 0.01),
                             (0.3, 0.5, 0.7, 1.0, 1.5) if use_text else (0.0,),
                             ("average", "15") if use_text else ("none",))


def run(datasets, encoders, shots_list, seeds, profile, device_name, feature_device=None):
    if -1 in shots_list and any(enc != "clip_rn50" for enc in encoders):
        raise ValueError("Table 21 lists full-data probes for CLIP ResNet-50 only")
    device = resolve_device(device_name)
    for encoder, dataset in itertools.product(encoders, datasets):
        images, texts, meta = clip_features.load(dataset, encoder, resolve_device(feature_device or device_name))
        for shots in shots_list:
            dest = OUT / "aligned" / encoder / dataset / f"{shots}shot-{profile}-{'_'.join(map(str,seeds))}"
            with run_lock(dest):
                records, pairs, comparisons = [], [], []
                for seed in seeds:
                    tr, va, split_sha = vision.split_for_seed(images, dataset, shots, seed)
                    heads = {}
                    for method in METHODS:
                        use_text = method != "unimodal"
                        candidates = []
                        for lr, wd, alpha, text_shots in settings(profile, use_text):
                            config = dict(dataset=dataset, aligned_encoder=encoder, method=method, shots=shots,
                                          seed=seed, classes=len(meta["config"]["classes"]), image_dim=tr["x"].shape[1],
                                          text_dim=texts["x"].shape[1], batch_size=32, learn_scale=False, logit=4.60517,
                                          max_steps=12800, patience=5, lr=lr, wd=wd, alpha=alpha, text_shots=text_shots,
                                          features=meta["sha256"], split_sha256=split_sha, environment=environment(device),
                                          trainer=file_hash(Path(vision.__file__)), implementation=file_hash(Path(__file__)))
                            candidate = OUT / "aligned" / "candidates" / fingerprint(config)
                            val = vision.fit(config, tr, va, texts if use_text else None, device, candidate)
                            candidates.append((val, candidate))
                        selected, candidate = max(candidates, key=lambda item: item[0]["validation_pct"])
                        model = vision.make_probe(selected["config"], device)
                        weights = torch.load(candidate / "model.pt", weights_only=True, map_location=device)
                        model.load_state_dict(weights)
                        pred, score = vision.classify(model, images["test"], device)
                        heads[method] = model.head.weight.detach().cpu()
                        records.append(dict(seed=seed, method=method, test_pct=score, validation_pct=selected["validation_pct"],
                                            selected_step=selected["selected_step"], candidate=candidate.name, n_test=len(pred)))
                        if shots == -1:
                            from .audit import predictions
                            replayed = predictions(images["test"]["x"], weights, device)
                            if not torch.equal(pred, replayed):
                                raise ValueError(f"CLIP full-data checkpoint replay disagreed for {dataset} {method} seed {seed}")
                            digest = hashlib.sha256(pred.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
                            records[-1].update(correct=int((pred == images["test"]["y"]).sum()),
                                               checkpoint_sha256=file_hash(candidate / "model.pt"), predictions_sha256=digest)
                        status(f"{dataset} {encoder} {shots}-shot seed={seed} {method} test={score:.2f}")
                    if shots == 2 and encoder == "clip_rn50" and dataset in PAIRS:
                        pairs.extend(plot_pair(dataset, dest, seed, tr, images["test"], texts, meta["config"]["classes"], heads))
                for method in METHODS:
                    values = [row["test_pct"] for row in records if row["method"] == method]
                    published = reference(encoder, dataset, shots, method)
                    comparisons.append(dict(method=method, local_pct=statistics.mean(values), paper_pct=published,
                                            gap_pp=statistics.mean(values)-published,
                                            seed_sd=statistics.stdev(values) if len(values)>1 else None))
                write_csv(dest / "per-seed.csv", records, list(records[0]))
                if pairs:
                    write_csv(dest / "pair-accuracy.csv", pairs, list(pairs[0]))
                write_csv(dest / "comparison.csv", comparisons, list(comparisons[0]))
                save_json(dest / "summary.json", dict(dataset=dataset, encoder=encoder, shots=shots, seeds=seeds, profile=profile,
                          probe_device=str(device), feature_device=meta["config"]["environment"]["device"],
                          feature_manifest=meta["directory"], missing_text_classes=texts["missing_classes"],
                          truncated_prompts=texts["truncated"], comparison=comparisons, pair_scores=pairs))
