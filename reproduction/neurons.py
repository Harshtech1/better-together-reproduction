"""Figures 10, 11 and 40. Track paired activations after training on unpaired streams."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import multibench
from .common import OUT, atomic_write, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status

GROUPS = ("all", "sarcastic", "non_sarcastic")
PARTS = ("validation", "test")


def pearson(x, y):
    """Return a correlation per column, using the paper's zero for undefined values."""
    x = x.double() - x.double().mean(0)
    y = y.double() - y.double().mean(0)
    denominator = x.norm(dim=0) * y.norm(dim=0)
    return torch.where(denominator > 0, (x * y).sum(0) / denominator, 0.0).clamp(-1, 1)


@torch.inference_mode()
def observe(model, split, batch):
    model.eval()
    visual, text = [], []
    for indices in torch.arange(len(split)).split(batch):
        x, y = model.get_embedding(split.batch(0, indices), split.batch(1, indices))
        visual.append(x.cpu())
        text.append(y.cpu())
    x, y = torch.cat(visual), torch.cat(text)
    labels = torch.from_numpy(split.labels)
    return torch.stack([pearson(x, y), pearson(x[labels == 1], y[labels == 1]),
                        pearson(x[labels == 0], y[labels == 0])])


def seed_run(directory, config, parts, device):
    dest = directory / fingerprint(config)
    with run_lock(dest):
        path = dest / "correlations.pt"
        manifest = dest / "seed.json"
        if manifest.exists() and path.is_file():
            meta = json.loads(manifest.read_text())
            if file_hash(path) == meta["sha256"]:
                return torch.load(path, weights_only=True), dest
        multibench.set_seed(config["seed"])
        model = multibench.build_model(parts[0], config, device)
        def snapshot():
            return torch.stack([observe(model, part, config["batch_size"]) for part in parts[1:]])
        curves = [snapshot()]
        for epoch, _ in multibench.train_epochs(model, parts[0], config):
            curves.append(snapshot())
            if epoch % 10 == 0:
                status(f"MUStARD neuron analysis seed={config['seed']} epoch={epoch}")
        curves = torch.stack(curves)
        save_tensor(path, curves)
        save_json(manifest, dict(config=config, sha256=file_hash(path), groups=GROUPS, splits=PARTS))
        return curves, dest


def write_curves(path, data):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "epoch", "split", "neuron", *GROUPS])
        for seed, curves in data.items():
            for epoch, parts in enumerate(curves.numpy()):
                for split, scores in zip(PARTS, parts):
                    for neuron, values in enumerate(scores.T):
                        writer.writerow([seed, epoch, split, neuron, *values])


def plot(path, seed, curves, units):
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(9, 7), sharex=True, sharey=True, layout="constrained")
    for ax, unit in zip(axes.flat, units):
        for i, (label, color) in enumerate(zip(("Overall", "Sarcastic", "Non-sarcastic"),
                                               ("#137b68", "#365a9d", "#ab4f68"))):
            ax.plot(curves[:, 1, i, unit], color=color, label=label)
        ax.set_title(f"Unit {unit}")
        ax.axhline(0, color="0.75", linewidth=.5)
    axes[0, 0].set_ylim(-1, 1)
    axes[-1, 0].legend(loc="lower left", fontsize=7, frameon=False)
    fig.suptitle(f"MUStARD held-out activation correlations · seed {seed}")
    fig.supxlabel("Training epoch")
    fig.supylabel("Pearson correlation")
    atomic_write(path, lambda tmp: fig.savefig(tmp, dpi=160, format="png"))
    plt.close(fig)


def run(seeds, device_name):
    device = resolve_device(device_name)
    parts, digest = multibench.load_data("mustard", device)
    directory = OUT / "analyses" / "mustard-neurons"
    config = dict(dataset="mustard", method="uml", batch_size=128, zdim=150, lr=1e-4,
                  epochs=30, warm_epochs=0, warm_modality="none", data_sha256=digest,
                  environment=environment(device), implementation=file_hash(Path(__file__)),
                  training_implementation=file_hash(Path(multibench.__file__)))
    data, rows = {}, []
    for seed in seeds:
        curves, dest = seed_run(directory, dict(config, seed=seed), parts, device)
        data[seed] = curves
        validation = curves[-1, 0, 0]
        units = validation.abs().argsort(descending=True, stable=True)[:9]
        final, initial = curves[-1, 1], curves[0, 1]
        rows.append(dict(seed=seed, source=dest.name, units=units.tolist(),
                         initial_mean_abs_r=initial[0, units].abs().mean().item(),
                         final_mean_abs_r=final[0, units].abs().mean().item(),
                         initial_max_abs_r=initial[0].abs().max().item(),
                         final_max_abs_r=final[0].abs().max().item(),
                         non_sarcastic_larger_abs_r=int((final[2, units].abs() > final[1, units].abs()).sum())))
    run_id = fingerprint(dict(config, seeds=seeds))
    run_dir = directory / run_id
    with run_lock(run_dir):
        atomic_write(run_dir / "curves.csv", lambda p: write_curves(p, data))
        plot(run_dir / "heldout-correlations.png", seeds[0], data[seeds[0]], rows[0]["units"])
        summary = dict(config=config, run=run_id, seeds=seeds, records=rows, sizes=[len(p) for p in parts],
                       protocol="Independent training permutations. The final validation |Pearson r| ranks the nine units in each seed. "
                                "The reported trajectories use the corresponding paired clips in the separate test split. "
                                "The 150-dimensional width and learning rate are reconstruction choices.")
        save_json(run_dir / "summary.json", summary)
        save_json(directory / "latest.json", summary)
    status(f"Saved {run_dir}")
    return summary
