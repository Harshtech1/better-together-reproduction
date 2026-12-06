"""Table 1. Train on separate streams, fit a visual probe, select on validation."""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pad_sequence

from .common import (MULTI, OUT, environment, file_hash, fingerprint, resolve_device,
                     run_lock, save_json, save_tensor, status)

# The released MultiBench modules use imports relative to this directory.
sys.path.insert(0, str(MULTI))
from datasets.affect.get_data import get_dataloader
from models import Linear, Transformer
from train import UML, set_seed

DATASETS = {
    "mustard": ("sarcasm", "sarcasm.pkl", 128),
    "mosi": ("mosi", "mosi_data.pkl", 32),
    "mosei": ("mosei", "mosei_senti_data.pkl", 32),
    "ur_funny": ("humor", "humor.pkl", 128),
    "mimic": ("mimic", "im.pk", 128),
    "mimic_legacy": ("mimic", "im.pk", 128),
}


class SequenceSplit:
    """Cache the released preprocessing; preserve each batch's original padding."""

    def __init__(self, dataset, name, device):
        rows = [dataset[i] for i in range(len(dataset))]
        self.lengths = [torch.tensor([len(row[i]) for row in rows]) for i in (0, 2)]
        self.features = [pad_sequence([row[i] for row in rows], batch_first=True).to(device)
                         for i in (0, 2)]
        raw = np.array([row[-1].item() for row in rows])
        self.labels = (raw >= 0).astype(int) if name in ("mosi", "mosei") else (raw > 0).astype(int)
        if not all(bool(torch.isfinite(x).all()) for x in self.features):
            raise ValueError(f"Non-finite inputs after upstream preprocessing for {name}")

    def batch(self, modality, indices):
        length = int(self.lengths[modality][indices].max())
        data = self.features[modality]
        return data[:, :length].index_select(0, indices.to(data.device))

    def __len__(self):
        return len(self.labels)


def load_data(name, device):
    code, filename, batch = DATASETS[name]
    path = MULTI / "data_files" / filename
    if code == "mimic":
        from .mimic import load_clinical
        return load_clinical(path, device, legacy_normalization=name=="mimic_legacy"), file_hash(path)
    loaders = get_dataloader(str(path), batch_size=batch, data_type=code, robust_test=False,
                             num_workers=0, train_shuffle=False, vision_norm=name == "mustard")
    return [SequenceSplit(loader.dataset, name, device) for loader in loaders], file_hash(path)


def build_model(split, config, device):
    dims = [data.shape[-1] for data in split.features]
    d = config["zdim"]
    x = Linear(dims[0], d)
    y = Linear(dims[1], d)
    shared = Transformer(d, d, nhead=5, num_layers=5, out_last=False,
                         pos_embd=True, pos_learnable=True)
    return UML(x, y, shared, [Linear(d, dim) for dim in dims], modality=config["method"]).to(device)


@torch.no_grad()
def embed_x(model, split, batch):
    model.eval()
    chunks = []
    for indices in torch.arange(len(split)).split(batch):
        visual = split.batch(0, indices)
        chunks.append(model.encoder(model.xproj_in(visual)).mean(dim=1).cpu().numpy())
    return np.concatenate(chunks)


def fit_probe(model, train, name, batch):
    if name == "mosi":
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver="liblinear"))
    else:
        probe = LogisticRegression(max_iter=200)
    return probe.fit(embed_x(model, train, batch), train.labels)


def train_epochs(model, train, config):
    seed, batch = config["seed"], config["batch_size"]
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    gx = torch.Generator().manual_seed(2 * seed + 1000)
    gy = torch.Generator().manual_seed(2 * seed + 1001)
    for epoch in range(config["epochs"]):
        model.train()
        x_order = torch.randperm(len(train), generator=gx).split(batch)
        y_order = torch.randperm(len(train), generator=gy).split(batch)
        warm = epoch < config["warm_epochs"]
        for ix, iy in zip(x_order, y_order):
            x = None if warm and config["warm_modality"] == "y" else train.batch(0, ix)
            y = None
            if config["method"] == "uml" and not (warm and config["warm_modality"] == "x"):
                y = train.batch(1, iy)
            losses = model(x, y)
            loss = losses["loss_x"] + losses["loss_y"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        yield epoch + 1, loss.detach()


def fit_candidate(config, splits, device, directory):
    with run_lock(directory):
        path = directory / "validation.json"
        if path.exists() and (directory / "model.pt").exists():
            return json.loads(path.read_text())
        start = time.perf_counter()
        train, val, _ = splits
        seed, batch = config["seed"], config["batch_size"]
        set_seed(seed)
        model = build_model(train, config, device)
        for epoch, loss in train_epochs(model, train, config):
            if epoch == 1 or epoch % 25 == 0:
                status(f"{config['dataset']} {config['method']} seed={seed} epoch={epoch}/{config['epochs']} loss={loss.item():.5f}")
        probe = fit_probe(model, train, config["dataset"], batch)
        val_accuracy = 100 * probe.score(embed_x(model, val, batch), val.labels)
        save_tensor(directory / "model.pt", {k: v.cpu() for k, v in model.state_dict().items()})
        info = dict(config=config, validation_pct=val_accuracy, seconds=time.perf_counter()-start)
        save_json(path, info)
        return info


def candidate_outcome(fit, config, splits, device, directory):
    rejected = directory / "nonfinite.json"
    with run_lock(directory):
        if rejected.exists() and not (directory / "validation.json").is_file():
            failure = json.loads(rejected.read_text())
            if failure["config"] != config:
                raise ValueError(f"Numerical failure belongs to a different configuration in {directory}")
            return failure
    try:
        return fit(config, splits, device, directory)
    except ValueError as exc:
        # The archived runners pass the learned embeddings to scikit-learn's probe.
        # Keep numerical failures distinct from I/O errors, bad input shapes and missing labels.
        reason = str(exc).partition("\n")[0]
        if reason != "Input X contains NaN." and not reason.startswith("Input X contains infinity"):
            raise
    failure = dict(config=config, status="nonfinite", reason=reason)
    with run_lock(directory):
        if (directory / "validation.json").is_file() and (directory / "model.pt").is_file():
            return json.loads((directory / "validation.json").read_text())
        save_json(rejected, failure)
    status(f"Excluded non-finite probe input for {config['dataset']} {config['method']} "
           f"lr={config['lr']} width={config['zdim']} seed={config['seed']}")
    return failure


def run(name, profile, seeds, device_name, epochs=100, direction="x", source_sha256=None):
    from .replay import archived_multibench, training_source
    source = source_sha256 or training_source(name, profile)
    runner = sys.modules[__name__] if source == file_hash(Path(__file__)) else archived_multibench(source)
    device = resolve_device(device_name)
    splits, data_hash = runner.load_data(name, device)
    sizes = [len(s) for s in splits]
    status(f"{name}: train/val/test={sizes}, {environment(device)['device']}")
    lrs = (1e-4, 1e-3, 1e-2) if profile == "paper" else (1e-4,)
    widths = (10, 40, 150, 300) if profile == "paper" else (40,)
    warmups = {"pilot": (0,), "warmup": (30,), "paper": (0,30,50,70)}[profile]
    selections, invalid = [], []
    for method in ("unimodal", "uml"):
        candidates = []
        for lr, width, warm in itertools.product(lrs, widths, (0,) if method == "unimodal" else warmups):
            seed_runs = []
            for seed in seeds:
                config = dict(dataset=name, method=method, seed=seed, lr=lr, zdim=width,
                              batch_size=DATASETS[name][2], epochs=epochs,
                              warm_epochs=warm+int(direction=="release-y" and warm>0),
                              warm_modality=("y" if direction=="release-y" else direction) if warm else "none", data_sha256=data_hash,
                              implementation=source, environment=environment(device))
                directory = OUT / "multibench" / "candidates" / fingerprint(config)
                metrics = candidate_outcome(runner.fit_candidate, config, splits, device, directory)
                if metrics.get("status") == "nonfinite":
                    invalid.append(directory.name)
                else:
                    seed_runs.append((metrics, directory))
            if len(seed_runs) == len(seeds):
                candidates.append((float(np.mean([r["validation_pct"] for r, _ in seed_runs])), seed_runs))
        if not candidates:
            raise ValueError(f"No {name} {method} configuration has finite validation scores on all requested seeds")
        selections.append(max(candidates, key=lambda item: item[0])[1])
    records = []
    for selected in selections:
        for metrics, directory in selected:
            config = metrics["config"]
            test_path = directory / "test.json"
            with run_lock(directory):
                if test_path.exists():
                    result = json.loads(test_path.read_text())
                else:
                    model = runner.build_model(splits[0], config, device)
                    model.load_state_dict(torch.load(directory / "model.pt", map_location=device, weights_only=True))
                    probe = runner.fit_probe(model, splits[0], name, config["batch_size"])
                    pred = probe.predict(runner.embed_x(model, splits[2], config["batch_size"]))
                    result = dict(test_pct=float(100 * np.mean(pred == splits[2].labels)),
                                  correct=int(np.sum(pred == splits[2].labels)), n_test=sizes[2])
                    save_json(test_path, result)
            records.append(dict(**metrics, **result, method=config["method"], seed=config["seed"]))
    summary = dict(experiment=name, profile=profile, epochs=epochs, sizes=sizes,
                   target="static-only top-1 accuracy (%)" if name.startswith("mimic") else "visual top-1 accuracy (%)", records=records)
    if invalid:
        summary.update(nonfinite_candidates=invalid, selection_source_sha256=file_hash(Path(__file__)),
                       selection_policy="Require a finite validation score on every requested seed. Retain all numerical failures.")
    path = OUT / "reports" / f"{name}-{profile}-{direction}-{epochs}-{'_'.join(map(str,seeds))}.json"
    save_json(path, summary)
    status(f"Saved {path}")
    return summary
