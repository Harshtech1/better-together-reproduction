"""Supervised frozen-feature experiments for Table 2, with validation-only selection."""
import itertools
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import load_features
from engine.optimizer.optim import build_optimizer
from engine.optimizer.scheduler import build_lr_scheduler

METHODS = ("unimodal", "uml", "uml_init", "trimmed", "capacity_control")


def sampled_indices(part, entries):
    indices = entries["indices"]
    if len(indices) != len(set(indices)) or len(indices) != len(entries["data"]):
        raise ValueError("Invalid published few-shot indices")
    for i, row in zip(indices, entries["data"]):
        path = Path(row["impath"]).as_posix().removeprefix("./").removeprefix("data/")
        if part["paths"][i] != path or int(part["y"][i]) != row["label"]:
            raise ValueError(f"Published index {i} disagrees with its recorded path/label: {path}")
    return torch.tensor(indices)


def split_for_seed(image, dataset, shots, seed):
    if shots == -1:
        return image["train"], image["val"], "full"
    path = VISION / "indices" / dataset / f"shot_{shots}-seed_{seed}.json"
    entries = json.loads(path.read_text())
    out = []
    for key in ("train", "val"):
        part = image[key]
        idx = sampled_indices(part, entries[key])
        out.append(dict(x=part["x"][idx], y=part["y"][idx]))
    return *out, file_hash(path)


def class_means(text_x, text_y, nclasses, trim=False):
    means = []
    for label in range(nclasses):
        vectors = text_x[text_y == label]
        if not len(vectors):
            means.append(text_x.new_zeros(text_x.shape[1]))
            continue
        if trim and len(vectors) >= 5:
            similarity = F.cosine_similarity(vectors, vectors.mean(0, keepdim=True))
            order = torch.argsort(similarity, descending=True, stable=True)
            vectors = vectors[order[:len(vectors)-len(vectors)//5]]
        means.append(vectors.mean(0))
    return torch.stack(means)


class Probe(nn.Module):
    def __init__(self, image_dim, shared_dim, nclasses, projection, learn_scale):
        super().__init__()
        self.project = nn.Linear(image_dim, shared_dim, bias=False) if projection else nn.Identity()
        self.head = nn.Linear(shared_dim, nclasses, bias=False)
        self.img_scale = nn.Parameter(torch.ones(()), requires_grad=learn_scale)
        self.txt_scale = nn.Parameter(torch.ones(()), requires_grad=learn_scale)

    def forward(self, images):
        return self.head(self.project(images)) * self.img_scale

    def text_logits(self, texts):
        return self.head(texts) * self.txt_scale


class Batches:
    def __init__(self, size, batch, seed, device):
        self.size, self.batch, self.device = size, min(size, batch), device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.offset = size

    def next(self):
        if self.offset + self.batch > self.size:
            self.order = torch.randperm(self.size, generator=self.generator, device=self.device)
            self.offset = 0
        idx = self.order[self.offset:self.offset+self.batch]
        self.offset += self.batch
        return idx


@torch.inference_mode()
def classify(model, data, device):
    pred = torch.cat([model(x.to(device)).argmax(1).cpu() for x in data["x"].split(512)])
    return pred, 100 * float((pred == data["y"]).double().mean())


def make_probe(config, device):
    torch.manual_seed(config["seed"])
    if config.get("aligned_encoder"):
        model = Probe(config["image_dim"], config["image_dim"], config["classes"], False, False)
        scale = torch.tensor(config["logit"]).exp().item()
        model.img_scale.fill_(scale)
        model.txt_scale.fill_(scale)
        return model.to(device)
    projection = config["method"] != "unimodal"
    width = config["text_dim"] if projection else config["image_dim"]
    return Probe(config["image_dim"], width, config["classes"], projection, config["learn_scale"]).to(device)


def fit(config, tr, va, text, device, directory):
    with run_lock(directory):
        metrics = directory / "validation.json"
        if metrics.exists() and (directory / "model.pt").exists():
            return json.loads(metrics.read_text())
        t = time.perf_counter()
        model = make_probe(config, device)
        method, batch, seed = config["method"], config["batch_size"], config["seed"]
        x, y = tr["x"].to(device), tr["y"].to(device)
        images = Batches(len(y), batch, 2*seed+1000, device)
        use_text = method in ("uml", "uml_init", "trimmed")
        if use_text:
            tx, ty = text["x"].to(device), text["y"].to(device)
            nclasses = config["classes"]
            if config["text_shots"] == "15":
                sampler = torch.Generator().manual_seed(seed)
                ids = []
                for label in range(nclasses):
                    members = (text["y"] == label).nonzero().flatten()
                    ids.append(members[torch.randperm(len(members), generator=sampler)[:15]])
                ids = torch.cat(ids).to(device)
                tx, ty = tx[ids], ty[ids]
            if method in ("uml_init", "trimmed"):
                prior = class_means(tx, ty, nclasses, trim=method == "trimmed")
                with torch.no_grad():
                    model.head.weight.copy_(F.normalize(prior, dim=1))
                if config.get("projection_init") == "ridge":
                    from .projection import initialize_projection
                    initialize_projection(model.project, x, y, prior, ty)
            if config["text_shots"] == "average":
                present = torch.unique(ty, sorted=True)
                tx = class_means(tx, ty, nclasses)[present]
                ty = present
            texts = Batches(len(ty), batch, 2*seed+1001, device)
        opt = build_optimizer(model.parameters(), "adamw", config["lr"], config["wd"])
        sched = build_lr_scheduler(opt, "cosine", 50, config["max_steps"], warmup_type="linear", warmup_lr=1e-5)
        best, stale = -math.inf, 0
        for step in range(config["max_steps"]):
            ix = images.next()
            loss = F.cross_entropy(model(x[ix]), y[ix])
            if use_text:
                iy = texts.next()
                loss = loss + config["alpha"] * F.cross_entropy(model.text_logits(tx[iy]), ty[iy])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % 100 == 0:
                _, score = classify(model, va, device)
                if score > best:
                    best, stale, best_step = score, 0, step+1
                    best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
                if stale >= config.get("patience", 10):
                    break
        save_tensor(directory / "model.pt", best_weights)
        info = dict(config=config, validation_pct=best, selected_step=best_step,
                    executed_steps=step+1, seconds=time.perf_counter()-t)
        save_json(metrics, info)
        return info


def hyperparams(profile, use_text):
    if profile == "pilot":
        yield 0.001, 0.0, 32, True, 1.0 if use_text else 0.0, "average" if use_text else "none"
        return
    alphas = (0.3, 0.5, 0.7, 1.0, 1.5) if use_text else (0.0,)
    text_shots = ("average", "15") if use_text else ("none",)
    yield from itertools.product((0.001, 0.0001), (0.0, 0.001, 0.01), (8, 32),
                                 (False, True), alphas, text_shots)


def run(dataset, shots, seeds, methods, profile, device_name, max_steps):
    device = resolve_device(device_name)
    image, img_meta = load_features(dataset, "image")
    # An actual unimodal run requires no text data or text encoder.
    text, text_meta = (None, {})
    if any(m in ("uml", "uml_init", "trimmed") for m in methods):
        text, text_meta = load_features(dataset, "text")
    nclasses = len(img_meta["config"]["classes"])
    records = []
    ordered = list(methods)
    if "trimmed" in ordered:
        if "uml_init" in ordered:
            ordered.remove("uml_init")
        ordered.insert(ordered.index("trimmed"), "uml_init")
    for seed in seeds:
        tr, va, split_id = split_for_seed(image, dataset, shots, seed)
        base_config = None
        for method in ordered:
            use_text = method in ("uml", "uml_init", "trimmed")
            candidates = []
            grid = hyperparams(profile, use_text)
            if method == "trimmed":
                grid = [tuple(base_config[k] for k in ("lr", "wd", "batch_size", "learn_scale", "alpha", "text_shots"))]
            for lr, wd, batch, scale, alpha, text_shots in grid:
                config = dict(dataset=dataset, shots=shots, seed=seed, method=method, lr=lr, wd=wd,
                              batch_size=batch, learn_scale=scale, alpha=alpha, text_shots=text_shots,
                              max_steps=max_steps, classes=nclasses, image_dim=tr["x"].shape[1],
                              text_dim=text["x"].shape[1] if use_text else (3200 if method == "capacity_control" else 0),
                              image_sha256=img_meta["sha256"], text_sha256=text_meta.get("sha256") if use_text else None,
                              split_sha256=split_id, implementation=file_hash(Path(__file__)), environment=environment(device))
                directory = OUT / "vision" / "candidates" / fingerprint(config)
                metrics = fit(config, tr, va, text, device, directory)
                candidates.append((metrics, directory))
            selected, directory = max(candidates, key=lambda item: item[0]["validation_pct"])
            if method == "uml_init":
                base_config = selected["config"]
            if method not in methods:
                continue
            with run_lock(directory):
                out = directory / "test.json"
                if not out.exists():
                    model = make_probe(selected["config"], device)
                    model.load_state_dict(torch.load(directory / "model.pt", map_location=device, weights_only=True))
                    pred, acc = classify(model, image["test"], device)
                    save_json(out, dict(test_pct=acc, n_test=len(pred), correct=int((pred == image["test"]["y"]).sum())))
                record = dict(**selected, **json.loads(out.read_text()), method=method, seed=seed)
                if method == "trimmed":
                    record["matched_baseline_candidate"] = fingerprint(base_config)
            records.append(record)
            status(f"{dataset} {shots}-shot seed={seed} {method} val={record['validation_pct']:.2f} test={record['test_pct']:.2f}")
    summary = dict(experiment=dataset, shots=shots, profile=profile, records=records, target="image top-1 accuracy (%)")
    name = f"{dataset}-{shots}shot-{profile}-{max_steps}-{'_'.join(methods)}-{'_'.join(map(str,seeds))}.json"
    save_json(OUT / "reports" / name, summary)
    return summary
