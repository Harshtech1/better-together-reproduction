"""Table 20 full-data fine-tuning of the CLIP RN50 image tower and shared classifier."""
import hashlib
import itertools
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from . import finetune_ratio as training
from .assets import CLIP_WEIGHTS
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import benchmark, names_and_labels, text_examples, verify_splits
from .report import write_csv
from .vision import build_lr_scheduler, build_optimizer, class_means
from engine.datasets.utils import DatasetWrapper, TextTensorDataset
from engine.models.head import UMLClip
from engine.tools.utils import set_random_seed
from engine.transforms.default import build_transform


class ImageTower(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.visual = clip_model.visual

    def encode_image(self, images):
        return self.visual(images.to(dtype=self.visual.conv1.weight.dtype))


def native_model(config, device):
    filename, _ = CLIP_WEIGHTS["clip_rn50"]
    return UMLClip(str(DOWNLOADS / filename), config["classes"], logit_scale_init=config["log_scale"]).to(device)


def model_for(config, device):
    model = native_model(config, device)
    model.vision_model = ImageTower(model.vision_model)
    return model


def settings(method, profile):
    if method == "unimodal":
        return [(0., "none")]
    if profile == "pilot":
        return [(1., "average")]
    return list(itertools.product((.2, .5, .7, 1., 1.5), ("average", "15")))


def captions(data, shot, seed, n):
    if shot == "none":
        return None, None
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1001 + 2*seed)
        chosen = TextTensorDataset(data["x"], data["y"], torch.zeros_like(data["y"]), n_shots=15 if shot == "15" else "average")
    x, labels = chosen.input_tensor, chosen.label_tensor
    return TensorDataset(x, labels), class_means(x, labels, n)


def text_cache(dataset, entries, bench, device):
    classes = bench.lab2cname
    root = OUT / "aligned/features" / dataset / "clip_rn50"
    files = sorted(root.glob("*/manifest.json"))
    if not files:
        from .clip_features import load
        load(dataset, "clip_rn50", device)
        files = sorted(root.glob("*/manifest.json"))
    filename, expected = CLIP_WEIGHTS["clip_rn50"]
    if file_hash(DOWNLOADS / filename) != expected:
        raise ValueError("The original CLIP RN50 weights differ from their download digest")
    descriptor = file_hash(VISION / "descriptions/cupl" / f"descriptors_{dataset}.json")
    for path in files:
        meta = json.loads(path.read_text())
        cfg = meta["config"]
        if (cfg["dataset"], cfg["encoder"], cfg["checkpoint"], cfg["splits"], cfg["classes"], cfg["descriptors"]) != (
                dataset, "clip_rn50", expected, fingerprint(entries), {str(k):v for k,v in classes.items()}, descriptor):
            continue
        text_file = path.parent / "text.pt"
        if file_hash(text_file) != meta["sha256"]["text"]:
            raise ValueError(f"The frozen CuPL text features changed at {text_file}")
        data = torch.load(text_file, weights_only=True, map_location="cpu")
        _, labels, missing = text_examples(bench, dataset)
        if (data["x"].shape != (len(labels), 1024) or data["y"].tolist() != labels or data["missing_classes"] != missing):
            raise ValueError(f"The RN50 captions differ from the released descriptors or class order for {dataset}")
        return data, meta, path
    raise ValueError(f"Missing original CLIP RN50 class and split identities for {dataset}")


def check_update(base, images, text, device):
    seed = 1
    set_random_seed(seed)
    config = dict(base, seed=seed, method="uml_init", alpha=1., text_shots="average")
    data, means = captions(text, "average", seed, config["classes"])
    image = next(iter(DataLoader(images, batch_size=4)))
    batch = next(iter(DataLoader(data, batch_size=4)))
    model = native_model(config, device).eval()
    with torch.no_grad():
        model.head.weight.copy_(F.normalize(means))
        original = model(image["img"].to(device), batch[0].to(device))
        model.vision_model = ImageTower(model.vision_model)
        replay = model(image["img"].to(device), batch[0].to(device))
        if not all(torch.equal(a,b) for a,b in zip(original, replay)):
            raise ValueError("RN50 image and caption logits disagree with the released UMLClip")
    model.train()
    params = (model.vision_model.visual.conv1.weight, model.head.weight)
    before = [p.detach().clone() for p in params]
    opt = build_optimizer(model.parameters(), "adamw", config["lr"], config["wd"])
    sched = build_lr_scheduler(opt, "cosine", 50, config["max_steps"], "linear", 1e-5)
    loss = training.joint_update(model, opt, sched, image, batch, 1., device)
    diff = [float((p.detach()-w).norm()) for p,w in zip(params,before)]
    if not math.isfinite(loss) or not all(math.isfinite(v) and v > 0 for v in diff):
        raise ValueError("RN50 needs finite gradients updating both the image encoder and shared classifier")
    save_json(OUT / "checks" / f"table20-{config['dataset']}-gradient.json", dict(config=config, n_images=4, n_captions=4,
              native_logits_match=True, loss=loss, backbone_change_l2=diff[0], head_change_l2=diff[1]))
    status(f"Table 20 {config['dataset']} matched released RN50 logits and updated its backbone and head on {device}")


def score(config, folder, result, images, entries, val, device):
    model = model_for(config, device)
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    vp, vy = training.predictions(model, val, device)
    if (vy.tolist() != [y for _,y in entries["val"]] or int((vp == vy).sum()) != result["selected"]["validation_correct"]):
        raise ValueError(f"RN50 validation replay differs at {folder}")
    loader = DataLoader(images["test"], batch_size=64, num_workers=2)
    pred, labels = training.predictions(model, loader, device)
    if labels.tolist() != [y for _,y in entries["test"]]:
        raise ValueError(f"RN50 held-out image roster differs at {folder}")
    checkpoint = folder / "test-predictions.pt"
    if checkpoint.is_file() and not torch.equal(torch.load(checkpoint, map_location="cpu", weights_only=True), pred):
        raise ValueError(f"RN50 original held-out predictions changed at {folder}")
    save_tensor(checkpoint, pred)
    correct = int((pred == labels).sum())
    return dict(seed=config["seed"], method=config["method"], alpha=config["alpha"], text_shots=config["text_shots"],
                candidate=folder.name, **result["selected"], correct=correct, n_test=len(labels), test_pct=100*correct/len(labels),
                checkpoint_sha256=result["checkpoint_sha256"], trajectory_sha256=result["trajectory_sha256"],
                predictions_sha256=hashlib.sha256(pred.numpy().astype("<i8",copy=False).tobytes()).hexdigest())


def run(datasets, methods, profile, device_name, check_only):
    device = resolve_device(device_name)
    for ds in datasets:
        bench = benchmark(ds)
        verify_splits(bench)
        entries = {p:names_and_labels(getattr(bench,p)) for p in ("train","val","test")}
        images = {p:DatasetWrapper(getattr(bench,p), build_transform("crop")) for p in entries}
        text, meta, manifest = text_cache(ds, entries, bench, device)
        base = dict(dataset=ds, encoder="clip_rn50", training="joint", classes=bench.num_classes, max_steps=12800,
                    batch_size=64, lr=5e-5, wd=0., log_scale=4.60517, environment=environment(device),
                    weights_sha256=CLIP_WEIGHTS["clip_rn50"][1], text_sha256=meta["sha256"]["text"], splits_id=fingerprint(entries),
                    implementation_sha256=file_hash(Path(__file__)), training_sha256=file_hash(Path(training.__file__)),
                    model_sha256=file_hash(VISION / "engine/models/head.py"), manifest=str(manifest.relative_to(OUT)),
                    missing_caption_classes=text["missing_classes"])
        if check_only:
            check_update(base, images["train"], text, device)
            continue
        val = DataLoader(images["val"], batch_size=64, num_workers=2)
        for method in methods:
            dest = OUT / "clip-finetune" / profile / ds / method
            with run_lock(dest):
                rows, grid = [], []
                for seed in (1,2,3):
                    candidates = []
                    for alpha, shots in settings(method, profile):
                        config = dict(base, method=method, seed=seed, alpha=alpha, text_shots=shots)
                        folder = OUT / "clip-finetune/candidates" / fingerprint(config)
                        data, means = captions(text, shots, seed, bench.num_classes)
                        with run_lock(folder):
                            fit = training.fit(config, images["train"], data, val, device, folder,
                                               model_factory=model_for, initial_head=means)
                        candidates.append((fit, folder))
                    winner, folder = max(candidates, key=lambda pair:pair[0]["selected"]["validation_correct"])
                    for fit, directory in candidates:
                        grid.append(dict(seed=seed, candidate=directory.name, alpha=fit["config"]["alpha"], text_shots=fit["config"]["text_shots"],
                                         validation_correct=fit["selected"]["validation_correct"], n_val=fit["selected"]["n_val"],
                                         selected=directory == folder, checkpoint_sha256=fit["checkpoint_sha256"]))
                    with run_lock(folder):
                        rows.append(score(winner["config"], folder, winner, images, entries, val, device))
                    write_csv(dest / "per-seed.csv", rows, list(rows[0]))
                    write_csv(dest / "validation.csv", grid, list(grid[0]))
                save_json(dest / "summary.json", dict(protocol=base, method=method, profile=profile, seeds=[1,2,3],
                          test_pct=sum(r["test_pct"] for r in rows)/3, candidates=len(grid),
                          per_seed_sha256=file_hash(dest / "per-seed.csv"), validation_sha256=file_hash(dest / "validation.csv")))
