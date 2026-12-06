"""Encode every image from an intact distribution-shift archive in the paper's class order."""
import hashlib
import io
import json
import tarfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path, PurePosixPath

import torch
from PIL import Image
from torch.nn import functional as F

from . import shift_assets
from .assets import CLIP_WEIGHTS, MODELS, model_path
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, resolve_device, run_lock, save_json, save_tensor, status
from .features import build_transform
from .report import write_csv


DEST = OUT / "imagenet-shifts"
DIMENSIONS = {"clip_vit_b16": 512, "clip_rn50": 1024, "dinov2_small": 384}


def synset_labels():
    roster = VISION / "indices/imagenet/shot_1-seed_1.json"
    rows = json.loads(roster.read_text())["train"]["data"]
    mapping = {PurePosixPath(r["impath"]).parent.name: r["label"] for r in rows}
    if len(mapping) != 1000 or set(mapping.values()) != set(range(1000)):
        raise ValueError("The published ImageNet roster must map all 1,000 synsets uniquely")
    return mapping, file_hash(roster)


def images(path, domain, synsets):
    def label(name):
        member = PurePosixPath(name)
        if any(p.startswith(".") or p == "__MACOSX" for p in member.parts):
            return None
        parent = member.parent.name
        if domain == "imagenetv2":
            return int(parent) if parent.isdigit() else None
        return synsets.get(parent)

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                index = label(info.filename)
                if index is not None and not info.is_dir():
                    yield info.filename, index, archive.read(info)
    else:
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                index = label(member.name)
                if index is not None and member.isfile():
                    yield member.name, index, archive.extractfile(member).read()


def weight_artifact(encoder):
    if encoder == "dinov2_small":
        path = model_path("image") / "model.safetensors"
        return path, file_hash(path)
    filename, expected = CLIP_WEIGHTS[encoder]
    path = DOWNLOADS / filename
    if file_hash(path) != expected:
        raise ValueError(f"Unexpected {encoder} checkpoint")
    return path, expected


def image_encoder(encoder, weights, device):
    if encoder == "dinov2_small":
        from timm import create_model
        model = create_model(MODELS["image"][0].split("/")[1], pretrained=True, img_size=224,
                             pretrained_cfg_overlay={"file": str(weights)})
        return model.float().eval().requires_grad_(False).to(device)
    from engine.clip import clip
    model, _ = clip.load(str(weights), device="cpu", jit=False)
    visual = model.visual.float().eval().requires_grad_(False).to(device)
    return lambda batch: F.normalize(visual(batch).float(), dim=1)


@torch.inference_mode()
def extract(domain, encoder, device_name, batch_size=48, fetch=False):
    if batch_size < 1:
        raise ValueError("The image batch must contain at least one sample")
    device = resolve_device(device_name)
    path = shift_assets.archive(domain, fetch)
    synsets, split_hash = synset_labels()
    weights, weight_hash = weight_artifact(encoder)
    _, expected_rows, expected_classes, archive_hash, url = shift_assets.SOURCES[domain]
    spec = dict(domain=domain, encoder=encoder, source_url=url, archive_sha256=archive_hash, weights_sha256=weight_hash,
                roster_sha256=split_hash, transform_sha256=file_hash(VISION / "engine/transforms/default.py"),
                implementation_sha256=file_hash(Path(__file__)), runtime=environment(device), batch_size=batch_size)
    folder = DEST / "features" / domain / encoder
    with run_lock(folder):
        marker = folder / "summary.json"
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["spec"] == spec and all(file_hash(folder / name) == h for name,h in old["files"].items()):
                return
        model = image_encoder(encoder, weights, device)
        transform = build_transform("crop")

        def decode(example):
            name, label, content = example
            with Image.open(io.BytesIO(content)) as image:
                x = transform(image.convert("RGB"))
            return x, dict(path=name, imagenet_class=label, sha256=hashlib.sha256(content).hexdigest())

        iterator = images(path, domain, synsets)
        rows, chunks = [], []
        with ThreadPoolExecutor(max_workers=3) as workers:
            while batch := list(islice(iterator, batch_size)):
                tensors, records = zip(*workers.map(decode, batch), strict=True)
                chunks.append(model(torch.stack(tensors).to(device)).float().cpu())
                rows.extend(records)
                if len(rows) % (50 * batch_size) == 0:
                    status(f"{domain} {encoder}: encoded {len(rows):,} of {expected_rows:,}")
        ordered = sorted(range(len(rows)), key=lambda i:rows[i]["path"])
        rows = [rows[i] for i in ordered]
        counts = Counter(row["imagenet_class"] for row in rows)
        paths = [row["path"] for row in rows]
        x = torch.cat(chunks)[ordered]
        if (len(rows) != expected_rows or len(set(paths)) != expected_rows or len(counts) != expected_classes
                or not set(counts).issubset(range(1000)) or x.shape != (expected_rows, DIMENSIONS[encoder])
                or not torch.isfinite(x).all() or (domain == "imagenetv2" and set(counts.values()) != {10})):
            raise ValueError(f"Unexpected {domain} release counts, labels, filenames or features")
        y = torch.tensor([row["imagenet_class"] for row in rows])
        save_tensor(folder / "features.pt", dict(x=x, y=y))
        write_csv(folder / "images.csv", rows, ["path","imagenet_class","sha256"])
        save_json(marker, dict(spec=spec, images=len(rows), classes=len(counts), counts=counts,
                               unique_image_bytes=len({r["sha256"] for r in rows}),
                               files={p:file_hash(folder/p) for p in ("features.pt","images.csv")}))
        status(f"{domain} {encoder}: verified {len(rows):,} images across {len(counts)} classes")
