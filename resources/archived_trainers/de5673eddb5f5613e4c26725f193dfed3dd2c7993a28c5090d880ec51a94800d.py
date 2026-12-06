"""Pinned DINO image embeddings for the alternate-backbone comparisons in Appendix E."""
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from timm import create_model
from torch.utils.data import DataLoader

from .assets import SSL_IMAGE
from .common import DOWNLOADS, OUT, environment, file_hash, fingerprint, run_lock, save_json, save_tensor, status
from .features import benchmark, names_and_labels, verify_splits
from engine.datasets.utils import DatasetWrapper
from engine.transforms.default import build_transform


MODELS = {
    "dinov2_b14": (*SSL_IMAGE, "55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b"),
    "dino_b16": ("timm/vit_base_patch16_224.dino", "4735e392aa9f07d74d9aa296f7be800da73699df",
                 "93181583427d6de3e18ab0e6ee4df35736cfc51a3c1bf9ae0e9b53b1316598dc"),
    "dino_b8": ("timm/vit_base_patch8_224.dino", "0d725ac467f73fd42e16bc0c86446db2d689d702",
                "01be14b99784a4c0970a5703214513588daf27014e908ac7ea08967b7bd80f5f"),
    "dinov2_l14": ("timm/vit_large_patch14_dinov2.lvd142m", "4741e1cafbf45415e77074bb0cb42dba76c8684a",
                   "0424a5d1b515278cba3c6640ccbeaacc41de59d3a93df0dd5e494285eea2b355"),
}


def weights(backbone):
    repo, rev, digest = MODELS[backbone]
    hub = DOWNLOADS / "huggingface/hub"
    name = "model.safetensors"
    path = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / rev / name
    if not path.is_file():
        path = Path(hf_hub_download(repo, name, revision=rev, cache_dir=hub, token=False))
    if file_hash(path) != digest:
        raise ValueError(f"Unexpected weight checksum for {repo} revision {rev}")
    return path


def token_cache(dataset, backbone, split_id):
    if backbone == "dinov2_b14":
        for path in sorted((OUT / "ssl/tokens").glob("*/source.json")):
            info = json.loads(path.read_text())
            if info["dataset"] == dataset and info["image"] == list(SSL_IMAGE) and info["splits"] == split_id:
                return path.parent
    return None


@torch.inference_mode()
def extract_split(model, dataset, token_dir, split, device):
    if token_dir is not None:
        path = token_dir / f"{split}.npy"
        info = json.loads((token_dir / f"{split}.json").read_text())
        if file_hash(path) != info["sha256"]:
            raise ValueError(f"Patch cache differs for {split} in {token_dir}")
        tokens = torch.from_numpy(np.load(path, mmap_mode="c"))
        features = torch.cat([model.forward_head(batch.to(device)).float().cpu() for batch in tokens.split(32)])
        # Independently check the cached-token path against the native image forward pass.
        inputs = torch.stack([dataset[i]["img"] for i in range(min(4, len(dataset)))])
        torch.testing.assert_close(features[:len(inputs)], model(inputs.to(device)).float().cpu(), atol=3e-4, rtol=3e-4)
        return features
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=3, pin_memory=device.type == "cuda")
    return torch.cat([model(batch["img"].to(device, non_blocking=True)).float().cpu() for batch in loader])


def load(dataset, backbone, device):
    bench = benchmark(dataset)
    verify_splits(bench)
    parts = ("train", "val", "test")
    entries = {p: names_and_labels(getattr(bench, p)) for p in parts}
    split_id = fingerprint(list(entries.values()))
    repo, revision, weight_sha = MODELS[backbone]
    cfg = dict(dataset=dataset, repo=repo, revision=revision, weights_sha256=weight_sha, splits=split_id,
               classes={str(k): v for k, v in bench.lab2cname.items()}, transform="crop", img_size=224,
               extractor_sha256=file_hash(Path(__file__)), runtime=environment(device))
    folder = OUT / "backbones/features" / backbone / dataset / fingerprint(cfg)
    checksums, features, sources = {}, {}, {}
    with run_lock(folder):
        cached = token_cache(dataset, backbone, split_id)
        model = None
        for part in parts:
            path, marker = folder / f"{part}.pt", folder / f"{part}.json"
            if path.is_file() and marker.is_file():
                saved = json.loads(marker.read_text())
                if file_hash(path) != saved["sha256"]:
                    raise ValueError(f"Frozen embedding checksum differs at {path}")
                data = torch.load(path, weights_only=True, map_location="cpu")
                sources[part] = saved["source"]
            else:
                if model is None:
                    model = create_model(repo.split("/")[1], pretrained=True, img_size=224,
                                         pretrained_cfg_overlay={"file": str(weights(backbone))}).eval().requires_grad_(False).to(device)
                wrapped = DatasetWrapper(getattr(bench, part), build_transform("crop"))
                x = extract_split(model, wrapped, cached, part, device)
                if x.ndim != 2 or len(x) != len(entries[part]) or not torch.isfinite(x).all():
                    raise ValueError(f"Invalid {dataset} {backbone} {part} embeddings")
                data = dict(x=x, paths=[p for p, _ in entries[part]], y=torch.tensor([c for _, c in entries[part]]))
                save_tensor(path, data)
                sources[part] = str(cached.relative_to(OUT)) if cached else "original images"
                save_json(marker, dict(sha256=file_hash(path), source=sources[part]))
                status(f"{dataset} {backbone} {part}: {tuple(x.shape)}")
            features[part] = data
            checksums[part] = file_hash(path)
        manifest = folder / "manifest.json"
        save_json(manifest, dict(config=cfg, split_sha256=checksums, feature_sources=sources))
    return features, manifest, cfg["classes"]
