"""Extract the paper's frozen, pooled image and language embeddings."""
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .assets import MODELS, model_path
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status

sys.path.insert(0, str(VISION))
from engine.datasets import dataset_classes
from engine.datasets.utils import DatasetWrapper
from engine.descriptors.default import DESCRIPTOR_DICT
from engine.descriptors.gpt3_descriptors import load_gpt_descriptions
from engine.transforms.default import build_transform


def benchmark(name):
    return dataset_classes[name](str(VISION / "data"))


def names_and_labels(rows):
    base = VISION / "data"
    return [(str(Path(row["impath"]).relative_to(base)), row["label"]) for row in rows]


def verify_splits(bench):
    seen = set()
    for split in (bench.train, bench.val, bench.test):
        paths = {r["impath"] for r in split}
        if len(paths) != len(split) or seen & paths:
            raise ValueError("Repeated sample across published data partitions")
        seen.update(paths)


@torch.inference_mode()
def extract_images(bench, device, batch):
    from timm import create_model
    model = create_model(MODELS["image"][0].split("/")[1], pretrained=True, img_size=224,
                         pretrained_cfg_overlay={"file": str(model_path("image") / "model.safetensors")})
    model.requires_grad_(False).eval().to(device)
    out = {}
    for part in ("train", "val", "test"):
        rows = getattr(bench, part)
        loader = DataLoader(DatasetWrapper(rows, build_transform("crop")), batch_size=batch,
                            shuffle=False, num_workers=4, pin_memory=device.type == "cuda")
        features, labels = [], []
        for data in loader:
            z = model(data["img"].to(device, non_blocking=True))
            features.append(z.float().cpu())
            labels.append(data["label"])
        out[part] = dict(x=torch.cat(features), y=torch.cat(labels), paths=[p for p, _ in names_and_labels(rows)])
        status(f"Image features {part}: {tuple(out[part]['x'].shape)}")
    return out


@torch.inference_mode()
def extract_text(bench, name, device, batch):
    from transformers import LlamaModel, LlamaTokenizer
    path = model_path("text")
    tokenizer = LlamaTokenizer.from_pretrained(str(path), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    # LlamaModel returns the very same final hidden state used by the released
    # causal-LM wrapper, without computing vocabulary logits or storing every layer.
    model = LlamaModel.from_pretrained(str(path), local_files_only=True, dtype=torch.float32)
    model.requires_grad_(False).eval().to(device)
    source = VISION / "descriptions" / "cupl" / f"descriptors_{name}.json"
    descriptions, _ = load_gpt_descriptions(dict(DESCRIPTOR_DICT["gpt3_cupl"], fname=str(source), dsname=name))
    descriptors = {k.replace(" ", "_").lower(): v for k, v in descriptions.items()}
    texts, labels = [], []
    for label, classname in sorted(bench.lab2cname.items()):
        key = classname.replace(" ", "_").lower()
        if key not in descriptors or not all(descriptors[key]):
            raise ValueError(f"Missing CuPL descriptions for {name}/{classname}")
        texts.extend(descriptors[key])
        labels.extend([label] * len(descriptors[key]))
    features = []
    for i in range(0, len(texts), batch):
        tokens = tokenizer(texts[i:i+batch], padding=True, truncation=True, max_length=model.config.max_position_embeddings,
                           return_tensors="pt").to(device)
        hidden = model(**tokens, use_cache=False).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        features.append(((hidden * mask).sum(1) / mask.sum(1)).float().cpu())
    out = dict(x=torch.cat(features), y=torch.tensor(labels))
    status(f"Text features: {tuple(out['x'].shape)}")
    return out


def prepare_features(name, device_name, batch=32, kinds=("image", "text")):
    device = resolve_device(device_name)
    bench = benchmark(name)
    verify_splits(bench)
    directory = OUT / "features" / name
    for kind in kinds:
        source = VISION / "descriptions" / "cupl" / f"descriptors_{name}.json"
        data_id = (fingerprint([names_and_labels(getattr(bench, p)) for p in ("train", "val", "test")])
                   if kind == "image" else file_hash(source))
        config = dict(dataset=name, modality=kind, model=MODELS[kind], data=data_id, dtype="float32",
                      classes=bench.lab2cname, implementation=file_hash(Path(__file__)),
                      environment=environment(device))
        index = directory / f"{kind}.json"
        with run_lock(directory / kind):
            path = directory / f"{kind}-{fingerprint(config)}.pt"
            if not path.exists():
                t = time.perf_counter()
                if kind == "image":
                    data = extract_images(bench, device, batch)
                    tensors = [part["x"] for part in data.values()]
                else:
                    data = extract_text(bench, name, device, min(batch, 16))
                    tensors = [data["x"]]
                if not all(torch.isfinite(x).all().item() for x in tensors):
                    raise ValueError("Non-finite frozen features")
                save_tensor(path, data)
                save_json(path.with_suffix(".json"), dict(config=config, seconds=time.perf_counter()-t, sha256=file_hash(path)))
            save_json(index, dict(cache=path.name, **json.loads(path.with_suffix(".json").read_text())))


def load_features(name, kind):
    directory = OUT / "features" / name
    meta = json.loads((directory / f"{kind}.json").read_text())
    path = directory / meta["cache"]
    if file_hash(path) != meta["sha256"]:
        raise ValueError(f"Feature checksum mismatch in {path}")
    return torch.load(path, weights_only=True, map_location="cpu"), meta
