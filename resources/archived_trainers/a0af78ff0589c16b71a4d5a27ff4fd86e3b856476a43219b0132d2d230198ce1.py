"""Cache complete DINOv2 patch sequences and unpadded OpenLLaMA token sequences for Table 1."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from timm import create_model

from . import llama_stream
from .assets import MODELS, SSL_IMAGE, model_path
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, fingerprint, run_lock, save_json, save_tensor, status
from .features import benchmark, names_and_labels, text_examples, verify_splits
from engine.datasets.utils import DatasetWrapper
from engine.transforms.default import build_transform


@torch.inference_mode()
def image_tokens(model, rows, part, directory, device):
    path = directory / f"{part}.npy"
    partial = directory / f"{part}.part.npy"
    progress = directory / f"{part}-progress.json"
    expected_shape = (len(rows), 257, 768)
    if not path.exists():
        start = json.loads(progress.read_text())["next_row"] if partial.exists() and progress.exists() else 0
        array = np.lib.format.open_memmap(partial, mode="r+" if start else "w+", dtype="float32", shape=expected_shape)
        if array.shape != expected_shape or not 0 <= start <= len(rows):
            raise ValueError(f"Invalid {part} patch cache")
        dataset = DatasetWrapper(rows, build_transform("crop"))
        loader = DataLoader(Subset(dataset, range(start, len(rows))), batch_size=16,
                            num_workers=2, shuffle=False, pin_memory=device.type == "cuda")
        for i, batch in enumerate(loader):
            tokens = model.forward_features(batch["img"].to(device)).float().cpu()
            if tuple(tokens.shape[1:]) != expected_shape[1:] or not torch.isfinite(tokens).all():
                raise ValueError(f"Invalid image patch sequence in {part} at {start}")
            end = start + len(tokens)
            array[start:end] = tokens.numpy()
            start = end
            if (i + 1) % 16 == 0 or start == len(rows):
                array.flush()
                save_json(progress, {"next_row": start})
        del array
        partial.replace(path)
    info = directory / f"{part}.json"
    if not info.exists():
        save_json(info, dict(sha256=file_hash(path), shape=expected_shape, dtype="float32"))
    if file_hash(path) != json.loads(info.read_text())["sha256"]:
        raise ValueError(f"Patch cache checksum mismatch in {path}")
    return torch.from_numpy(np.load(path, mmap_mode="c"))


def load(name, device):
    repo, revision = SSL_IMAGE
    bench = benchmark(name)
    verify_splits(bench)
    source = VISION / "descriptions" / "cupl" / f"descriptors_{name}.json"
    split_paths = [names_and_labels(getattr(bench, part)) for part in ("train", "val", "test")]
    config = dict(dataset=name, splits=fingerprint(split_paths), descriptions=file_hash(source),
                  image=SSL_IMAGE, text=MODELS["text"], environment=environment(device),
                  implementation=file_hash(Path(__file__)), decoder=file_hash(Path(llama_stream.__file__)))
    directory = OUT / "ssl" / "tokens" / fingerprint(config)
    with run_lock(directory):
        model = None
        if any(not (directory / f"{p}.npy").exists() for p in ("train", "val", "test")):
            weights = DOWNLOADS / "huggingface" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / "model.safetensors"
            model = create_model(repo.split("/")[1], pretrained=True, img_size=224,
                                 pretrained_cfg_overlay={"file": str(weights)}).eval().requires_grad_(False).to(device)
        images, labels = [], []
        for part in ("train", "val", "test"):
            rows = getattr(bench, part)
            images.append(image_tokens(model, rows, part, directory, device))
            labels.append(np.asarray([r["label"] for r in rows]))
            status(f"{name} {part} DINOv2-B/14 tokens {list(images[-1].shape)}")
        del model
        path = directory / "text.pt"
        if not path.exists():
            texts, _, missing = text_examples(bench, name)
            tokens = llama_stream.embeddings(model_path("text"), texts, device, 16, return_tokens=True)
            if not all(t.ndim == 2 and len(t) >= 2 and torch.isfinite(t).all() for t in tokens):
                raise ValueError("Invalid OpenLLaMA token sequence")
            save_tensor(path, tokens)
            save_json(directory / "text.json", dict(count=len(tokens), missing=missing, sha256=file_hash(path)))
        if not (directory / "text.json").exists():
            # A process may have exited after writing the tensor file.
            recovered = torch.load(path, weights_only=True, mmap=True)
            prompts, _, missing = text_examples(bench, name)
            if len(recovered) != len(prompts):
                raise ValueError("Incomplete OpenLLaMA token cache")
            save_json(directory / "text.json", dict(count=len(prompts), missing=missing, sha256=file_hash(path)))
        if file_hash(path) != json.loads((directory / "text.json").read_text())["sha256"]:
            raise ValueError("Text token cache checksum mismatch")
        save_json(directory / "source.json", config)
        save_json(directory / "splits.json", dict(zip(("train", "val", "test"), split_paths)))
        return images, labels, torch.load(path, weights_only=True, mmap=True), directory.name
