"""Cache the public frozen CLIP image and CuPL text features for Tables 22 and 23."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .assets import CLIP_WEIGHTS, prepare
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, fingerprint, run_lock, save_json, save_tensor, status
from .features import benchmark, names_and_labels, text_examples, verify_splits
from engine.clip import clip
from engine.datasets.utils import DatasetWrapper
from engine.transforms.default import build_transform


def load(dataset, encoder, device, batch=32):
    filename, digest = CLIP_WEIGHTS[encoder]
    prepare(encoder)
    bench = benchmark(dataset)
    verify_splits(bench)
    descriptor = VISION / "descriptions" / "cupl" / f"descriptors_{dataset}.json"
    splits = {part: names_and_labels(getattr(bench, part)) for part in ("train", "val", "test")}
    config = dict(dataset=dataset, encoder=encoder, checkpoint=digest, splits=fingerprint(splits),
                  descriptors=file_hash(descriptor), classes=bench.lab2cname, transform="crop",
                  dtype="float32", batch=batch, environment=environment(device),
                  implementation=file_hash(Path(__file__)))
    directory = OUT / "aligned" / "features" / dataset / encoder / fingerprint(config)
    with run_lock(directory):
        model = None
        values, checksums = {}, {}
        for part in ("train", "val", "test", "text"):
            path = directory / (part + ".pt")
            marker = path.with_suffix(".json")
            if path.is_file() and marker.is_file():
                if json.loads(marker.read_text())["sha256"] != file_hash(path):
                    raise ValueError(f"Feature checksum mismatch in {path}")
                data = torch.load(path, map_location="cpu", weights_only=True)
            else:
                if model is None:
                    model, _ = clip.load(str(DOWNLOADS / filename), device="cpu", jit=False)
                    model.float().eval().requires_grad_(False).to(device)
                if part == "text":
                    prompts, labels, missing = text_examples(bench, dataset)
                    encoded = []
                    for offset in range(0, len(prompts), batch):
                        tokens = clip.tokenize(prompts[offset:offset+batch], truncate=True).to(device)
                        encoded.append(model.encode_text(tokens).cpu())
                    truncated = sum(len(clip._tokenizer.encode(p)) + 2 > 77 for p in prompts)
                    data = dict(x=torch.cat(encoded), y=torch.tensor(labels),
                                missing_classes=missing, truncated=truncated)
                else:
                    loader = DataLoader(DatasetWrapper(getattr(bench, part), build_transform("crop")),
                                        batch_size=batch, shuffle=False, num_workers=3,
                                        pin_memory=device.type == "cuda")
                    vectors = [model.encode_image(row["img"].to(device, non_blocking=True)).cpu() for row in loader]
                    data = dict(x=torch.cat(vectors), y=torch.tensor([y for _, y in splits[part]]),
                                paths=[p for p, _ in splits[part]])
                if len(data["y"]) != len(data["x"]) or not torch.isfinite(data["x"]).all():
                    raise ValueError(f"Invalid {dataset} {encoder} {part} feature rows")
                save_tensor(path, data)
                save_json(marker, dict(sha256=file_hash(path), rows=len(data["y"])))
                status(f"{dataset} {encoder} {part} features: {tuple(data['x'].shape)}")
            values[part] = data
            checksums[part] = file_hash(path)
        metadata = dict(config=config, sha256=checksums, directory=str(directory.relative_to(OUT)))
        save_json(directory / "manifest.json", metadata)
    text_features = values.pop("text")
    return values, text_features, metadata
