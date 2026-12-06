"""Re-encode real ImageNetV2 images and compare checkpointed feature coordinates with the original GB10 run."""
import csv
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import torch

from . import shift_assets, shift_checkpoints, shift_features
from .common import environment, file_hash, resolve_device, run_lock, save_json, status
from .report import write_csv


@torch.inference_mode()
def run(encoders, device_name):
    device = resolve_device(device_name)
    torch.set_num_threads(2)
    domain = "imagenetv2"
    archive = shift_assets.archive(domain)
    synsets, _ = shift_features.synset_labels()
    for encoder in encoders:
        base = shift_features.DEST / "features" / domain / encoder
        reference = json.loads((base / "summary.json").read_text())
        if any(file_hash(base / p) != h for p, h in reference["files"].items()):
            raise ValueError("The native reference feature bank differs from its receipt")
        record = base / "checkpoint-audit"
        with run_lock(record):
            weights, digest = shift_features.weight_artifact(encoder)
            if (reference["spec"]["runtime"] != environment(device) or reference["spec"]["weights_sha256"] != digest
                    or reference["spec"]["implementation_sha256"] != file_hash(Path(shift_features.__file__))):
                raise ValueError("The native comparison needs the same original encoder, weights and device")
            batch = reference["spec"]["batch_size"]
            samples = list(islice(shift_features.images(archive, domain, synsets), 2*batch))
            width = shift_features.DIMENSIONS[encoder]
            with tempfile.TemporaryDirectory(dir=record) as tmp, ThreadPoolExecutor(max_workers=3) as workers:
                folder = Path(tmp) / "live/chunks/reference"
                encode = shift_checkpoints.image_batch_encoder(encoder, weights, device, workers)
                r, blocks, old = shift_checkpoints.encode_blocks(iter(samples), folder, batch, width, encode)
                def unexpected(_):
                    raise ValueError("A verified image block was encoded again")
                r2, restored, reused = shift_checkpoints.encode_blocks(iter(samples), folder, batch, width, unexpected)
                x = torch.cat(blocks)
                if old or reused != len(samples) or r != r2 or not torch.equal(x, torch.cat(restored)):
                    raise ValueError("A saved image block changed across the simulated restart")
                block_sha = file_hash(folder / "000000.pt")
            with (base / "images.csv").open(newline="") as stream:
                indexed = {row["path"]:(i, row) for i,row in enumerate(csv.DictReader(stream))}
            native = torch.load(base / "features.pt", weights_only=True, map_location="cpu", mmap=True)
            measured = []
            for i, row in enumerate(r):
                idx, original = indexed[row["path"]]
                if original["sha256"] != row["sha256"] or int(native["y"][idx]) != row["imagenet_class"]:
                    raise ValueError("A real comparison image or its class changed")
                diff = (native["x"][idx]-x[i]).abs()
                measured.append(dict(**row, coordinates=width, exact_coordinates=int((diff == 0).sum()),
                                     max_abs_difference=float(diff.max())))
            maximum = max(item["max_abs_difference"] for item in measured)
            if maximum > 2e-5:
                raise ValueError(f"The checkpointed native encoder changed a feature coordinate by {maximum}")
            write_csv(record / "per-image.csv", measured, list(measured[0]))
            same = sum(row["exact_coordinates"] for row in measured)
            save_json(record / "summary.json", dict(encoder=encoder, images=len(samples), restored_without_inference=reused,
                      exact_coordinates=same, coordinates=len(samples)*width, max_abs_difference=maximum, block_sha256=block_sha,
                      reference_sha256=file_hash(base / "summary.json"), writer_sha256=file_hash(Path(shift_checkpoints.__file__)),
                      audit_sha256=file_hash(Path(__file__)), measurements_sha256=file_hash(record / "per-image.csv")))
            status(f"{encoder}: {same:,}/{len(samples)*width:,} feature coordinates match the original GB10 run; "
                   f"all {reused} images restored without another model forward")
