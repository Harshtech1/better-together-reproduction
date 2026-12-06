"""Persist the native image encoder's batches so a restart can continue large shift archives."""
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import torch
from PIL import Image

from . import shift_assets, shift_features
from .common import VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import build_transform
from .report import write_csv


def image_batch_encoder(encoder, weights, device, workers):
    transform = build_transform("crop")
    model = None

    def decode(record):
        with Image.open(io.BytesIO(record[2])) as pic:
            return transform(pic.convert("RGB"))

    def encode(block):
        nonlocal model
        if model is None:
            model = shift_features.image_encoder(encoder, weights, device)
        batch = torch.stack(list(workers.map(decode, block)))
        return model(batch.to(device)).float().cpu()

    return encode


def encode_blocks(iterator, folder, batch_size, width, encode):
    records, vectors = [], []
    restored, fresh = 0, 0
    while group := list(islice(iterator, 8 * batch_size)):
        start = len(records)
        rows = [dict(path=path, imagenet_class=c, sha256=hashlib.sha256(data).hexdigest()) for path, c, data in group]
        identity = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        vector_file = folder / f"{start:06d}.pt"
        receipt = vector_file.with_suffix(".json")
        previous = json.loads(receipt.read_text()) if receipt.is_file() else {}
        if (previous.get("input_sha256") == identity and vector_file.is_file()
                and file_hash(vector_file) == previous["features_sha256"]):
            x = torch.load(vector_file, map_location="cpu", mmap=True, weights_only=True)
            restored += len(rows)
        else:
            x = torch.cat([encode(group[i:i+batch_size]) for i in range(0, len(group), batch_size)])
            if x.dtype != torch.float32 or x.shape != (len(rows), width) or not x.isfinite().all():
                raise ValueError("A shift encoder returned invalid features")
            save_tensor(vector_file, x)
            save_json(receipt, dict(start=start, count=len(rows), input_sha256=identity, features_sha256=file_hash(vector_file)))
            fresh += len(rows)
        if x.dtype != torch.float32 or x.shape != (len(rows), width):
            raise ValueError("A shift checkpoint has the wrong type or dimensions")
        records.extend(rows)
        vectors.append(x)
        save_json(folder / "progress.json", dict(processed=len(records), reused=restored, encoded=fresh, last_block=start))
        if start == 0 or len(vectors) % 6 == 0:
            status(f"{folder.parents[1].parent.name} {folder.parents[1].name}: {len(records):,} images checkpointed, {restored:,} reused")
    return records, vectors, restored


@torch.inference_mode()
def extract(domain, encoder, device_name, batch_size=48, fetch=False):
    if batch_size < 1:
        raise ValueError("The image batch must contain at least one sample")
    device = resolve_device(device_name)
    archive = shift_assets.archive(domain, fetch)
    synsets, split_hash = shift_features.synset_labels()
    weights, weight_hash = shift_features.weight_artifact(encoder)
    _, expected_rows, expected_classes, archive_hash, url = shift_assets.SOURCES[domain]
    # The canonical numerical spec is shared with the original extractor. The separate
    # execution receipt identifies this block writer and its archive-order verification.
    spec = dict(domain=domain, encoder=encoder, source_url=url, archive_sha256=archive_hash, weights_sha256=weight_hash,
                roster_sha256=split_hash, transform_sha256=file_hash(VISION / "engine/transforms/default.py"),
                implementation_sha256=file_hash(Path(shift_features.__file__)), runtime=environment(device), batch_size=batch_size)
    folder = shift_features.DEST / "features" / domain / encoder
    execution = dict(writer_sha256=file_hash(Path(__file__)), batch_size=batch_size, batches_per_checkpoint=8)
    chunk = folder / "chunks" / fingerprint(dict(spec=spec, writer=execution))
    with run_lock(folder):
        marker = folder / "summary.json"
        if marker.is_file():
            prior = json.loads(marker.read_text())
            if prior["spec"] == spec and all((folder / p).is_file() and file_hash(folder / p) == h for p, h in prior["files"].items()):
                return
        with ThreadPoolExecutor(max_workers=3) as workers:
            encode = image_batch_encoder(encoder, weights, device, workers)
            records, blocks, reused = encode_blocks(shift_features.images(archive, domain, synsets), chunk, batch_size,
                                                     shift_features.DIMENSIONS[encoder], encode)
        order = sorted(range(len(records)), key=lambda i: records[i]["path"])
        records = [records[i] for i in order]
        counts = Counter(r["imagenet_class"] for r in records)
        x = torch.cat(blocks)[order]
        if (len(records) != expected_rows or len({r["path"] for r in records}) != expected_rows or len(counts) != expected_classes
                or not set(counts).issubset(range(1000)) or x.shape != (expected_rows, shift_features.DIMENSIONS[encoder])
                or not x.isfinite().all() or (domain == "imagenetv2" and set(counts.values()) != {10})):
            raise ValueError("The reconstructed feature bank disagrees with its source archive")
        save_tensor(folder / "features.pt", dict(x=x, y=torch.tensor([r["imagenet_class"] for r in records])))
        write_csv(folder / "images.csv", records, ["path", "imagenet_class", "sha256"])
        execution.update(reused_images=reused, checkpoints=str(chunk.relative_to(folder)), progress_sha256=file_hash(chunk / "progress.json"))
        save_json(marker, dict(spec=spec, execution=execution, images=expected_rows, classes=len(counts), counts=counts,
                               unique_image_bytes=len({r["sha256"] for r in records}),
                               files={p:file_hash(folder / p) for p in ("features.pt", "images.csv")}))
        status(f"{domain} {encoder}: verified {expected_rows:,} images, {reused:,} restored from durable batches")


def study():
    from .report import report
    from .shift_evaluation import run
    torch.set_num_threads(2)
    for encoder in ("clip_vit_b16", "clip_rn50"):
        for domain in ("imagenetv2", "imagenet_a", "imagenet_r", "imagenet_sketch"):
            extract(domain, encoder, "cuda", fetch=True)
            run(domain, encoder, (1, 2, 4, 8, 16), ("pilot", "paper"), "cpu")
            report()
