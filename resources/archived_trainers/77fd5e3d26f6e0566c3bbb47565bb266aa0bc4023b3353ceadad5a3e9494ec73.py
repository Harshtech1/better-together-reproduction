"""Prepare named DINOv2-S/14 photo splits for the unaligned ImageNet-ESC comparisons."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import bert_vision_data, shift_features, shift_support
from .audio import class_maps
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, resolve_device, run_lock, save_json, save_tensor
from .features import build_transform
from .report import write_csv


BASE = OUT / "imagenet-esc/unaligned-dino"
SHOTS = (1, 2, 4)
FOLDS = range(1, 6)


def supplemental_splits(rows, classes):
    support, matched = defaultdict(list), defaultdict(list)
    for row in rows:
        destination = matched if row["source"] == "matched" else support
        destination[row["class"]].append(row["id"])
    splits = {}
    for shots in SHOTS:
        for fold in FOLDS:
            parts = {"train": [], "val": [], "test": []}
            for c in sorted(classes):
                ordered = sorted(matched[c], key=lambda key: hashlib.sha256(("esc-source/" + key).encode()).digest())
                required = max(0, 2 * shots - len(support[c]))
                if required >= len(ordered):
                    raise ValueError(f"Class {c} lacks separate photographs for {shots}-shot training, validation and testing")
                # Only a shortage in this class can move a matched-frequency photo into the source pool.
                # The reserve is fixed across folds so every model is evaluated on the same images.
                rng = np.random.default_rng(np.random.SeedSequence([251008492, fold, c]))
                first = rng.permutation(sorted(support[c])).tolist()
                reserve = rng.permutation(ordered[:required]).tolist()
                pool = first + reserve
                parts["train"].extend(pool[:shots])
                parts["val"].extend(pool[shots:2 * shots])
                parts["test"].extend(sorted(ordered[required:]))
            splits[f"{shots}/{fold}"] = parts
    return splits


def original_rows(root, classes):
    root = Path(root).resolve()
    images, splits, sources = {}, {}, {}

    def image(key, label, role):
        path = root / key
        if not path.is_file():
            raise FileNotFoundError(f"The published ImageNet-ESC comparison requires {path}")
        if key not in images:
            images[key] = dict(id=key, path=key, **{"class": label}, source=role, group=key, sha256=file_hash(path))
        if (images[key]["class"], images[key]["source"]) != (label, role):
            raise ValueError("One original ImageNet photo has conflicting labels or partitions")
        return key

    index = DOWNLOADS / "split_ImageNet.json"
    sources["official_test"] = file_hash(index)
    if sources["official_test"] != "accbb6dbe68d6bf347ff55e9bd82423b6a491854b85d7a2b7124ea246dc23404":
        raise ValueError("The public ImageNet split differs from the verified original roster")
    test = [image(key, c, "original_test") for key, c, _ in json.loads(index.read_text())["test"] if c in classes]
    if Counter(images[key]["class"] for key in test) != Counter({c: 50 for c in classes}):
        raise ValueError("Original ImageNet evaluation requires 50 named photos in every selected class")
    for shots in SHOTS:
        for fold in FOLDS:
            name = f"{shots}/{fold}"
            source = VISION / f"indices/imagenet/shot_{shots}-seed_{fold}.json"
            original = json.loads(source.read_text())
            sources[name] = file_hash(source)
            splits[name] = dict(test=test)
            for part in ("train", "val"):
                splits[name][part] = [image(Path(r["impath"]).relative_to("data/imagenet/images").as_posix(),
                                            r["label"], "original_" + part)
                                      for r in original[part]["data"] if r["label"] in classes]
    return list(images.values()), splits, dict(root=str(root), indices=sources)


def supplemental_rows(classes):
    base = bert_vision_data.BASE / "supplemental/inputs"
    inputs = json.loads((base / "summary.json").read_text())
    support = shift_support.DEST / "supplemental"
    marker = json.loads((support / "summary.json").read_text())
    if (file_hash(base / "images.csv") != inputs["roster_sha256"]
            or file_hash(support / "pool.csv") != marker["files"]["pool.csv"]
            or inputs["inputs"]["source_pool"] != marker["files"]["pool.csv"]):
        raise ValueError("Different source photos or ImageNetV2 record identities")
    authority = shift_support.metadata(False)
    groups = shift_support.components(authority["metadata/near_duplicates.json"])
    split = shift_features.DEST / "features/imagenetv2/dinov2_small"
    target = json.loads((split / "summary.json").read_text())
    if any(file_hash(split / p) != h for p, h in target["files"].items()):
        raise ValueError("The original matched-frequency DINOv2 exports changed")
    with (split / "images.csv").open() as fh:
        matches = {r["path"]: (i, r) for i, r in enumerate(csv.DictReader(fh))}
    rows, rgb = [], {}
    with (base / "images.csv").open() as fh:
        for r in csv.DictReader(fh):
            c = int(r["label"])
            if c not in classes:
                continue
            source = "matched" if r["split"] == "test" else "supplemental"
            row = dict(id=r["id"], path=r["path"], **{"class": c}, source=source,
                       group=groups.get(r["id"], r["id"]), sha256=r["sha256"])
            if source == "matched":
                _, ref = matches[r["path"]]
                if (int(ref["imagenet_class"]), ref["sha256"]) != (c, r["sha256"]):
                    raise ValueError("The RGB and DINOv2 target photographs disagree")
            else:
                rgb[r["id"]] = r
            rows.append(row)
    evidence = dict(rgb_manifest=file_hash(base / "summary.json"), source_pool=marker["files"]["pool.csv"],
                    target_manifest=file_hash(split / "summary.json"), groups=shift_support.DIGESTS["metadata/near_duplicates.json"])
    return rows, supplemental_splits(rows, classes), evidence, (base, inputs, rgb, split, matches)


def verify_splits(rows, splits, classes):
    by_name = {r["id"]: r for r in rows}
    if len(rows) != len(by_name) or set(splits) != {f"{k}/{f}" for k in SHOTS for f in FOLDS}:
        raise ValueError("Incomplete image bank or duplicate image identifier")
    for name, parts in splits.items():
        shots = int(name.split("/")[0])
        by_part = {p: [by_name[key] for key in parts[p]] for p in ("train", "val", "test")}
        for p in ("train", "val"):
            if Counter(r["class"] for r in by_part[p]) != Counter({c: shots for c in classes}):
                raise ValueError(f"{name} has an incorrect image budget in {p}")
        if set(r["class"] for r in by_part["test"]) != set(classes):
            raise ValueError("The image test must retain every ESC class")
        for field in ("id", "sha256", "group"):
            keys = {p: {r[field] for r in values} for p, values in by_part.items()}
            if (keys["train"] & keys["val"] or keys["train"] & keys["test"] or keys["val"] & keys["test"]):
                raise ValueError(f"An image {field} overlaps training, validation or test in {name}")


@torch.inference_mode()
def prepare(source, image_root, device_name):
    classes = set(class_maps()[27])
    dest = BASE / source / "inputs"
    with run_lock(dest):
        if source == "imagenet":
            if not image_root:
                raise ValueError("Supply the local ImageNet directory containing the original train and val images")
            rows, splits, evidence = original_rows(image_root, classes)
        else:
            rows, splits, evidence, supplemental = supplemental_rows(classes)
        verify_splits(rows, splits, classes)
        rows.sort(key=lambda r: r["id"])
        weights, sha = shift_features.weight_artifact("dinov2_small")
        device = resolve_device(device_name)
        spec = dict(source=source, inputs=evidence, weights_sha256=sha, runtime=environment(device),
                    implementation=file_hash(Path(__file__)), transform=file_hash(VISION / "engine/transforms/default.py"))
        marker = dest / "summary.json"
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["spec"] == spec and all(file_hash(dest / p) == h for p, h in old["files"].items()):
                return
        model = shift_features.image_encoder("dinov2_small", weights, device)
        transform = build_transform("crop")
        vectors = {}
        if source == "supplemental":
            base, inputs, rgb, split, matches = supplemental
            target = json.loads((split / "summary.json").read_text())["spec"]
            if target["weights_sha256"] != sha or target["transform_sha256"] != spec["transform"]:
                raise ValueError("The two public image collections need the same DINOv2 weights and preprocessing")
            matched = torch.load(split / "features.pt", map_location="cpu", weights_only=True, mmap=True)
            for r in rows:
                if r["source"] == "matched":
                    i = matches[r["path"]][0]
                    if matched["y"][i].item() != r["class"]:
                        raise ValueError("Incorrect matched-frequency image feature label")
                    vectors[r["id"]] = matched["x"][i]
            keys = sorted(rgb)
            pictures = bert_vision_data.Images(base, inputs, [rgb[key] for key in keys], transform)
            read = lambda i: pictures[i][0]
        else:
            keys = [r["id"] for r in rows]
            def read(i):
                with Image.open(Path(image_root) / keys[i]) as photo:
                    return transform(photo.convert("RGB"))
        for i in range(0, len(keys), 32):
            batch = torch.stack([read(j) for j in range(i, min(i + 32, len(keys)))])
            features = model(batch.to(device)).float().cpu()
            vectors.update(zip(keys[i:i+len(features)], features, strict=True))
        x = torch.stack([vectors[r["id"]] for r in rows])
        if x.shape != (len(rows), 384) or not torch.isfinite(x).all():
            raise ValueError("Invalid DINOv2-S/14 image features")
        save_tensor(dest / "features.pt", dict(x=x, y=torch.tensor([r["class"] for r in rows]), ids=[r["id"] for r in rows]))
        write_csv(dest / "images.csv", rows, list(rows[0]))
        save_json(dest / "splits.json", splits)
        save_json(marker, dict(spec=spec, photos=len(rows), class_ids=sorted(classes),
                               files={p: file_hash(dest / p) for p in ("features.pt", "images.csv", "splits.json")}))
        print(f"Prepared {len(rows)} DINOv2 photos in all 27 ESC classes for 15 support and validation splits", flush=True)
