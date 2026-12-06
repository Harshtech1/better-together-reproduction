"""Prepare higher-shot DINOv2 support and held-out targets from the three ImageNetV2 releases."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import bert_vision_data, shift_features, shift_support
from .common import VISION, environment, file_hash, resolve_device, run_lock, save_json, save_tensor, status
from .features import build_transform
from .report import write_csv


DEST = shift_support.DEST / "supplemental-budgets"
PROTOCOL = Path(__file__).with_name("shift_budget_protocol.json")
SHOTS = (2, 4, 8)
SEEDS = (1, 2, 3)
FULL_DOMAINS = ("imagenet_a", "imagenet_r", "imagenet_sketch")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def target_name(shots):
    return f"imagenetv2_disjoint_{shots}shot"


def allocate(independent, matched, eligible):
    classes = sorted(independent)
    if set(classes) != set(matched):
        raise ValueError("Source and matched-frequency classes differ")
    splits, tests, receipts = {}, {}, []
    for k in SHOTS:
        training = {s: [] for s in SEEDS}
        validation = {s: [] for s in SEEDS}
        heldout = []
        for c in classes:
            pool = sorted(independent[c])
            target = sorted(matched[c])
            candidates = sorted((x for x in target if x in eligible),
                                key=lambda x: hashlib.sha256(("shift-budget-v1/" + x).encode()).digest())
            capacity = len(pool) + min(len(candidates), len(target) - 1)
            val = min(k, 4, capacity - k)
            if val < 1:
                raise ValueError(f"Cannot fit and validate {k} distinct photos in class {c} with a held-out target")
            reserve = candidates[:max(0, k + val - len(pool))]
            remaining = sorted(set(target) - set(reserve))
            heldout.extend(remaining)
            for seed in SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence([251008492, seed, c]))
                order = rng.permutation(pool).tolist() + rng.permutation(reserve).tolist()
                training[seed].extend(order[:k])
                validation[seed].extend(order[k:k+val])
            matched_train = max(0, k - len(pool))
            receipts.append(dict(shots=k, imagenet_class=c, independent_available=len(pool), matched_available=len(target),
                                 eligible_matched=len(candidates), train=k, validation=val, matched_train=matched_train,
                                 matched_validation=len(reserve)-matched_train, matched_test=len(remaining),
                                 maximum_train_with_one_validation=capacity-1,
                                 feasible_sixteen_with_four_validation=capacity >= 20))
        for seed in SEEDS:
            splits[f"{k}/{seed}/train"] = training[seed]
            splits[f"{k}/{seed}/val"] = validation[seed]
        tests[str(k)] = heldout
    return splits, tests, receipts


def make_plan():
    rgb = bert_vision_data.BASE / "supplemental/inputs"
    original = shift_support.DEST / "supplemental"
    source = json.loads((original / "summary.json").read_text())
    rgb_meta = json.loads((rgb / "summary.json").read_text())
    if (file_hash(rgb / "images.csv") != rgb_meta["roster_sha256"] or
            file_hash(original / "pool.csv") != source["files"]["pool.csv"] or
            rgb_meta["inputs"]["source_pool"] != source["files"]["pool.csv"]):
        raise ValueError("The expanded support disagrees with the independently audited RGB roster")
    external_sha, external_sources = set(), {}
    for domain in FULL_DOMAINS:
        folder = shift_features.DEST / "features" / domain / "dinov2_small"
        meta = json.loads((folder / "summary.json").read_text())
        if file_hash(folder / "images.csv") != meta["files"]["images.csv"]:
            raise ValueError("An external domain roster changed")
        external_sha.update(r["sha256"] for r in rows(folder / "images.csv"))
        external_sources[domain] = meta["files"]["images.csv"]
    auth = shift_support.metadata(False)
    groups = shift_support.components(auth["metadata/near_duplicates.json"])
    blocked = set(auth["metadata/candidate_blacklist.json"])
    items = {r["id"]: r for r in rows(rgb / "images.csv")}
    independent, matched = defaultdict(list), defaultdict(list)
    for key, r in items.items():
        (matched if r["split"] == "test" else independent)[int(r["label"])].append(key)
    if len(items) != 20666 or set(matched) != set(range(1000)) or any(len(v) != 10 for v in matched.values()):
        raise ValueError("Expected 10,666 independent photos and all 10,000 matched-frequency photos")
    group = {key: groups.get(key, key) for key in items}
    matched_ids = set().union(*matched.values())
    repeated = Counter(group[key] for key in matched_ids)
    payloads = Counter(items[key]["sha256"] for key in items)
    eligible = {key for key in matched_ids if key not in blocked and repeated[group[key]] == 1 and
                payloads[items[key]["sha256"]] == 1 and items[key]["sha256"] not in external_sha}
    splits, tests, by_class = allocate(independent, matched, eligible)
    for k in SHOTS:
        for seed in SEEDS:
            parts = [splits[f"{k}/{seed}/train"], splits[f"{k}/{seed}/val"], tests[str(k)]]
            if Counter(int(items[i]["label"]) for i in parts[0]) != Counter({c: k for c in range(1000)}):
                raise ValueError("A training split lost a class or reused an image")
            if any(items[i]["sha256"] in external_sha for keys in parts[:2] for i in keys):
                raise ValueError("A training or validation photo also occurs in a full external target")
            for field in (group, {i: r["sha256"] for i, r in items.items()}):
                tr, va, te = ({field[i] for i in keys} for keys in parts)
                if len(tr) != len(parts[0]) or len(va) != len(parts[1]) or tr & va or tr & te or va & te:
                    raise ValueError("The image split repeats a training, validation or held-out photograph")
    evidence = dict(protocol=file_hash(PROTOCOL), rgb=rgb_meta["roster_sha256"], independent=source["files"]["pool.csv"],
                    author_metadata=shift_support.DIGESTS, external_rosters=external_sources)
    path = DEST / "plan"
    with run_lock(path):
        save_json(path / "splits.json", splits)
        save_json(path / "test-ids.json", tests)
        write_csv(path / "per-class.csv", by_class, list(by_class[0]))
        summary = []
        for k in SHOTS:
            group_rows = [r for r in by_class if r["shots"] == k]
            summary.append(dict(shots=k, classes=len(group_rows), **{q: sum(r[q] for r in group_rows) for q in
                                ("train", "validation", "matched_train", "matched_validation", "matched_test")},
                                short_validation_classes=sum(r["validation"] < min(k, 4) for r in group_rows)))
        save_json(path / "summary.json", dict(source=evidence, implementation=file_hash(Path(__file__)), budgets=summary,
                  classes_with_full_sixteen_shot_budget=sum(r["feasible_sixteen_with_four_validation"] for r in group_rows),
                  classes_with_sixteen_and_one_validation=sum(r["maximum_train_with_one_validation"] >= 16 for r in group_rows),
                  files={p: file_hash(path / p) for p in ("splits.json", "test-ids.json", "per-class.csv")}))
    return items, rgb_meta, splits, tests


@torch.inference_mode()
def prepare(device_name):
    torch.set_num_threads(2)
    items, rgb_meta, splits, tests = make_plan()
    original = shift_support.DEST / "supplemental"
    matched = shift_features.DEST / "features/imagenetv2/dinov2_small"
    base = json.loads((original / "summary.json").read_text())
    target = json.loads((matched / "summary.json").read_text())
    for folder, record in ((original, base), (matched, target)):
        if any(file_hash(folder / p) != record["files"][p] for p in ("features.pt", "images.csv")):
            raise ValueError("A native DINOv2 feature bank changed")
    weights, digest = shift_features.weight_artifact("dinov2_small")
    if (digest != base["spec"]["weights"] or digest != target["spec"]["weights_sha256"] or
            base["spec"]["transform"] != target["spec"]["transform_sha256"] or
            base["spec"]["transform"] != file_hash(VISION / "engine/transforms/default.py")):
        raise ValueError("The original feature banks use different DINOv2 weights or transforms")
    device = resolve_device(device_name)
    identity = dict(source="supplemental-budgets", plan=file_hash(DEST / "plan/summary.json"), weights=digest,
                    transform=base["spec"]["transform"], bank=base["files"]["features.pt"], matched=target["files"]["features.pt"],
                    implementation=file_hash(Path(__file__)), environment=environment(device))
    with run_lock(DEST):
        marker = DEST / "summary.json"
        keep = json.loads(marker.read_text()) if marker.is_file() else {}
        if (keep.get("spec") == identity and all((DEST / p).is_file() and file_hash(DEST / p) == h for p, h in keep["files"].items())
                and all((shift_features.DEST / "features" / p / "dinov2_small/summary.json").is_file()
                        and file_hash(shift_features.DEST / "features" / p / "dinov2_small/summary.json") == h
                        for p, h in keep["targets"].items())):
            return
        selected = sorted(set().union(*splits.values()))
        source_vectors = torch.load(original / "features.pt", weights_only=True, mmap=True, map_location="cpu")
        target_vectors = torch.load(matched / "features.pt", weights_only=True, mmap=True, map_location="cpu")
        native_rows = rows(original / "images.csv")
        matched_rows = rows(matched / "images.csv")
        native_ids = [r["key"] for r in native_rows]
        matched_ids = [Path(r["path"]).stem for r in matched_rows]
        if native_ids != source_vectors["keys"] or len(matched_ids) != len(set(matched_ids)):
            raise ValueError("Precomputed features and their candidate identifiers disagree")
        vectors = {}
        for ids, records, bank in ((native_ids, native_rows, source_vectors), (matched_ids, matched_rows, target_vectors)):
            for i, key in enumerate(ids):
                if items[key]["sha256"] != records[i]["sha256"] or int(items[key]["label"]) != int(bank["y"][i]):
                    raise ValueError("A cached DINOv2 feature belongs to a different photograph")
                vectors[key] = bank["x"][i]
        missing = [key for key in selected if key not in vectors]
        if missing:
            rgb = bert_vision_data.BASE / "supplemental/inputs"
            photos = bert_vision_data.Images(rgb, rgb_meta, [items[key] for key in missing], build_transform("crop"))
            model = shift_features.image_encoder("dinov2_small", weights, device)
            for start in range(0, len(missing), 48):
                keys = missing[start:start+48]
                batch = torch.stack([photos[i][0] for i in range(start, start+len(keys))])
                encoded = model(batch.to(device)).float().cpu()
                vectors.update(zip(keys, encoded, strict=True))
                if start % 1200 == 0 or start + len(keys) == len(missing):
                    status(f"Higher-shot DINOv2 images encoded {start + len(keys):,}/{len(missing):,}")
        features = torch.stack([vectors[key] for key in selected])
        if features.shape != (len(selected), 384) or not features.isfinite().all():
            raise ValueError("Expanded ImageNet support contains invalid image embeddings")
        save_tensor(DEST / "features.pt", dict(x=features, y=torch.tensor([int(items[key]["label"]) for key in selected]), keys=selected))
        save_json(DEST / "splits.json", splits)
        write_csv(DEST / "images.csv", [items[key] for key in selected], list(items[selected[0]]))
        for k in SHOTS:
            folder = shift_features.DEST / "features" / target_name(k) / "dinov2_small"
            heldout = set(tests[str(k)])
            indices = [i for i, key in enumerate(matched_ids) if key in heldout]
            if len(indices) != len(heldout):
                raise ValueError("A matched-frequency test photo is missing from the native feature bank")
            with run_lock(folder):
                save_tensor(folder / "features.pt", {p: target_vectors[p][indices] for p in ("x", "y")})
                write_csv(folder / "images.csv", [matched_rows[i] for i in indices], list(matched_rows[0]))
                spec = dict(target["spec"], domain=target_name(k), parent=file_hash(matched / "summary.json"),
                            selection=file_hash(DEST / "plan/test-ids.json"), shots=k)
                save_json(folder / "summary.json", dict(spec=spec, images=len(indices), classes=1000,
                          files={p: file_hash(folder / p) for p in ("features.pt", "images.csv")}))
        save_json(marker, dict(spec=identity, unique_images=len(selected), newly_encoded=len(missing),
                  targets={target_name(k): file_hash(shift_features.DEST / "features" / target_name(k) / "dinov2_small/summary.json") for k in SHOTS},
                  files={p: file_hash(DEST / p) for p in ("features.pt", "splits.json", "images.csv")}))
        status(f"Prepared {len(selected):,} native DINOv2 photos for training and validation at 2, 4 and 8 shots")
