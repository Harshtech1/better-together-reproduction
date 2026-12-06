"""Evaluate the fixed Oxford Pets readout on the other two Table 1 vision datasets."""
import json
from pathlib import Path

import numpy as np
import torch

from .audio_prototypes import write_predictions
from .common import OUT, file_hash, fingerprint, resolve_device, run_lock, save_json
from .features import benchmark, names_and_labels, verify_splits
from .report import write_csv
from .ssl_report import completed
from .table1_pairs import digest, paired_interval, read_csv, vision_arm
from .table1_readout import PARTS, PROTOCOL as ORIGINAL, raw_probe


PROTOCOL = Path(__file__).with_name("vision_readout_transfer.json")
DATASETS = ("dtd", "ucf101")


def current(root, dataset):
    dest = root / "table1-readout" / dataset / "raw-control"
    path = dest / "summary.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    audit = root / "checks/ssl" / f"{dataset}-pilot-100epochs/unimodal/summary.json"
    if (result["dataset"] != dataset or result["protocol_sha256"] != file_hash(PROTOCOL)
            or result["source_audit_sha256"] != file_hash(audit)
            or any(file_hash(dest / p) != sha for p, sha in result["files"].items())):
        raise ValueError(f"The registered {dataset} visual readout control changed")
    return result


def run(dataset, device_name):
    if dataset not in DATASETS:
        raise ValueError("The registered transfers are DTD and UCF101")
    dest = OUT / "table1-readout" / dataset / "raw-control"
    with run_lock(dest):
        previous = current(OUT, dataset)
        if previous:
            return previous
        design = json.loads(PROTOCOL.read_text())
        native = completed(OUT).get((dataset, "unimodal"))
        if native is None:
            raise ValueError(f"The three fixed {dataset} image-only classifiers are required")
        run_info, audit = native
        audit_hash = file_hash(audit / "summary.json")
        if (file_hash(ORIGINAL) != design["original_protocol_sha256"]
                or (dataset == "dtd" and audit_hash != design["dtd_original_image_audit_sha256"])):
            raise ValueError("The registration identified different source data")
        refs = read_csv(audit / "per-seed.csv")
        caches = {json.loads((OUT / "ssl/candidates" / r["candidate"] / "validation.json").read_text())["config"]["tokens"] for r in refs}
        if len(caches) != 1:
            raise ValueError("The three vision-only checkpoints require one patch cache")
        cache = OUT / "ssl/tokens" / caches.pop()
        source = json.loads((cache / "source.json").read_text())
        bench = benchmark(dataset)
        verify_splits(bench)
        splits = {p: names_and_labels(getattr(bench, p)) for p in PARTS}
        if (source["dataset"] != dataset or fingerprint(source) != cache.name
                or file_hash(cache / "source.json") != run_info["source_token_config_sha256"]
                or file_hash(cache / "splits.json") != run_info["splits_sha256"]
                or json.loads((cache / "splits.json").read_text()) != {p:[list(item) for item in rows] for p, rows in splits.items()}):
            raise ValueError(f"The {dataset} patch cache and released split identities differ")
        labels = {p: np.array([label for _, label in rows]) for p, rows in splits.items()}
        roster = {p: dict(items=[name for name, _ in rows], labels=labels[p].tolist()) for p, rows in splits.items()}
        features, hashes = {}, {}
        for part in PARTS:
            path = cache / (part + ".npy")
            hashes[part] = file_hash(path)
            meta = json.loads(path.with_suffix(".json").read_text())
            tokens = np.load(path, mmap_mode="r")
            if (hashes[part] != meta["sha256"] or list(tokens.shape) != meta["shape"]
                    or tokens.shape != (len(labels[part]), 257, 768) or str(tokens.dtype) != meta["dtype"]
                    or run_info["patch_sha256"].get(part, hashes[part]) != hashes[part]):
                raise ValueError(f"The frozen {dataset} patch features changed at {path}")
            features[part] = np.ascontiguousarray(tokens[:, 0, :])
        iterations = raw_probe(dest, features, labels)
        save_json(dest / "items.json", roster)
        with np.load(dest / "raw.npz") as archived:
            scores = torch.from_numpy(features["test"]).double() @ torch.from_numpy(archived["weights"]).T + torch.from_numpy(archived["bias"])
            np.testing.assert_allclose(scores.softmax(1).numpy(), archived["p_test"], rtol=1e-10, atol=1e-12)
            raw = archived["classes"][scores.argmax(1).numpy()]
        paired = OUT / "table1-paired" / dataset
        with run_lock(paired):
            original = vision_arm(dataset, "unimodal", paired, resolve_device(device_name), "pilot")
        if original["names"] != roster["test"]["items"] or not np.array_equal(original["truth"], labels["test"]):
            raise ValueError("The raw probe and the three original encoders require identical held-out items")
        old = original["pred"].numpy()
        raw_correct = raw == labels["test"]
        delta = raw_correct.astype(int) - (old == labels["test"])
        names = roster["test"]["items"]
        rows = [dict(seed=s, original_correct=int((old[s] == labels["test"]).sum()), raw_correct=int(raw_correct.sum()),
                     examples=len(names), corrected=int((delta[s] == 1).sum()), lost=int((delta[s] == -1).sum()),
                     original_predictions_sha256=digest(old[s])) for s in range(3)]
        write_csv(dest / "per-seed.csv", rows, list(rows[0]))
        write_predictions(dest / "predictions.csv.gz", [dict(seed=s, item=name, label=int(labels["test"][j]),
                          original=int(old[s,j]), raw=int(raw[j])) for s in range(3) for j, name in enumerate(names)])
        result = dict(dataset=dataset, protocol_sha256=file_hash(PROTOCOL), source_audit_sha256=audit_hash,
                      token_cache=cache.name, patch_sha256=hashes, raw_iterations=iterations, images=len(names),
                      original_pct=100*float((old == labels["test"]).mean()), raw_pct=100*float(raw_correct.mean()),
                      gain_pp=100*float(delta.mean()), interval_pp=paired_interval(delta),
                      files={p:file_hash(dest/p) for p in ("raw.npz", "items.json", "per-seed.csv", "predictions.csv.gz")},
                      implementation_sha256=file_hash(Path(__file__)))
        save_json(dest / "summary.json", result)
        return result


def report_lines(root):
    entries = [(ds, result) for ds in DATASETS if (result := current(root, ds))]
    if not entries:
        return []
    lines = ["### Fixed readout transfer to textures and actions", "",
             "DTD and UCF101 use the original Oxford Pets blend weight and classifier settings. "
             "Each raw control reads the DINOv2-B/14 class token from the same input seen by the three fixed image-only encoders. "
             "The intervals resample test images with all seeds grouped. [Transfer design](../../reproduction/vision_readout_transfer.json)", "",
             "| Dataset | Images | Image only | Raw classifier | Raw gain in points (95% interval) | Evidence |",
             "|---|---:|---:|---:|---:|---|"]
    for ds, result in entries:
        path = root / "table1-readout" / ds
        low, high = result["interval_pp"]
        lines.append(f"| {ds.upper()} | {result['images']:,} | {result['original_pct']:.2f}% | {result['raw_pct']:.2f}% | "
                     f"{result['gain_pp']:+.2f} [{low:+.2f}, {high:+.2f}] | [Paired controls]({path.relative_to(root)}/raw-control/per-seed.csv) |")
    for ds, control in entries:
        path = root / "table1-readout" / ds
        summary = path / "summary.json"
        if not summary.is_file():
            continue
        result = json.loads(summary.read_text())
        if (result["protocol_sha256"] != file_hash(PROTOCOL) or result["files"]["raw.npz"] != control["files"]["raw.npz"]
                or result["files"]["items.json"] != control["files"]["items.json"] or result["files"]["predictions.csv"] != file_hash(path/"predictions.csv")):
            raise ValueError(f"The {ds} blend did not preserve the registered control")
        scores = result["results"]["test_pct"]
        contrast = result["results"]["comparisons"]["uml"]
        low, high = contrast["item_interval_pp"]
        lines += ["", f"{ds.upper()} scored {scores['uml']:.2f}% with UML, {scores['uml_raw']:.2f}% with UML plus raw, and "
                  f"{scores['unimodal_raw']:.2f}% with image only plus raw. The blend gained {contrast['gain_pp']:+.2f} points "
                  f"over UML [{low:+.2f}, {high:+.2f}]. [All five classifiers by seed]({path.relative_to(root)}/per-seed.csv)"]
    return lines + [""]
