"""Few-shot and full frozen probes for four alternate image encoders at fixed OpenLLaMA features."""
import csv
import json
import statistics
from pathlib import Path

from . import backbone_features, vision
from .common import OUT, environment, file_hash, resolve_device, run_lock, save_json, status
from .coverage import PROBE_METHODS, PUBLIC_VISION
from .features import load_features
from .prompts import fit_condition
from .report import write_csv


REFERENCE = Path(__file__).with_name("backbone_reference.csv")
SHOTS = (1, 2, 4, 8, 16, -1)


def published(backbone, dataset):
    with REFERENCE.open(newline="") as stream:
        rows = {(int(r["shots"]), r["method"]): (int(r["paper_table"]), float(r[dataset]))
                for r in csv.DictReader(stream) if r["backbone"] == backbone}
    if set(rows) != {(s, m) for s in SHOTS for m in PROBE_METHODS}:
        raise ValueError(f"Incomplete appendix reference for {backbone} {dataset}")
    return rows


def run(dataset, backbone, shots, profile, device_name):
    from .report import report

    device = resolve_device(device_name)
    images, manifest, classes = backbone_features.load(dataset, backbone, device)
    captions, text_meta = load_features(dataset, "text")
    if classes != text_meta["config"]["classes"]:
        raise ValueError("Image and text class indices differ")
    refs = published(backbone, dataset)
    base = dict(dataset=dataset, image_backbone=backbone, classes=len(classes), max_steps=12800,
                image_dim=images["train"]["x"].shape[1], image_sha256=file_hash(manifest), environment=environment(device),
                trainer=file_hash(Path(vision.__file__)), implementation=file_hash(Path(__file__)))
    for shot in shots:
        folder = OUT / "backbones" / backbone / dataset / f"{shot}shot-{profile}-1_2_3"
        with run_lock(folder):
            rows, validation = [], []
            for seed in (1, 2, 3):
                tr, va, split_id = vision.split_for_seed(images, dataset, shot, seed)
                for method in PROBE_METHODS:
                    use_text = method != "unimodal"
                    config = dict(base, shots=shot, seed=seed, split_sha256=split_id, method=method,
                                  text_dim=captions["x"].shape[1] if use_text else 0,
                                  text_sha256=text_meta["sha256"] if use_text else None)
                    row, candidates = fit_condition(config, tr, va, images["test"], captions if use_text else None,
                                                    "cupl" if use_text else "none", None, profile, device)
                    rows.append(row)
                    validation.extend(candidates)
            results = []
            for method in PROBE_METHODS:
                table, expected = refs[shot, method]
                scores = [row["test_pct"] for row in rows if row["method"] == method]
                local = statistics.mean(scores)
                results.append(dict(dataset=dataset, backbone=backbone, shots=shot, method=method, profile=profile,
                                    paper_table=table, local_pct=local, seed_sd_pp=statistics.stdev(scores),
                                    paper_pct=expected, difference_pp=local-expected))
            write_csv(folder / "per-seed.csv", rows, list(rows[0]))
            write_csv(folder / "validation.csv", validation, list(validation[0]))
            write_csv(folder / "comparison.csv", results, list(results[0]))
            save_json(folder / "summary.json", dict(dataset=dataset, backbone=backbone, shots=shot, profile=profile, seeds=[1,2,3],
                                                     feature_manifest=str(manifest.relative_to(OUT)), feature_sha256=file_hash(manifest),
                                                     text_sha256=text_meta["sha256"], reference_sha256=file_hash(REFERENCE), comparison=results))
            status(f"{dataset} {backbone} {shot}-shot: image only {results[0]['local_pct']:.2f}%, "
                   f"text-initialized UML {results[2]['local_pct']:.2f}%")
    report()


def report_lines(root):
    comparisons, lines = [], []
    for backbone in backbone_features.MODELS:
        for dataset in PUBLIC_VISION:
            for path in sorted((root / "backbones" / backbone / dataset).glob("*shot-*/summary.json")):
                run = json.loads(path.read_text())
                if run["seeds"] != [1,2,3] or run["reference_sha256"] != file_hash(REFERENCE):
                    raise ValueError(f"Backbone result differs from its protocol at {path}")
                arms = {r["method"]: r for r in run["comparison"]}
                if set(arms) != set(PROBE_METHODS):
                    raise ValueError(f"Incomplete comparison at {path}")
                comparisons.extend(dict(r, per_seed=str((path.parent / "per-seed.csv").relative_to(root))) for r in arms.values())
                x, u = arms["unimodal"], arms["uml_init"]
                label = "full" if run["shots"] == -1 else str(run["shots"])
                link = (path.parent / "comparison.csv").relative_to(root)
                lines.append(f"| {backbone} | {dataset} | {label} | {run['profile']} | {x['local_pct']:.2f}% | {u['local_pct']:.2f}% | "
                             f"{x['paper_pct']:.2f}% | {u['paper_pct']:.2f}% | [Table {x['paper_table']}]({link}) |")
    if not comparisons:
        return []
    write_csv(root / "backbones" / "comparison.csv", comparisons, list(comparisons[0]))
    return ["", "## Alternate DINO vision backbones", "",
            "The same three official splits, frozen OpenLLaMA descriptions and classifier trainer are used for each image encoder. "
            "The full-data rows train only the classifier. Each public dataset is compared with its own appendix cell.", "",
            "| Backbone | Dataset | Shots | Profile | Local image only | Local initialized UML | Published image only | Published initialized UML | Evidence |",
            "|---|---|---:|---|---:|---:|---:|---:|---|", *lines, "",
            "[All three methods, differences and per-seed evidence](backbones/comparison.csv)", ""]
