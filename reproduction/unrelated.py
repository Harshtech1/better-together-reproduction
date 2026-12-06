"""Appendix E.9, Table 24. Test unrelated Stanford Cars captions with SUN397 images."""
import csv
import json
import math
import statistics
from pathlib import Path

import torch

from . import vision
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .features import load_features
from .prompts import fit_condition
from .report import write_csv


SHOTS = (1, 2, 4, 8, 16)
PAPER = {
    "image_only": (34.15, 47.88, 57.51, 63.00, 67.35),
    "cars": (35.27, 47.12, 57.50, 62.45, 67.25),
    "scenes": (41.79, 53.15, 60.89, 65.82, 69.19),
}


def matched_captions(scenes, cars, scene_names, car_names):
    ids = cars["y"].unique(sorted=True)
    scene_ids = scenes["y"].unique(sorted=True)
    if (not len(ids) or not torch.isin(ids, scene_ids).all()
            or any(str(i) not in car_names or str(i) not in scene_names for i in ids.tolist())):
        raise ValueError("Every captioned car ID needs a corresponding SUN397 classifier row and control captions")
    keep = torch.isin(scenes["y"], ids)
    control = {k: scenes[k][keep] for k in ("x", "y")}
    rows = [dict(class_id=i, car=car_names[str(i)], scene=scene_names[str(i)]) for i in ids.tolist()]
    return control, rows


def run(shots_list, seeds, device_name, profile="pilot"):
    device = resolve_device(device_name)
    images, imeta = load_features("sun397", "image")
    scenes, smeta = load_features("sun397", "text")
    cars, cmeta = load_features("stanford_cars", "text")
    labels = imeta["config"]["classes"]
    if labels != smeta["config"]["classes"] or scenes["x"].shape[1] != cars["x"].shape[1]:
        raise ValueError("SUN397 labels or the shared text feature dimensions disagree")
    matched, mapping = matched_captions(scenes, cars, labels, cmeta["config"]["classes"])
    base = dict(dataset="sun397", classes=len(labels), image_dim=images["train"]["x"].shape[1], max_steps=12800,
                image_sha256=imeta["sha256"], implementation=file_hash(Path(vision.__file__)), environment=environment(device))
    # The two original SUN397 arms have the same configs and checkpoints as the CuPL prompt study.
    arms = (("image_only", "unimodal", "none", None, None), ("cars", "uml_init", "cars", cars, cmeta["sha256"]),
            ("scenes", "uml_init", "cupl", scenes, smeta["sha256"]),
            ("scenes_matched", "uml_init", "scenes_matched", matched, smeta["sha256"]))
    for shots in shots_list:
        folder = OUT / "unrelated" / f"{shots}shot-{profile}-{'_'.join(map(str,seeds))}"
        splits = {s: vision.split_for_seed(images, "sun397", shots, s) for s in seeds}
        protocol = dict(dataset="sun397", shots=shots, seeds=seeds, profile=profile, trainer=base,
                        implementation=file_hash(Path(__file__)), car_text_sha256=cmeta["sha256"], scene_text_sha256=smeta["sha256"],
                        split_sha256={str(s): splits[s][2] for s in seeds}, captioned_car_classes=len(mapping),
                        target_classes=len(labels), mapping_fingerprint=fingerprint(mapping),
                        label_assignment="The paper leaves cross-dataset label assignment unspecified. Use each original car ID as "
                        "the SUN397 classifier row. Other rows start at zero in both coverage-matched text arms. All 397 image "
                        "classes remain in the loss and in test. Fixed settings use one mean description vector per active class. "
                        "The validation grid also considers fifteen sampled descriptions per active class. "
                        "The related-text control restricts SUN397 descriptions to exactly the rows represented by the car captions. "
                        "Every captioned arm uses text initialization, which matches the related-text numbers in Table 17.")
        with run_lock(folder):
            save_json(folder / "protocol.json", protocol)
            write_csv(folder / "class-assignment.csv", mapping, list(mapping[0]))
            records, validation = [], []
            for seed in seeds:
                tr, val, split_digest = splits[seed]
                for arm, method, prompt, text, digest in arms:
                    config = dict(base, shots=shots, seed=seed, method=method, split_sha256=split_digest,
                                  text_dim=0 if text is None else text["x"].shape[1], text_sha256=digest)
                    if arm in ("cars", "scenes_matched"):
                        config.update(text_source=arm, class_assignment=fingerprint(mapping), experiment_source=protocol["implementation"])
                    row, options = fit_condition(config, tr, val, images["test"], text, prompt, None, profile, device)
                    records.append(dict(arm=arm, **row))
                    validation.extend(dict(arm=arm, **r) for r in options)
                    write_csv(folder / "per-seed.csv", records, list(records[0]))
                    status(f"SUN397 {shots}-shot seed {seed}, {arm} test {row['test_pct']:.2f}%")
            means = {arm: statistics.mean(r["test_pct"] for r in records if r["arm"] == arm) for arm, *_ in arms}
            comparisons = []
            for arm, *_ in arms:
                per_seed = [r["test_pct"] for r in records if r["arm"] == arm]
                ref = PAPER[arm][SHOTS.index(shots)] if arm in PAPER else None
                comparisons.append(dict(arm=arm, local_pct=means[arm], seed_sd=statistics.stdev(per_seed) if len(seeds)>1 else None,
                                        paper_pct=ref, gap_pp=means[arm]-ref if ref is not None else None,
                                        gain_over_image_pp=means[arm]-means["image_only"]))
            write_csv(folder / "validation.csv", validation, list(validation[0]))
            write_csv(folder / "comparison.csv", comparisons, list(comparisons[0]))
            save_json(folder / "summary.json", dict(protocol=protocol, comparison=comparisons, per_seed_sha256=file_hash(folder / "per-seed.csv"),
                                                    assignment_sha256=file_hash(folder / "class-assignment.csv"),
                                                    validation_sha256=file_hash(folder / "validation.csv")))


def completed(root, profile="pilot"):
    runs = {}
    for shots in SHOTS:
        folder = root / "unrelated" / f"{shots}shot-{profile}-1_2_3"
        if not (folder / "summary.json").is_file():
            continue
        run = json.loads((folder / "summary.json").read_text())
        if (run["protocol"]["shots"] != shots or run["protocol"]["seeds"] != [1,2,3] or run["protocol"]["profile"]!=profile
                or run["protocol"]!=json.loads((folder/"protocol.json").read_text())
                or len(run["comparison"]) != 4 or {r["arm"] for r in run["comparison"]} != {*PAPER, "scenes_matched"}
                or file_hash(folder / "per-seed.csv") != run["per_seed_sha256"]
                or file_hash(folder / "class-assignment.csv") != run["assignment_sha256"]):
            raise ValueError(f"Invalid Table 24 comparison in {folder}")
        with (folder / "per-seed.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        expected = {(a, s) for a in (*PAPER, "scenes_matched") for s in (1,2,3)}
        if len(records) != len(expected) or {(r["arm"], int(r["seed"])) for r in records} != expected:
            raise ValueError(f"Missing Table 24 seed or arm in {folder}")
        for r in run["comparison"]:
            mean = statistics.mean(100 * int(x["correct"]) / int(x["n_test"]) for x in records if x["arm"] == r["arm"])
            if not math.isclose(mean, r["local_pct"], abs_tol=1e-9):
                raise ValueError(f"Incorrect Table 24 mean in {folder}")
        runs[shots] = (folder, run)
    return runs


def report_lines(root, profile="pilot"):
    runs = completed(root, profile)
    if not runs:
        return []
    first = next(iter(runs.values()))[1]["protocol"]
    label = "fixed settings" if profile=="pilot" else "validation search"
    lines = [f"## SUN397 with unrelated Stanford Cars text · {label}", "",
             "Table 24 compares the image-only classifier with unrelated car captions and related scene captions. "
             f"The local reconstruction uses the original car IDs for {first['captioned_car_classes']} of "
             f"{first['target_classes']} SUN397 class rows. The paper leaves this assignment unspecified. "
             "The coverage control uses related scene captions on precisely the same rows. All four arms classify the same held-out scene images.", "",
             "| Shots | Local image only | Local car text | Local scene text | Local coverage-matched scene text | Paper image only | Paper car text | Paper scene text | Evidence |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for shots, (folder, run) in runs.items():
        rows = {r["arm"]: r for r in run["comparison"]}
        local = [rows[a]["local_pct"] for a in ("image_only","cars","scenes","scenes_matched")]
        paper = [rows[a]["paper_pct"] for a in PAPER]
        link = folder.relative_to(root)
        values = " | ".join(f"{x:.2f}%" for x in local + paper)
        lines.append(f"| {shots} | {values} | [Seeds]({link}/per-seed.csv) · [Class assignment]({link}/class-assignment.csv) |")
    checks = []
    for shot,(folder,_) in runs.items():
        receipt = root/"checks/unrelated"/profile/f"{shot}shot/summary.json"
        if receipt.is_file():
            checked = json.loads(receipt.read_text())
            if (checked["source_sha256"]!=file_hash(folder/"summary.json") or checked["grid_sha256"]!=file_hash(folder/"validation.csv")
                    or checked["replay_sha256"]!=file_hash(receipt.with_name("per-checkpoint.csv")) or checked["checkpoints"]!=12):
                raise ValueError(f"Table 24 replay identity differs at {receipt}")
            checks.append(checked)
    if checks:
        lines += ["",f"Independent inference matched {sum(c['checkpoints'] for c in checks)} selected classifiers covering "
                  f"{sum(c['predictions'] for c in checks):,} predictions. "
                  f"[Validation winners and per-seed prediction hashes](checks/unrelated/{profile})"]
    return lines + [""]
