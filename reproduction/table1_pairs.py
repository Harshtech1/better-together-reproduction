"""Paired visual-only Table 1 accuracy differences on the common held-out items."""
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .common import OUT, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .report import TABLE1, write_csv
from .ssl_vision import TARGETS


METHODS = ("unimodal", "uml")


def digest(vector):
    return hashlib.sha256(np.asarray(vector, dtype="<i8").tobytes()).hexdigest()


def paired_interval(delta):
    """Group repeated decisions on the same item before drawing test items."""
    by_item = np.asarray(delta, dtype=float).mean(axis=0)
    rng = np.random.default_rng(2025)
    draws = []
    for _ in range(100):
        draws.extend(rng.choice(by_item, (200, len(by_item))).mean(axis=1))
    return (100 * np.quantile(draws, [.025, .975])).tolist()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def mustard():
    from .multibench import load_data
    audit = OUT / "checks/multibench/mustard-paper-x-100-0_1_2"
    meta = json.loads((audit / "summary.json").read_text())
    archive = OUT / "checks/mustard-pooling" / meta["report_sha256"] / "predictions.csv"
    rows = [r for r in read_csv(archive) if r["arm"] == "release"]
    (_, _, test), data_hash = load_data("mustard", torch.device("cpu"))
    truth = np.asarray(test.labels, dtype=np.int64)
    if (data_hash != meta["dataset_sha256"] or len(rows) != 6 * len(truth) or not meta["success"]
            or file_hash(OUT / "reports/mustard-paper-x-100-0_1_2.json") != meta["report_sha256"]):
        raise ValueError("MUStARD paired predictions have a different report or test split")
    predictions = {arm: [] for arm in METHODS}
    for ref in sorted(read_csv(audit / "per-checkpoint.csv"), key=lambda r: int(r["seed"])):
        arm = ref["method"]
        group = sorted((r for r in rows if r["seed"] == ref["seed"] and r["method"] == arm), key=lambda r: int(r["clip"]))
        pred = np.asarray([int(r["prediction"]) for r in group])
        if ([int(r["clip"]) for r in group] != list(range(len(truth))) or digest(pred) != ref["prediction_sha256"]
                or not np.array_equal(truth, [int(r["label"]) for r in group])
                or int((pred == truth).sum()) != int(ref["reported_correct"])):
            raise ValueError("MUStARD paired predictions disagree with the checkpoint replay")
        predictions[arm].append(pred)
    evidence = {"baseline_audit": file_hash(audit / "summary.json"), "baseline_predictions": file_hash(archive),
                "baseline_checkpoints": file_hash(audit / "per-checkpoint.csv"), "data": data_hash}
    return list(range(len(truth))), truth, predictions, evidence


def vision_arm(dataset, method, dest, device, profile):
    from .features import benchmark, names_and_labels
    from .ssl_audit import SequenceUML, classify
    from .ssl_report import completed
    entry = completed(OUT,profile).get((dataset, method))
    if entry is None:
        return None
    run, audit = entry
    refs = sorted(read_csv(audit / "per-seed.csv"), key=lambda r: int(r["seed"]))
    cached = dest / (method + ".pt")
    names, labels = zip(*names_and_labels(benchmark(dataset).test))
    truth = torch.tensor(labels)
    identity = file_hash(audit / "summary.json")
    if cached.exists():
        data = torch.load(cached, map_location="cpu", weights_only=True)
        if (data["audit_sha256"] == identity and data["names"] == list(names) and torch.equal(data["truth"], truth)
                and all(digest(p) == ref["test_predictions_sha256"] for p, ref in zip(data["pred"], refs, strict=True))):
            return data
    pred = []
    for ref in refs:
        folder = OUT / "ssl/candidates" / ref["candidate"]
        cfg = json.loads((folder / "validation.json").read_text())["config"]
        tokens = OUT / "ssl/tokens" / cfg["tokens"]
        if (fingerprint(cfg) != folder.name or (cfg["dataset"], cfg["seed"], cfg["method"]) != (dataset, int(ref["seed"]), method)
                or file_hash(folder / "model.pt") != ref["model_sha256"] or file_hash(folder / "probe.pt") != ref["probe_sha256"]
                or file_hash(tokens / "test.npy") != run["patch_sha256"]["test"]
                or json.loads((tokens / "splits.json").read_text())["test"] != [list(x) for x in zip(names, labels)]):
            raise ValueError(f"Table 1 paired replay has different inputs at {folder}")
        model = SequenceUML(cfg["image_dim"], cfg["text_dim"], cfg["positions"]).to(device)
        model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
        probe = torch.load(folder / "probe.pt", map_location="cpu", weights_only=True)
        output = classify(model, probe, np.load(tokens / "test.npy", mmap_mode="c"), device)
        if digest(output) != ref["test_predictions_sha256"] or int((output == truth).sum()) != int(ref["test_correct"]):
            raise ValueError(f"Table 1 paired test prediction mismatch at {folder}")
        pred.append(output)
    data = dict(names=list(names), truth=truth, pred=torch.stack(pred), audit_sha256=identity)
    save_tensor(cached, data)
    return data


def summarize(dataset, dest, names, truth, predictions, evidence, profile="pilot"):
    truth = np.asarray(truth, dtype=np.int64)
    scores = {m: np.asarray(predictions[m]) for m in METHODS}
    if (len(set(names)) != len(truth) or scores["unimodal"].shape != (3, len(truth))
            or scores["uml"].shape != (3, len(truth))):
        raise ValueError("Both target-only and UML require three paired predictions for each distinct test item")
    correct = {m: scores[m] == truth[None, :] for m in METHODS}
    delta = correct["uml"].astype(int) - correct["unimodal"]
    seeds = [dict(seed=i, unimodal_pct=100*float(correct["unimodal"][i].mean()), uml_pct=100*float(correct["uml"][i].mean()),
                  gain_pp=100*float(delta[i].mean()), fixed=int((delta[i] == 1).sum()), lost=int((delta[i] == -1).sum()),
                  unchanged=int((delta[i] == 0).sum())) for i in range(3)]
    rows = [dict(item=names[j], label=int(truth[j]), seed=i, unimodal=int(scores["unimodal"][i,j]), uml=int(scores["uml"][i,j]))
            for i,j in itertools.product(range(3), range(len(names)))]
    write_csv(dest / "per-seed.csv", seeds, list(seeds[0]))
    write_csv(dest / "predictions.csv", rows, list(rows[0]))
    paper = TABLE1[dataset] if dataset in TABLE1 else TARGETS[dataset]
    summary = dict(dataset=dataset, profile="paper" if dataset == "mustard" else profile, seeds=[0,1,2], unique_items=len(names),
                   matched_predictions=6*len(names), unimodal_pct=100*float(correct["unimodal"].mean()), uml_pct=100*float(correct["uml"].mean()),
                   gain_pp=100*float(delta.mean()), item_bootstrap_95_pp=paired_interval(delta), paper_gain_pp=paper[1]-paper[0],
                   sources=evidence, implementation_sha256=file_hash(Path(__file__)),
                   evidence_sha256={p: file_hash(dest/p) for p in ("per-seed.csv", "predictions.csv")})
    save_json(dest / "summary.json", summary)
    status(f"Table 1 {dataset}, paired gain {summary['gain_pp']:+.3f} pp, item interval {summary['item_bootstrap_95_pp']}")


def run(datasets, device_name, wait, vision_profile="pilot"):
    device = None
    pending = set(datasets)
    while pending:
        for ds in sorted(pending):
            dest = OUT / "table1-paired" / ds
            if ds != "mustard" and vision_profile != "pilot":
                dest = dest / vision_profile
            with run_lock(dest):
                if ds == "mustard":
                    inputs = mustard()
                else:
                    device = device or resolve_device(device_name)
                    arms = {m: vision_arm(ds, m, dest, device, vision_profile) for m in METHODS}
                    if any(data is None for data in arms.values()):
                        if wait:
                            continue
                        raise ValueError(f"Waiting for six audited {ds} Table 1 classifiers")
                    image, uml = arms["unimodal"], arms["uml"]
                    if image["names"] != uml["names"] or not torch.equal(image["truth"], uml["truth"]):
                        raise ValueError(f"The two {ds} Table 1 test rosters differ")
                    inputs = (image["names"], image["truth"], {m: a["pred"] for m,a in arms.items()}, {m:a["audit_sha256"] for m,a in arms.items()})
                summarize(ds, dest, *inputs, profile=vision_profile)
            pending.remove(ds)
            from .report import report
            report()
        if pending:
            time.sleep(30)


def report_lines(root):
    rows = []
    cluster_rows = []
    labels = {"mustard": "MUStARD", "oxford_pets": "Oxford Pets", "mosi":"CMU-MOSI", "ur_funny":"UR-FUNNY", "mosei":"CMU-MOSEI",
              "dtd": "DTD", "ucf101": "UCF101"}
    sources = [(ds,root / "table1-paired" / ds) for ds in labels]
    sources += [(ds,path/"lr-grid") for ds,path in sources if ds in TARGETS]
    sources += [(ds,root/"table1-paired"/ds/p) for ds in ("mosi","ur_funny","mosei") for p in ("pilot","paper")]
    for ds,dest in sources:
        if not (dest / "summary.json").is_file():
            continue
        run = json.loads((dest / "summary.json").read_text())
        if (run["matched_predictions"] != 6 * run["unique_items"] or run["seeds"] != [0,1,2]
                or any(file_hash(dest / p) != d for p,d in run["evidence_sha256"].items())):
            raise ValueError(f"The paired Table 1 evidence has changed for {ds}")
        lo, hi = run["item_bootstrap_95_pp"]
        published = TABLE1[ds] if ds in TABLE1 else TARGETS[ds]
        settings = {"paper":"Validation grid","pilot":"Fixed, 100 epochs","lr-grid":"Three learning rates"}[run["profile"]]
        relative = dest.relative_to(root).as_posix()
        rows.append(f"| {labels[ds]} | {settings} | {run['unique_items']:,} | {published[0]:.2f} → {published[1]:.2f} "
                    f"| {run['unimodal_pct']:.2f} → {run['uml_pct']:.2f} | {run['gain_pp']:+.2f} ({lo:+.2f}, {hi:+.2f}) "
                    f"| [Per-seed counts]({relative}/per-seed.csv) · [Item predictions]({relative}/predictions.csv) |")
        manifest=dest/"source-items.json"
        if manifest.is_file():
            group=json.loads(manifest.read_text())
            if any(file_hash(dest/p)!=h for p,h in group["files"].items()):
                raise ValueError("An affect test segment or source-video record changed")
            value=group["clustered"]
            if value:
                cluster_rows.append(f"| {labels[ds]} | {settings} | {value['videos']} | {value['segments']} | "
                                    f"{value['gain_pp']:+.2f} [{value['low_pp']:+.2f}, {value['high_pp']:+.2f}] | "
                                    f"[Per-video counts]({relative}/per-video.csv) |")
    if not rows:
        return []
    lines=["## Table 1 paired accuracy differences on the same held-out items", "",
            "The descriptive interval resamples held-out items with replacement 20,000 times, keeping predictions from "
            "both arms and all three trained seeds together for each item. It conditions on these six fitted models and "
            "the held-out segments for the affect benchmarks and images for the visual benchmarks. "
            "The affect results with released source-video identifiers also include intervals that resample entire videos.", "",
            "| Dataset | Local settings | Held-out items | Paper target only → UML (%) | Local target only → UML (%) | Local gain in pp (95% interval) | Evidence |",
            "|---|---|---:|---:|---:|---:|---|", *rows, ""]
    if cluster_rows:
        lines+=["For the following datasets the released identifiers link segments to the same source video. "
                "The interval resamples videos and keeps the segments and predictions from all three training seeds together.","",
                "| Dataset | Settings | Source videos | Segments | UML gain and video-bootstrap 95% interval (pp) | Evidence |",
                "|---|---|---:|---:|---:|---|",*cluster_rows,""]
    from .affect_arm import report_lines as individual_affect_arms
    lines += individual_affect_arms(root, labels)
    selection = root/"table1-paired/mustard/selection"
    if (selection/"summary.json").is_file():
        result = json.loads((selection/"summary.json").read_text())
        if (result["source"] != file_hash(root/"reports/mustard-paper-x-100-0_1_2.json")
                or any(file_hash(selection/p) != h for p,h in result["files"].items())):
            raise ValueError("The MUStARD selection or show evidence changed")
        names = {"shared":"All three seeds","per_seed":"Each seed individually","other_two_seeds":"Other two seeds"}
        lines += ["### Sensitivity of the MUStARD comparison to validation selection","",
                  "All three rules use the same 180 trained encoders and the original 138 test clips. "
                  "The first rule reproduces every held-out prediction from the main comparison. "
                  "The other rules select settings using the indicated seeds’ validation scores. "
                  "The show interval resamples the source series and retains every clip from each sampled series. "
                  "The speaker interval groups the authors’ character labels within each series. "
                  "[Original MUStARD metadata](https://github.com/soujanyaporia/MUStARD/blob/b34b5134beeec42a36cdac79330637de9cc9894e/data/sarcasm_data.json)","",
                  "| Seeds used for validation | Visual only | UML | Gain in points | 95% show interval | 95% speaker interval |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in result["effects"]:
            show,speaker = r["show"],r["speaker"]
            lines.append(f"| {names[r['rule']]} | {r['unimodal_pct']:.2f}% | {r['uml_pct']:.2f}% | {r['gain_pp']:+.2f} "
                         f"| [{show['low_pp']:+.2f}, {show['high_pp']:+.2f}] | [{speaker['low_pp']:+.2f}, {speaker['high_pp']:+.2f}] |")
        sources = result["effects"][0]
        from collections import Counter
        by_show = Counter(r["show"] for r in read_csv(selection/"splits.csv") if r["split"]=="test" and r["retained"]=="1")
        lines += ["",f"The test set spans {sources['show']['groups']} shows and {sources['speaker']['groups']} show–speaker groups. "
                  f"The two largest shows account for {sum(n for _,n in by_show.most_common(2))} of {sum(by_show.values())} clips. "
                  "The intervals condition on the fitted classifiers. "
                  "[All split IDs](table1-paired/mustard/selection/splits.csv) · "
                  "[Validation choices and ties](table1-paired/mustard/selection/choices.csv) · "
                  "[Per-run scores and checkpoints](table1-paired/mustard/selection/per-run.csv) · "
                  "[Per-show counts](table1-paired/mustard/selection/per-show.csv)",""]
        replay = selection / "cpu-replay"
        if (replay / "summary.json").is_file():
            audit = json.loads((replay / "summary.json").read_text())
            if (audit["gpu_reference"] != file_hash(selection / "summary.json")
                    or audit["readout_archive"] != file_hash(root / "table1-readout/mustard/summary.json")
                    or any(file_hash(replay / p) != h for p, h in audit["files"].items())):
                raise ValueError("The CPU replay or its original CUDA evidence changed")
            changed = audit["changed"]
            lines += [f"The six original CUDA models produced {audit['test_decisions']} held-out decisions. "
                      f"Refitting the logistic classifier on the saved CUDA features changed {changed['refit_gpu_features']}. "
                      f"Running the encoder on the GB10 CPU with the original classifier changed {changed['cpu_features_original_probe']}. "
                      f"Refitting the classifier on those CPU features changed {changed['refit_cpu_features']} relative to the original decisions. "
                      "[Per-model replay](table1-paired/mustard/selection/cpu-replay/per-run.csv) · "
                      "[Decisions for every clip](table1-paired/mustard/selection/cpu-replay/predictions.csv)", ""]
    from .table1_figure import render
    return lines + render(root)
