"""Report completed image-only evaluations of the Table 29 text encoder ablation."""
import csv
import json
import statistics
from pathlib import Path

from .common import file_hash


PROTOCOL = Path(__file__).with_name("text_tuning_protocol.json")


def completed(root):
    results = {}
    for path in (root / "text-tuning").glob("*/*/seed-*/summary.json"):
        dest = path.parent
        run = json.loads(path.read_text())
        c = run["config"]
        key = c["dataset"], c["method"], c["seed"]
        if (dest.relative_to(root / "text-tuning").parts != (key[0],key[1],f"seed-{key[2]}")
                or c["protocol_sha256"] != file_hash(PROTOCOL)
                or any(file_hash(dest / name) != run[sha] for name,sha in (
                    ("predictions.csv","predictions_sha256"),("roster.json","roster_sha256"),
                    ("fit.json","fit_sha256"),("validation.csv","history_sha256")))
                or not (dest / "model.pt").is_file() or (key[1]=="unfrozen" and not (dest / "final-text.pt").is_file())
                or json.loads((dest / "config.json").read_text()) != c):
            raise ValueError(f"Table 29 evidence disagrees at {dest}")
        with (dest / "validation.csv").open(newline="") as stream:
            winner = max(csv.DictReader(stream),key=lambda r:int(r["validation_correct"]))
        if (int(winner["step"]) != run["selected_step"] or int(winner["validation_correct"]) != run["val_correct"]
                or run["n_test"] <= 0 or abs(100*run["test_correct"]/run["n_test"]-run["test_pct"]) > 1e-9):
            raise ValueError(f"Table 29 checkpoint selection disagrees at {dest}")
        results[key] = run, dest
    return results


def compare_completed(dataset):
    import numpy as np
    from .common import OUT, run_lock, save_json
    from .table1_pairs import paired_interval, read_csv
    runs = completed(OUT)
    arms = ("frozen","unfrozen","unimodal")
    if not all((dataset,m,s) in runs for m in arms for s in (1,2,3)):
        return
    dest = OUT/"text-tuning"/dataset
    with run_lock(dest):
        correctness, evidence, roster = {}, {}, None
        for s in (1,2,3):
            configs = [runs[dataset,m,s][0]["config"] for m in arms]
            if any(c["roster"]!=configs[0]["roster"] for c in configs) or any(
                    configs[0][field]!=configs[1][field] for field in
                    ("lr","wd","batch_size","max_steps","alpha","text_shots","pretrained_sha256","frozen_feature_sha256","environment")):
                raise ValueError("The Table 29 frozen and unfrozen conditions differ in their matched settings")
            for m in arms:
                run, directory = runs[dataset,m,s]
                rows = [r for r in read_csv(directory/"predictions.csv") if r["split"]=="test"]
                items = [(r["image"],int(r["label"])) for r in rows]
                if roster is None:
                    roster = items
                if items!=roster or len(set(n for n,_ in items))!=len(items):
                    raise ValueError("Table 29 test identities differ across arms or seeds")
                correct = np.array([r["prediction"]==r["label"] for r in rows],dtype=int)
                if correct.sum()!=run["test_correct"]:
                    raise ValueError("Table 29 held-out counts differ from the saved decisions")
                correctness.setdefault(m,[]).append(correct)
                evidence[f"{m}-{s}"] = file_hash(directory/"summary.json")
        comparisons = {}
        refs = json.loads(PROTOCOL.read_text())["paper_accuracy_pct"][dataset]
        for first,second in (("unfrozen","frozen"),("frozen","unimodal"),("unfrozen","unimodal")):
            diff = np.asarray(correctness[first])-np.asarray(correctness[second])
            comparisons[f"{first}_vs_{second}"] = dict(gain_pp=100*float(diff.mean()),per_seed_pp=(100*diff.mean(1)).tolist(),
                                                       item_interval_pp=paired_interval(diff),paper_gain_pp=refs[first]-refs[second])
        save_json(dest/"paired.json",dict(dataset=dataset,seeds=[1,2,3],test_items=len(roster),comparisons=comparisons,
                                         sources=evidence,protocol_sha256=file_hash(PROTOCOL)))


def report_lines(root):
    references = json.loads(PROTOCOL.read_text())["paper_accuracy_pct"]
    rows = completed(root)
    lines = []
    for ds, label in (("stanford_cars","Stanford Cars"),("sun397","SUN397")):
        check = root / "checks/text-tuning" / ds
        if (check / "summary.json").is_file():
            diagnostic = json.loads((check / "summary.json").read_text())
            if (file_hash(check / "decoder-update.csv") != diagnostic["trace_sha256"]
                    or diagnostic["updated_text_tensors"] != 236 or diagnostic["decoder_layers"] != 26):
                raise ValueError(f"Incomplete OpenLLaMA update check at {check}")
            lines.append(f"{label} updated all {diagnostic['updated_text_tensors']} trainable OpenLLaMA tensors "
                         f"on four real images and four unpaired captions. The original frozen and resident embedding cosine "
                         f"was at least {diagnostic['frozen_live_feature_min_cosine']:.6f}. "
                         f"[Parameter updates]({check.relative_to(root)}/decoder-update.csv)")
            lines.append("")
    if not rows and not lines:
        return []
    lines += ["The frozen and unfrozen UML arms share the image backbone, random head initialization, 15-caption sample, "
              "unpaired batches and AdamW schedule. The paper gives no separate text learning rate for this ablation. "
              "The reconstruction uses the image learning rate for both towers.", "",
              "| Dataset | Method | Paper % | Completed seeds | Three-seed mean % | Per-run held-out evidence |",
              "|---|---|---:|---:|---:|---|"]
    for ds, label in (("stanford_cars","Stanford Cars"),("sun397","SUN397")):
        for method in ("unimodal","frozen","unfrozen"):
            group = [rows[ds,method,s] for s in (1,2,3) if (ds,method,s) in rows]
            mean = f"{statistics.mean(r['test_pct'] for r,_ in group):.2f}" if len(group)==3 else "pending"
            links = " · ".join(f"[Seed {r['config']['seed']}, {r['test_pct']:.2f}%]({d.relative_to(root)}/predictions.csv)" for r,d in group)
            lines.append(f"| {label} | {method} | {references[ds][method]:.2f} | {len(group)}/3 | {mean} | {links or 'pending'} |")
    for ds,label in (("stanford_cars","Stanford Cars"),("sun397","SUN397")):
        paired = root/"text-tuning"/ds/"paired.json"
        if paired.is_file():
            record = json.loads(paired.read_text())
            for key,sha in record["sources"].items():
                method,seed = key.rsplit("-",1)
                if file_hash(rows[ds,method,int(seed)][1]/"summary.json")!=sha:
                    raise ValueError(f"Stale Table 29 paired comparison at {paired}")
            r = record["comparisons"]["unfrozen_vs_frozen"]
            lo,hi = r["item_interval_pp"]
            lines += ["",f"{label} changed by {r['gain_pp']:+.2f} pp on unfreezing the text encoder "
                      f"(95% paired image interval {lo:+.2f} to {hi:+.2f}). [All contrasts]({paired.relative_to(root)})"]
    return ["## Table 29 frozen and trainable OpenLLaMA with full image fine-tuning", "", *lines, ""]
