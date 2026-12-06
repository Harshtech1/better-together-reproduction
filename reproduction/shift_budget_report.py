"""Rebuild class and image-weighted transfer accuracies from the higher-shot held-out decisions."""
import json
from pathlib import Path

import numpy as np
import torch

from .audio_prototypes import prediction_hash
from .common import file_hash, run_lock, save_json
from .report import write_csv
from .shift_budget_inputs import rows, target_name
from .shift_budgets import completed


def measure(folder):
    out = folder / "class-scores"
    with run_lock(folder), run_lock(out):
        marker = out / "summary.json"
        meta = json.loads((folder / "summary.json").read_text())
        identity = dict(source=file_hash(folder / "summary.json"), implementation=file_hash(Path(__file__)))
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["identity"] == identity and all((out / p).is_file() and file_hash(out / p) == h for p, h in old["files"].items()):
                return old["methods"]
        decisions = torch.load(folder / "decisions.pt", map_location="cpu", mmap=True, weights_only=True)
        labels = decisions["y"].numpy()
        classes, y = np.unique(labels, return_inverse=True)
        counts = np.bincount(y)
        per_run = {(int(r["seed"]),r["method"]): r for r in rows(folder / "per-run.csv") if r["label_space"] == "domain"}
        results, categories = {}, []
        for effect in meta["comparison"]:
            if effect["label_space"] != "domain":
                continue
            arm = effect["method"]
            correct = []
            for seed in (1, 2, 3):
                r = per_run[seed, arm]
                p = decisions["predictions"][f"{seed}/{arm}/domain"]
                hits = p.numpy() == labels
                if prediction_hash(p) != r["prediction_sha256"] or int(hits.sum()) != int(r["correct"]) or len(hits) != int(r["images"]):
                    raise ValueError("The higher-shot decisions disagree with their selected checkpoint")
                correct.append(np.bincount(y, weights=hits, minlength=len(classes)))
            hits = np.mean(correct, axis=0)
            pooled, by_class = 100*hits.sum()/counts.sum(), 100*hits/counts
            np.testing.assert_allclose(pooled, effect["mean_pct"], atol=1e-10)
            categories.extend(dict(method=arm, imagenet_class=int(c), images=int(counts[i]),
                              mean_pct=float(by_class[i]), **{f"seed_{j+1}_correct":int(v[i]) for j,v in enumerate(correct)})
                              for i, c in enumerate(classes))
            results[arm] = dict(macro_pct=float(by_class.mean()), **effect)
        write_csv(out / "per-class.csv", categories, list(categories[0]))
        save_json(marker, dict(identity=identity, methods=results, files={"per-class.csv":file_hash(out / "per-class.csv")}))
        return results


def report_lines(root, refs, names):
    base = root / "imagenet-shifts/dino/supplemental-budgets"
    plan = base / "plan/summary.json"
    if not plan.is_file():
        return []
    meta = json.loads(plan.read_text())
    if any(file_hash(plan.parent / p) != sha for p, sha in meta["files"].items()):
        raise ValueError("The source and held-out rosters for the higher-shot study changed")
    lines = ["### Higher-shot DINOv2 transfer with supplemental ImageNetV2 photographs", "",
             "Each of three seeds trains on exactly the stated number of distinct images in all 1,000 classes. "
             "Independent photos enter training and validation first. For a class with too few independent photos, a fixed reserve "
             "from matched-frequency ImageNetV2 fills the remaining slots. All three seeds share the same test set at each budget. "
             "ImageNet-A, ImageNet-R and ImageNet-Sketch retain their full test archives.", "",
             "| Shots | Training images | Validation images | Matched photos in training | Matched photos in validation | Matched photos held out | Classes short on validation |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for b in meta["budgets"]:
        lines.append("| " + " | ".join(f"{b[key]:,}" for key in
                     ("shots","train","validation","matched_train","matched_validation","matched_test","short_validation_classes")) + " |")
    lines += ["", f"At 16 shots, {meta['classes_with_full_sixteen_shot_budget']:,} of 1,000 classes can supply "
              "16 training photos, four validation photos and a distinct matched-frequency test photo. "
              "[Design](../../reproduction/shift_budget_protocol.json) · "
              "[Per-class image availability](imagenet-shifts/dino/supplemental-budgets/plan/per-class.csv) · "
              "[Held-out candidate IDs](imagenet-shifts/dino/supplemental-budgets/plan/test-ids.json)", ""]
    data = []
    for profile in ("pilot", "paper"):
        for (domain, k), (folder, result) in sorted(completed(base, profile).items()):
            paper_domain = "imagenetv2" if domain == target_name(k) else domain
            methods = measure(folder)
            for arm, local in methods.items():
                ref = refs[k, paper_domain, arm]
                paper = float(ref["paper_pct_approx"])
                data.append(dict(profile=profile, shots=k, domain=domain, paper_domain=paper_domain,
                                 figure=ref["figure"], images=result["images"], paper_pct=paper,
                                 difference_from_paper_pp=local["mean_pct"]-paper, **local,
                                 per_run=(folder / "per-run.csv").relative_to(root).as_posix(),
                                 per_class=(folder / "class-scores/per-class.csv").relative_to(root).as_posix()))
    if data:
        write_csv(base / "figure-comparison.csv", data, list(data[0]))
        lines += ["The GB10 columns give the image-weighted and class-weighted means over three optimizer seeds. "
                  "Target labels enter only for scoring. The paper column records the corresponding v1 bar.", "",
                  "| Settings | Shots | Domain | Method | Paper | GB10, by image | GB10, by class | Gain over image only (points) |",
                  "|---|---:|---|---|---:|---:|---:|---:|"]
        for r in data:
            label = "Fixed" if r["profile"] == "pilot" else "Validation grid"
            lines.append(f"| {label} | {r['shots']} | {names[r['paper_domain']]} | {r['method']} | {r['paper_pct']:.1f}% | "
                         f"[{r['mean_pct']:.2f}%]({r['per_run']}) | [{r['macro_pct']:.2f}%]({r['per_class']}) | {r['gain_pp']:+.2f} |")
        lines += ["", "[Higher-shot figure comparisons and seed ranges](imagenet-shifts/dino/supplemental-budgets/figure-comparison.csv)", ""]
    return lines
