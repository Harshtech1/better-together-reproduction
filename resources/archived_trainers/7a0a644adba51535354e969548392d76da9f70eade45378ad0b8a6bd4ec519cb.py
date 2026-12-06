"""Summarize the fixed image-prototype trial and draw paired one-shot effects."""
import csv
import json
import os
import statistics

import numpy as np

from .common import atomic_write, file_hash
from .coverage import PUBLIC_VISION
from .prototypes import PROTOCOL, SEEDS, source_report

DATASET_NAMES = {"oxford_pets": "Oxford Pets", "dtd": "DTD", "caltech101": "Caltech101", "oxford_flowers": "Oxford Flowers",
                 "ucf101": "UCF101", "fgvc_aircraft": "FGVC Aircraft", "stanford_cars": "Stanford Cars",
                 "food101": "Food101", "sun397": "SUN397"}


def paired_summary(cells, comparator):
    diffs = np.array([c["uml_init_prototype"] - c[comparator] for c in cells])
    diffs[np.abs(diffs) < 1e-10] = 0  # Equal total correct across seeds can round differently.
    draws = np.random.default_rng(2025).choice(diffs, (20000, len(diffs)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return dict(change_pp=float(diffs.mean()), lower_95_pp=float(low), upper_95_pp=float(high),
                datasets_improved=int((diffs > 0).sum()))


def plot_one_shot(root, rows, primary):
    os.environ.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = sorted((r for r in rows if r["profile"] == "pilot" and r["shots"] == 1), key=lambda r: r["gain_over_uml_pp"], reverse=True)
    fig = Figure(figsize=(7.4, 5.0), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.axvline(0, color="#777", lw=.9)
    for i, row in enumerate(rows):
        with (root / "prototypes" / row["per_seed"]).open(newline="") as f:
            scores = {(int(r["seed"]), r["arm"]): float(r["test_pct"]) for r in csv.DictReader(f)}
        deltas = [scores[s, "uml_init_prototype"] - scores[s, "uml_init"] for s in SEEDS]
        ax.scatter(deltas, [i-.13, i, i+.13], s=19, color="#9da8b0", label="Official seed" if i == 0 else None, zorder=2)
        ax.scatter(row["gain_over_uml_pp"], i, s=41, color="#185773", marker="D",
                   label="Mean over three seeds" if i == 0 else None, zorder=3)
    i = len(rows)
    ax.axhline(i-.5, color="#c5cbd0", lw=.8)
    m = primary["change_pp"]
    ax.errorbar(m, i, xerr=[[m-primary["lower_95_pp"]], [primary["upper_95_pp"]-m]],
                fmt="D", color="#934816", capsize=4, label="Nine-dataset mean and 95% bootstrap interval")
    ax.set(yticks=range(i+1), yticklabels=[DATASET_NAMES[r["dataset"]] for r in rows] + ["All nine datasets"],
           xlabel="Change in test accuracy (percentage points)", title="Adding image prototypes to one-shot UML")
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.16)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(.50, -.17), frameon=False, fontsize=8, ncols=2)
    atomic_write(root / "prototypes" / "one-shot.png", lambda p: fig.savefig(p, format="png", dpi=180))


def report_lines(root):
    from .report import write_csv

    directory = root / "prototypes"
    lines = []
    macro_rows, dataset_rows = [], []
    for profile in ("pilot", "paper"):
        for shot in (1, 2, 4):
            cells = []
            for dataset in PUBLIC_VISION:
                folder = directory / profile / dataset / f"{shot}shot"
                if not (folder / "summary.json").is_file():
                    continue
                run = json.loads((folder / "summary.json").read_text())
                inputs = run["inputs"]
                if ((inputs["dataset"], inputs["shots"], inputs["profile"]) != (dataset, shot, profile)
                        or inputs["protocol_sha256"] != file_hash(PROTOCOL) or run["seeds"] != list(SEEDS)
                        or inputs["source_report_sha256"] != file_hash(source_report(root, dataset, shot, profile))):
                    raise ValueError(f"Prototype evidence disagrees with its inputs in {folder}")
                means = run["mean_test_pct"]
                cells.append(means)
                dataset_rows.append(dict(profile=profile, shots=shot, dataset=dataset, **means,
                                         gain_over_uml_pp=means["uml_init_prototype"] - means["uml_init"],
                                         per_seed=str((folder / "per-seed.csv").relative_to(directory))))
            if len(cells) != len(PUBLIC_VISION):
                if cells:
                    lines.append(f"| {profile} | {shot} | {len(cells)}/9 | — | — | — | — | — |")
                continue
            macro = {arm: statistics.mean(c[arm] for c in cells) for arm in cells[0]}
            for comparator in cells[0]:
                if comparator != "uml_init_prototype":
                    result = paired_summary(cells, comparator)
                    macro_rows.append(dict(profile=profile, shots=shot, comparator=comparator,
                                           combined_pct=macro["uml_init_prototype"], comparator_pct=macro[comparator], **result))
            delta = next(r for r in macro_rows if (r["profile"], r["shots"], r["comparator"]) == (profile, shot, "uml_init"))
            lines.append(f"| {profile} | {shot} | 9/9 | {macro['uml_init']:.2f}% | {macro['prototype']:.2f}% | "
                         f"{macro['unimodal_prototype']:.2f}% | {macro['uml_init_prototype']:.2f}% | "
                         f"{delta['change_pp']:+.2f} [{delta['lower_95_pp']:+.2f}, {delta['upper_95_pp']:+.2f}] |")
    if not dataset_rows:
        return []
    fields = list(dict.fromkeys(k for row in dataset_rows for k in row))
    write_csv(directory / "datasets.csv", dataset_rows, fields)
    links = "[Dataset scores](prototypes/datasets.csv) · [Trial protocol](../../reproduction/prototype_trial.json)"
    if macro_rows:
        write_csv(directory / "comparisons.csv", macro_rows, list(macro_rows[0]))
        links += " · [Paired comparisons against every control](prototypes/comparisons.csv)"
    for profile in ("pilot", "paper"):
        verified = root / "checks" / "prototypes" / profile / "summary.json"
        if verified.is_file():
            audit = json.loads(verified.read_text())
            detail = verified.parent.relative_to(root) / "per-dataset-shot.csv"
            links += f" · [{audit['predictions']:,} checked {profile} predictions]({detail})"
    primary = next((r for r in macro_rows if (r["profile"], r["shots"], r["comparator"]) == ("pilot", 1, "uml_init")), None)
    decision = []
    if primary:
        passed = primary["change_pp"] >= 1 and primary["lower_95_pp"] > 0
        plot_one_shot(root, dataset_rows, primary)
        decision = ["", f"One-shot accuracy improved on {primary['datasets_improved']} of the nine datasets. The "
                    f"{primary['change_pp']:+.2f}-point mean gain {'met' if passed else 'fell short of'} the preset "
                    "criterion of at least one point and a positive lower bootstrap bound.", "",
                    "![One-shot accuracy changes by dataset and seed](prototypes/one-shot.png)"]
    return ["", "## Image prototypes with text-initialized UML", "",
            "The class prototypes use only labeled images from the official support split. Each test image receives two "
            "equally weighted scores after centering and normalizing each score vector across classes. The primary endpoint "
            "uses the one-shot fixed-settings UML checkpoint and the same three seeds on all nine datasets. The interval "
            "resamples datasets after pairing methods by split. This experiment was designed after the original baseline scores were known.", "",
            "| Profile | Shots | Datasets | UML | Prototype alone | Image-only classifier + prototype | UML + prototype | Gain over UML in pp [95% interval] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|", *lines, *decision, "", links, ""]
