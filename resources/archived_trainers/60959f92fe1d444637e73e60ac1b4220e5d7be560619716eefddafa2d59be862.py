"""Summarize the pre-specified ESC transfer with class-paired uncertainty."""
import csv
import gzip
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from .common import atomic_write, file_hash, save_json


def completed(root, profile):
    cells = {}
    for path in (root / "audio-prototypes" / profile).glob("esc-*/summary.json"):
        run = json.loads(path.read_text())
        n, s = run["subset"], run["shots"]
        audit = root / "checks/audio" / profile / path.parent.name / "summary.json"
        if (run["profile"] != profile or n not in (19, 27) or s not in (1, 2, 4) or not audit.is_file()
                or run["protocol_sha256"] != file_hash(Path(__file__).with_name("prototype_audio_trial.json"))
                or run["baseline_audit_sha256"] != file_hash(audit) or run["matched_baselines"] != 30
                or run["unique_recordings"] != 40*n or run["observations"] != 480*n
                or run["replayed_arm_predictions"] != 5*480*n
                or any(not (path.parent/p).is_file() or file_hash(path.parent/p) != d for p,d in run["evidence_sha256"].items())):
            continue
        cells[n, s] = run
    return cells


def verify_primary(root, run):
    import numpy as np

    folder = root / "audio-prototypes/paper/esc-27-1shot"
    decision = root / "audio-prototypes/decision.json"
    if file_hash(decision) != file_hash(folder / "summary.json"):
        raise ValueError("The primary ESC-27 decision differs from its run record")
    plot = folder / "class-gains.png"
    checksum = folder / "prediction-audit.json"
    source = {p: file_hash(folder/p) for p in ("predictions.csv.gz", "per-class.csv", "per-fold-seed.csv", "summary.json")}
    if checksum.is_file() and plot.is_file():
        previous = json.loads(checksum.read_text())
        if previous["source"] == source and previous["plot_sha256"] == file_hash(plot) and previous["implementation_sha256"] == file_hash(Path(__file__)):
            return
    arms = ("audio_only", "audio_only_prototype", "audio_text", "audio_text_prototype", "prototype")
    recordings, class_counts, fold_counts = defaultdict(dict), Counter(), Counter()
    with gzip.open(folder / "predictions.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            role = (int(row["seed"]), int(row["train_fold"]))
            label, own_fold = int(row["label"]), int(row["file_fold"])
            members = recordings[row["file"]]
            if role in members or own_fold == role[1]:
                raise ValueError("Repeated or training-fold observation in primary ESC-27 predictions")
            members[role] = (row["category"], label, own_fold)
            for arm in arms:
                correct = int(row[arm]) == label
                class_counts[row["category"], arm] += correct
                fold_counts[role, arm] += correct
    categories = Counter()
    for name, members in recordings.items():
        identities = set(members.values())
        if len(identities) != 1:
            raise ValueError(f"ESC-27 label or original fold changed for {name}")
        category, _, own_fold = identities.pop()
        if set(members) != {(s,f) for s in range(3) for f in range(1,6) if f != own_fold}:
            raise ValueError(f"ESC-27 held-out repetition roster differs for {name}")
        categories[category] += 1
    if len(categories) != 27 or set(categories.values()) != {40}:
        raise ValueError("ESC-27 primary evaluation has the wrong unique recording counts")
    with (folder / "per-fold-seed.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if fold_counts[(int(r["seed"]), int(r["fold"])), r["arm"]] != int(r["correct"]) or int(r["n_test"]) != 864:
                raise ValueError("ESC-27 fold and seed accuracy differs from the raw prediction file")
    with (folder / "per-class.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    gains = []
    for r in rows:
        counts = [class_counts[r["category"], arm] for arm in arms]
        if any(not math.isclose(float(r[a]), 100*n/480, abs_tol=1e-10) for a,n in zip(arms, counts)):
            raise ValueError("ESC-27 class accuracy differs from individual predictions")
        gains.append(100*(counts[3]-counts[2])/480)
    values = np.array(gains)
    ix = np.random.default_rng(2025).integers(0, 27, (20000, 27))
    ci = np.percentile(values[ix].mean(axis=1), [2.5, 97.5])
    if (not math.isclose(values.mean(), run["gain_pp"], abs_tol=1e-10) or not np.allclose(ci, run["class_bootstrap_95_pp"], atol=1e-10, rtol=0)
            or (values.mean() >= 1. and ci[0] > 0) != run["criterion_met"]):
        raise ValueError("ESC-27 gain, interval or decision differs from individual predictions")
    os.environ.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    order = np.argsort(values, kind="stable")
    fig = Figure(figsize=(8.0, 7.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.barh(range(27), values[order], color=["#297775" if x >= 0 else "#a05235" for x in values[order]])
    ax.set_yticks(range(27), [rows[i]["category"].replace("_", " ") for i in order], fontsize=9)
    ax.axvline(0, color="#454545", lw=.8)
    ax.axvline(values.mean(), color="#423c65", lw=1.4, ls="--", label=f"27-class mean {values.mean():+.2f} pp")
    ax.set(title="Adding the acoustic prototype to UML on one-shot ESC-27", xlabel="Change in held-out accuracy (percentage points)")
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", frameon=False)
    atomic_write(plot, lambda p:fig.savefig(p, format="png", dpi=150))
    save_json(checksum, dict(source=source, plot_sha256=file_hash(plot), implementation_sha256=file_hash(Path(__file__)),
              distinct_files=len(recordings), repeated_decisions_per_file=12, class_counts=len(categories), matched_arm_predictions=5*12*len(recordings),
              mean_gain_pp=float(values.mean()), bootstrap_95_pp=ci.tolist(), criterion_met=run["criterion_met"]))


def report_lines(root):
    cells = {profile: completed(root, profile) for profile in ("paper", "pilot")}
    runs = [run for group in cells.values() for run in group.values()]
    if not runs:
        return []
    lines = ["## Transfer of the support-prototype readout to ESC sound recordings", "",
             "The protocol fixed ESC-27 one-shot with validation-selected AudioCLIP checkpoints as the primary comparison. "
             "Each support fold and its three optimizer seeds reuse the same labeled recordings. Each recording appears in "
             "four held-out fold rotations per seed. Percentile intervals resample complete classes across 20,000 draws, "
             "preserving repeated predictions for every recording. They measure class-mix uncertainty conditional on the fitted classifiers.", ""]
    if (27, 1) in cells["paper"]:
        primary = cells["paper"][27, 1]
        verify_primary(root, primary)
        lo, hi = primary["class_bootstrap_95_pp"]
        outcome = "met" if primary["criterion_met"] else "missed"
        lines += [f"The primary gain was {primary['gain_pp']:+.2f} percentage points (95% interval {lo:+.2f} to {hi:+.2f}). "
                  f"It {outcome} the pre-specified threshold of at least +1.00 point with a positive lower bound. "
                  f"{primary['positive_classes']} of 27 classes improved across {primary['unique_recordings']:,} unique recordings. "
                  "[Primary decision](audio-prototypes/decision.json) · "
                  "[Per-class results](audio-prototypes/paper/esc-27-1shot/per-class.csv) · "
                  "[Per-recording predictions](audio-prototypes/paper/esc-27-1shot/predictions.csv.gz) · "
                  "[Independent count and interval check](audio-prototypes/paper/esc-27-1shot/prediction-audit.json)", "",
                  "![Class-specific changes on ESC-27](audio-prototypes/paper/esc-27-1shot/class-gains.png)", ""]
    lines += ["| Selection | ESC classes | Shots | Audio only | Audio + prototype | UML | UML + prototype | Prototype | Paired gain in pp (95% interval) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for profile, records in cells.items():
        for (n, shots), r in sorted(records.items()):
            prefix = f"audio-prototypes/{profile}/esc-{n}-{shots}shot"
            means = r["mean_test_pct"]
            values = " | ".join(f"{means[m]:.2f}" for m in ("audio_only", "audio_only_prototype", "audio_text", "audio_text_prototype", "prototype"))
            lo, hi = r["class_bootstrap_95_pp"]
            selection = "Validation grid" if profile == "paper" else "Fixed settings"
            lines.append(f"| [{selection}]({prefix}/per-fold-seed.csv) | {n} | {shots} | {values} | {r['gain_pp']:+.2f} ({lo:+.2f}, {hi:+.2f}) |")
    overlap = runs[0]["overlap_classes"]
    lines += ["", f"ESC-19 and ESC-27 share {overlap} sound categories. All classifiers use identical held-out files within each row. "
              "The audio-only combination and prototype-only columns isolate what the shared readout can do without unpaired text. "
              "[Time-stamped protocol](../../reproduction/prototype_audio_trial.json)", ""]
    return lines
