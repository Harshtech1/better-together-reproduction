"""Build comparison tables from completed multi-seed runs, including unfavorable results."""
import csv
import hashlib
import json
import os
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .common import OUT, ROOT, atomic_write, file_hash, fingerprint, save_json, status
from .coverage import CLIP_ENCODERS, CLIP_SHOTS, PROBE_METHODS, PUBLIC_VISION, clip_cells, project_counts

TABLE1 = {"mustard": (59.66, 63.28), "mimic": (55.16, 57.10), "mosei": (70.62, 71.98),
          "mosi": (56.17, 58.16), "ur_funny": (56.99, 57.34)}
VISION_ORDER = ["stanford_cars","sun397","fgvc_aircraft","dtd","ucf101","food101","oxford_pets","oxford_flowers","caltech101"]
# Table 17, with the ImageNet column omitted. The full frozen-probe row (-1) is Table 12.
VISION_TARGETS = {
    1: [[13.18,34.15,14.09,36.60,46.74,35.18,63.51,89.62,76.66],
        [14.95,37.25,14.88,38.93,49.18,37.91,68.92,91.42,84.04],
        [16.49,41.79,15.63,42.04,52.33,42.27,73.59,93.64,84.52]],
    2: [[24.68,47.88,23.09,47.75,56.81,48.54,75.32,96.02,86.90],
        [26.93,49.65,24.29,50.99,61.67,51.77,79.44,96.90,89.80],
        [28.65,53.15,24.78,53.25,63.86,54.44,81.41,97.63,90.55]],
    4: [[38.76,57.51,32.10,59.69,67.75,60.79,83.89,98.59,93.48],
        [41.69,58.87,33.38,61.58,69.60,62.69,86.27,98.84,94.56],
        [43.17,60.89,33.86,62.43,71.13,63.88,87.36,99.17,94.96]],
    8: [[54.56,63.00,45.05,64.78,74.19,68.06,88.68,99.27,94.35],
        [56.27,64.57,45.98,66.31,75.19,69.22,89.78,99.27,95.42],
        [57.91,65.82,47.40,67.81,75.99,69.71,90.29,99.54,95.84]],
    16: [[67.96,67.35,55.89,71.36,77.92,73.24,90.73,99.63,96.43],
         [69.42,68.50,58.54,72.24,78.69,73.80,91.87,99.72,96.63],
         [70.32,69.19,58.74,73.17,79.58,74.51,92.47,99.82,96.80]],
    -1: [[77.48,70.72,66.28,78.25,82.64,84.39,94.29,99.62,97.00],
         [78.45,71.53,67.33,78.70,83.51,84.67,94.70,99.82,97.11],
         [78.58,72.24,67.50,79.51,83.57,84.74,94.78,99.89,97.15]],
}
LABELS = {"unimodal":"Target only","uml":"UML","uml_init":"Text-initialized UML",
          "trimmed":"Trimmed text initialization","capacity_control":"Image only, matched projection"}
FULL_TARGETS = [[79.45,66.20,66.99,72.16,83.18,80.65,90.67,99.18,95.45],
                [84.87,66.72,71.54,74.14,84.77,81.16,91.87,99.55,97.03],
                [86.39,66.03,73.44,74.27,84.69,81.97,91.72,99.82,97.60]]
# Percent improvements printed above the audio-plus-text bars in v1 Figure 38.
AUDIO_RELATIVE_GAIN = {19: {1: 23.2, 2: 31.0, 4: 1.3}, 27: {1: 63.6, 2: 30.6, 4: 20.2}}


def reference(dataset, method, shots, regime=None):
    if regime=="full fine-tuning" and dataset in VISION_ORDER:
        return FULL_TARGETS[("unimodal","uml","uml_init").index(method)][VISION_ORDER.index(dataset)]
    if dataset in TABLE1 and method in ("unimodal","uml"):
        return TABLE1[dataset][int(method == "uml")]
    if dataset in VISION_ORDER and shots in VISION_TARGETS and method in ("unimodal","uml","uml_init"):
        return VISION_TARGETS[shots][("unimodal","uml","uml_init").index(method)][VISION_ORDER.index(dataset)]


def write_csv(path, rows, keys):
    def write(target):
        with target.open("w", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=keys)
            out.writeheader()
            out.writerows(rows)
    atomic_write(path, write)


def leave_one_seed_out(rows, seeds):
    """Re-select each configuration on the other training seeds, on the same validation examples."""
    folds = []
    for method in ("unimodal", "uml"):
        settings = sorted((r for r in rows if r["method"] == method),
                          key=lambda r: (r["lr"], r["zdim"], r["warm_epochs"]))
        for omitted in seeds:
            training_keys = [f"seed_{s}_validation_pct" for s in seeds if s != omitted]
            options = [row for row in settings if all(row[key] is not None for key in training_keys)]
            scores = [st.mean(row[key] for key in training_keys) for row in options]
            best = max(scores)
            tied = [i for i, value in enumerate(scores) if abs(value - best) < 1e-10]
            row = options[tied[0]]
            folds.append(dict(method=method, omitted_seed=omitted, lr=row["lr"], zdim=row["zdim"],
                              warm_epochs=row["warm_epochs"], warm_modality=row["warm_modality"],
                              selection_mean_validation_pct=scores[tied[0]], omitted_seed_validation_pct=row[f"seed_{omitted}_validation_pct"],
                              tied_configurations=len(tied), same_as_all_seed_selection=row["selected"]))
    return folds


def multibench_grid(run, path):
    winners = {r["method"]: r["config"] for r in run["records"]}
    seeds = sorted({r["seed"] for r in run["records"]})
    direction = path.stem.split("-")[2]
    warmup = "y" if direction == "release" else direction
    warm_values = {0,31,51,71} if direction == "release" else {0,30,50,70}
    settings = ("method", "lr", "zdim", "warm_epochs", "warm_modality")
    groups = defaultdict(dict)
    for vfile in (OUT/"multibench"/"candidates").glob("*/validation.json"):
        data = json.loads(vfile.read_text())
        c = data["config"]
        selected = winners.get(c["method"])
        if (selected is None or c["seed"] not in seeds or c["warm_modality"] not in ("none", warmup)
                or c["warm_epochs"] not in warm_values or
                any(c[k]!=selected[k] for k in ("dataset","epochs","environment","batch_size","data_sha256","implementation"))):
            continue
        groups[tuple(c[k] for k in settings)][c["seed"]] = data["validation_pct"]
    for candidate in run.get("nonfinite_candidates", []):
        failure = json.loads((OUT / "multibench/candidates" / candidate / "nonfinite.json").read_text())
        c = failure["config"]
        winner = winners[c["method"]]
        key = tuple(c[k] for k in settings)
        if (fingerprint(c) != candidate or failure["status"] != "nonfinite" or c["seed"] not in seeds
                or c["warm_epochs"] not in warm_values or c["warm_modality"] not in ("none", warmup)
                or any(c[k] != winner[k] for k in ("dataset","epochs","environment","batch_size","data_sha256","implementation"))
                or c["seed"] in groups[key]):
            raise ValueError(f"Invalid numerical-failure record for {candidate}")
        groups[key][c["seed"]] = None
    rows = []
    for key,scores in sorted(groups.items()):
        if set(scores) != set(seeds):
            continue
        method = key[0]
        chosen = key==tuple(winners[method][k] for k in settings)
        failed = [s for s in seeds if scores[s] is None]
        row = dict(zip(settings,key)) | dict(mean_validation_pct=None if failed else st.mean(scores.values()), selected=chosen)
        if run.get("nonfinite_candidates"):
            row["nonfinite_seeds"] = " ".join(map(str, failed))
        row.update({f"seed_{s}_validation_pct": scores[s] for s in seeds})
        rows.append(row)
    lines = []
    for method, count in (("unimodal",12), ("uml",48)):
        options = [r for r in rows if r["method"]==method]
        chosen = [r for r in options if r["selected"]]
        valid = [r for r in options if r["mean_validation_pct"] is not None]
        if (len(options)!=count or len(chosen)!=1 or chosen[0] not in valid or
                abs(chosen[0]["mean_validation_pct"]-max(r["mean_validation_pct"] for r in valid))>1e-9):
            raise ValueError(f"The selected {method} run disagrees with the saved validation grid in {path}")
        best = chosen[0]
        lines.append(f"| {LABELS[method]} | {count} | {best['lr']:g} | {best['zdim']} | {best['warm_epochs']} | {best['mean_validation_pct']:.2f}% |")
    csv_path = path.with_name(path.stem+"-validation-grid.csv")
    write_csv(csv_path, rows, list(rows[0]))
    result = ["", "| Method | Configurations | Learning rate | Width | Warmup epochs | Mean validation |",
              "|---|---:|---:|---:|---:|---:|", *lines, "",
              f"[Complete validation grid across {len(seeds)} seeds]({csv_path.relative_to(OUT)})"]
    if run.get("nonfinite_candidates"):
        eligible_count = sum(r["mean_validation_pct"] is not None for r in rows)
        result += ["", f"The logistic probe rejected non-finite embeddings in {len(run['nonfinite_candidates'])} seeded fits. "
                   f"{eligible_count} of {len(rows)} configurations had valid scores on every seed and entered model selection. "
                   "The grid CSV identifies the affected seeds."]
    if len(seeds) >= 3:
        folds = leave_one_seed_out(rows, seeds)
        sensitivity = path.with_name(path.stem+"-validation-seed-sensitivity.csv")
        write_csv(sensitivity, folds, list(folds[0]))
        result.extend(["", "Each repeat omits one training seed when selecting hyperparameters and then scores the chosen "
                       "configuration on that seed's model. Only the other seeds determine eligibility and selection. "
                       "All models use the same validation examples. "
                       "Ties follow the original grid order.", "",
                       "| Method | Repeats choosing the full-grid winner | Mean validation accuracy on omitted seeds |",
                       "|---|---:|---:|"])
        for method in ("unimodal", "uml"):
            selected = [fold for fold in folds if fold["method"] == method]
            matches = sum(fold["same_as_all_seed_selection"] for fold in selected)
            finite = [f["omitted_seed_validation_pct"] for f in selected if f["omitted_seed_validation_pct"] is not None]
            score = f"{st.mean(finite):.2f}%" if len(finite) == len(selected) else f"— ({len(finite)}/{len(selected)} finite)"
            result.append(f"| {LABELS[method]} | {matches}/{len(selected)} | {score} |")
        result.extend(["", f"[Per-seed choices, scores and ties]({sensitivity.relative_to(OUT)})"])
    return result


def one_shot_comparison(records, profile):
    """Paired differences across seeds, then one equally weighted vote per dataset."""
    import numpy as np
    grouped = defaultdict(dict)
    for row in records:
        if row["profile"] != profile or row["shots"] != 1 or row["dataset"] not in VISION_ORDER:
            continue
        if row["method"] in ("trimmed","uml_init"):
            key = (row["dataset"],row["method"])
            config = json.loads(row["configuration"])
            config.pop("method")
            evidence = (row["test_pct"], config)
            previous=grouped[key].get(row["seed"])
            if previous is not None and previous != evidence:
                raise ValueError(f"Conflicting 1-shot records for {key}, seed {row['seed']}")
            grouped[key][row["seed"]]=evidence
    deltas=[]
    for ds in VISION_ORDER:
        base, trial=grouped[ds,"uml_init"],grouped[ds,"trimmed"]
        if set(base)==set(trial)=={1,2,3}:
            if any(base[s][1] != trial[s][1] for s in (1,2,3)):
                raise ValueError(f"The comparison for {ds} has mismatched training configurations")
            deltas.append(st.mean(trial[s][0]-base[s][0] for s in (1,2,3)))
    if len(deltas)!=len(VISION_ORDER):
        return dict(datasets=len(deltas))
    draws=np.random.default_rng(2025).choice(deltas,(20000,len(deltas)),replace=True).mean(axis=1)
    lo,hi=np.percentile(draws,[2.5,97.5])
    mean=st.mean(deltas)
    return dict(datasets=len(deltas),delta=mean,lower=lo,upper=hi,improved=bool(mean>=1 and lo>0))


def plot_table1_readout(root):
    paths = [root/"table1-readout"/ds/"summary.json" for ds in ("oxford_pets","mustard")]
    if not all(p.is_file() for p in paths):
        return []
    dest = root/"table1-readout/comparison.png"
    if not dest.exists() or dest.stat().st_mtime_ns < max(p.stat().st_mtime_ns for p in [*paths,Path(__file__)]):
        os.environ.setdefault("MPLCONFIGDIR",str(root/"matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes = plt.subplots(1,2,figsize=(10,3.3),sharex=True,sharey=True)
        fig.subplots_adjust(left=.18,right=.97,bottom=.31,top=.74,wspace=.13)
        for ax,path,label,color in zip(axes,paths,("Oxford Pets","MUStARD"),("#12665a","#3d5a98"),strict=True):
            study = json.loads(path.read_text())
            comparisons = study["results"]["comparisons"]
            ax.axvline(0,color="#8a8a8a",linewidth=1)
            for y,arm in enumerate(("unimodal_raw","raw","uml")):
                row = comparisons[arm]
                lo,hi = row["item_interval_pp"]
                delta = row["gain_pp"]
                ax.errorbar(delta,y,xerr=[[delta-lo],[hi-delta]],fmt="o",color=color,capsize=4,markersize=5)
                ax.annotate(f"{delta:+.2f}",(delta,y),xytext=(0,8),textcoords="offset points",ha="center",fontsize=9)
            ax.set_title(f"{label}   ·   {study['sizes']['test']:,} test items",fontsize=11)
            ax.set_yticks([0,1,2],["Target + raw","Raw visual probe","Original UML"])
            ax.set_ylim(-.5,2.65)
            ax.grid(axis="x",alpha=.17)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.tick_params(axis="y",length=0)
        fig.suptitle("Accuracy change from blending UML with the original visual features",fontsize=13,y=.96)
        fig.supxlabel("Blend minus comparator (percentage points)",y=.115,fontsize=10)
        fig.text(.5,.035,"95% paired item-bootstrap intervals, three trained seeds per dataset",ha="center",fontsize=9)
        atomic_write(dest,lambda p:fig.savefig(p,format="png",dpi=175))
        plt.close(fig)
    return ["[Paired gains against all three comparators](table1-readout/comparison.png)", ""]


def plot_fewshot_gains(rows, profile):
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["Stanford Cars","SUN397","FGVC Aircraft","DTD","UCF101","Food101","Oxford Pets","Oxford Flowers","Caltech101"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5,5.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.15, right=.99, bottom=.23, top=.84, wspace=.10)
    for ax, shot in zip(axes, (1,2,4)):
        panel = {r["dataset"]:r for r in rows if r["shots"]==shot and r["profile"]==profile}
        ys = range(len(VISION_ORDER))
        ax.axvline(0, color="#939393", linewidth=.9)
        ax.errorbar([panel[ds]["local_gain_pp"] for ds in VISION_ORDER], ys,
                    xerr=[panel[ds]["paired_seed_sd_pp"] for ds in VISION_ORDER], fmt="o",
                    color="#286c9c", ms=4, capsize=3, label="Local gain ± 1 paired seed SD")
        ax.scatter([panel[ds]["paper_gain_pp"] for ds in VISION_ORDER], ys, marker="D", s=20,
                   color="#b2532f", label="Published gain", zorder=3)
        ax.set(title=f"{shot}-shot", yticks=ys, yticklabels=names)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.supxlabel("Text-initialized UML gain over image-only accuracy (percentage points)", y=.11)
    fig.suptitle(f"Few-shot image classification across nine datasets · {profile}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5,.005), ncols=2, frameon=False)
    path = OUT/f"table2-fewshot-{profile}.png"
    atomic_write(path, lambda p: fig.savefig(p, format="png", dpi=170))
    plt.close(fig)
    return path.name


def capacity_controls(groups):
    methods = ("unimodal", "capacity_control", "uml", "uml_init")
    paired = []
    for profile in ("pilot", "paper"):
        for ds in VISION_ORDER:
            cells = {m: groups["1-shot", profile, ds, m] for m in methods}
            if any(set(cell) != {1, 2, 3} for cell in cells.values()):
                continue
            for seed in (1, 2, 3):
                scores = {m+"_pct": cells[m][seed] for m in methods}
                paired.append(dict(dataset=ds, profile=profile, seed=seed, **scores,
                                   initialized_minus_matched_pp=cells["uml_init"][seed]-cells["capacity_control"][seed]))
    if not paired:
        return []
    write_csv(OUT/"capacity_control_1shot.csv", paired, list(paired[0]))
    lines = ["### One-shot image-only control with a matched projection", "",
             "The control trains the same image projection and classifier dimensions as UML using images alone. "
             "Every comparison pairs methods on the same split and seed. A macro-average requires all nine datasets.", "",
             "| Profile | Datasets | Image only | Image only with projection | UML | Text-initialized UML | Initialized gain over matched control (pp) | Datasets improved |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for profile in ("pilot", "paper"):
        subset = [r for r in paired if r["profile"] == profile]
        completed = len({r["dataset"] for r in subset})
        if not completed:
            continue
        if completed < len(VISION_ORDER):
            lines.append(f"| {profile} | {completed}/9 | — | — | — | — | — | — |")
            continue
        values = " | ".join(f"{st.mean(r[m+'_pct'] for r in subset):.2f}%" for m in methods)
        gain = st.mean(r["initialized_minus_matched_pp"] for r in subset)
        improved = sum(st.mean(r["initialized_minus_matched_pp"] for r in subset if r["dataset"]==ds)>0 for ds in VISION_ORDER)
        lines.append(f"| {profile} | {completed}/9 | {values} | {gain:+.2f} | {improved}/9 |")
    return ["", *lines, "", "[Matched accuracies and differences for every seed](capacity_control_1shot.csv)", ""]


def table2(records):
    import numpy as np
    groups = defaultdict(dict)
    published = {"1-shot": (45.52,51.36), "2-shot": (56.33,60.85),
                 "4-shot": (65.84,68.53), "full fine-tuning": (81.54,83.99)}
    for row in records:
        if (row["dataset"] not in VISION_ORDER or row["regime"] not in published or
                row["method"] not in ("unimodal","uml","uml_init","capacity_control") or row["seed"] not in (1,2,3)):
            continue
        if row["regime"] != "full fine-tuning":
            methods = "unimodal_uml_uml_init" + ("_trimmed_capacity_control" if row["shots"] == 1 else "")
            canonical = f"{row['dataset']}-{row['shots']}shot-{row['profile']}-12800-{methods}-1_2_3"
            if row["run"] != canonical:
                continue
        key = (row["regime"], row["profile"], row["dataset"], row["method"])
        previous = groups[key].get(row["seed"])
        if previous is not None and previous != row["test_pct"]:
            raise ValueError(f"Conflicting Table 2 runs for {key}, seed {row['seed']}")
        groups[key][row["seed"]] = row["test_pct"]
    lines = ["## Table 2 averages", "",
             "Each dataset has equal weight. Local means appear after all nine datasets finish on the three official seeds. Gains are differences in test accuracy, in percentage points.", "",
             "| Regime | Profile | Completed | Local image only | Local initialized UML | Local gain | Published image only | Published initialized UML | Published gain |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    rows, dataset_rows = [], []
    for regime, (paper_image, paper_uml) in published.items():
        for profile in ("pilot","paper"):
            complete = [ds for ds in VISION_ORDER if all(set(groups[regime,profile,ds,method]) == {1,2,3}
                                                         for method in ("unimodal","uml_init"))]
            if not complete and profile == "paper":
                continue
            values = ["Pending"] * 3
            if len(complete) == 9:
                image = [st.mean(groups[regime,profile,ds,"unimodal"].values()) for ds in complete]
                uml = [st.mean(groups[regime,profile,ds,"uml_init"].values()) for ds in complete]
                mean_image, mean_uml = st.mean(image), st.mean(uml)
                gain = mean_uml - mean_image
                differences = np.subtract(uml, image)
                draws = np.random.default_rng(2025).choice(differences, (20000,9), replace=True).mean(1)
                low, high = np.percentile(draws, (2.5,97.5))
                values = [f"{mean_image:.2f}%", f"{mean_uml:.2f}%", f"{gain:+.2f}"]
                rows.append(dict(regime=regime, profile=profile, datasets=9, seeds_per_dataset=3, local_image_pct=mean_image,
                                 local_initialized_uml_pct=mean_uml, local_gain_pp=gain,
                                 paired_dataset_bootstrap_low_pp=float(low), paired_dataset_bootstrap_high_pp=float(high),
                                 datasets_improved=sum(u>i for u,i in zip(uml,image)), paper_image_pct=paper_image,
                                 paper_initialized_uml_pct=paper_uml, paper_gain_pp=paper_uml-paper_image))
                if regime != "full fine-tuning":
                    shot = int(regime.split("-")[0])
                    for ds,x,u in zip(complete,image,uml):
                        delta = [groups[regime,profile,ds,"uml_init"][s]-groups[regime,profile,ds,"unimodal"][s] for s in (1,2,3)]
                        paper_gain = reference(ds,"uml_init",shot)-reference(ds,"unimodal",shot)
                        dataset_rows.append(dict(dataset=ds, shots=shot, profile=profile, local_image_pct=x,
                                                 local_initialized_uml_pct=u, local_gain_pp=u-x, paired_seed_sd_pp=st.stdev(delta),
                                                 paper_gain_pp=paper_gain, seed1_gain_pp=delta[0],seed2_gain_pp=delta[1],seed3_gain_pp=delta[2]))
            lines.append(f"| {regime} | {profile} | {len(complete)}/9 | {' | '.join(values)} | "
                         f"{paper_image:.2f}% | {paper_uml:.2f}% | {paper_uml-paper_image:+.2f} |")
    if rows:
        write_csv(OUT / "table2_macro.csv", rows, list(rows[0]))
        lines += ["", "[Table 2 macro-averages](table2_macro.csv) · [Per-dataset accuracy and standard deviations](comparison.csv)"]
    if dataset_rows:
        write_csv(OUT/"table2_dataset_gains.csv", dataset_rows, list(dataset_rows[0]))
        lines += ["", "[Paired gains for each official split](table2_dataset_gains.csv)"]
        for profile in ("pilot","paper"):
            if sum(r["profile"]==profile for r in dataset_rows)==27:
                path = plot_fewshot_gains(dataset_rows, profile)
                lines += ["", f"![Local and published gains by dataset and shot count]({path})"]
    lines += capacity_controls(groups)
    for path in sorted((OUT / "checks" / "table2").glob("*/summary.json")):
        audit = json.loads(path.read_text())
        if not set(audit["shots"]).issubset({1,2,4}):
            continue
        if any(not (OUT/"reports"/name).is_file() or hashlib.sha256((OUT/"reports"/name).read_bytes()).hexdigest() != digest
               for name, digest in audit.get("report_sha256s", {}).items()):
            continue
        dataset = audit["datasets"][0] if len(audit["datasets"]) == 1 else f"{len(audit['datasets'])} datasets"
        shots = ", ".join(str(shot) for shot in audit["shots"])
        unit = "shot" if audit["shots"] == [1] else "shots"
        link = path.parent.relative_to(OUT) / "per-checkpoint.csv"
        lines += ["", f"The {audit['profile']} replay for {dataset} ({shots} {unit}) matched {audit['matched']} of "
                      f"{audit['checkpoints']} held-out scores across {audit['predictions']:,} individual predictions. "
                      f"[Checkpoint hashes and exact counts]({link})"]
        if "verified_selections" in audit:
            grid = path.parent.relative_to(OUT) / "validation-candidates.csv"
            lines += ["", f"Re-selecting from {audit['validation_candidates']:,} saved validation scores recovered "
                          f"all {audit['verified_selections']} choices in this search. [Validation scores and selections]({grid})"]
    return lines + [""]


def additional_probe_averages(root, profile="pilot"):
    regimes = {8: "8-shot", 16: "16-shot", -1: "Full-data probe"}
    settings = {"pilot":"fixed settings", "paper":"validation search"}[profile]
    lines = [f"## Appendix E.1 frozen-probe averages · {settings}", "",
             "Means give equal weight to the same nine public datasets in the local and published comparisons. "
             "The 8- and 16-shot references use the per-dataset entries in Table 17. Full-data references use Table 12.", "",
             "| Training images | Datasets | Local image only | Local initialized UML | Local gain (pp) | Published image only | Published initialized UML | Published gain (pp) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    numeric = []
    for shot, label in regimes.items():
        local = {method: [] for method in PROBE_METHODS}
        published = {method: st.mean(reference(ds, method, shot) for ds in VISION_ORDER) for method in PROBE_METHODS}
        for ds in VISION_ORDER:
            path = root / "reports" / f"{ds}-{shot}shot-{profile}-12800-unimodal_uml_uml_init-1_2_3.json"
            if not path.is_file():
                continue
            run = json.loads(path.read_text())
            rows = run["records"]
            if ((run["experiment"], run["shots"], run["profile"]) != (ds, shot, profile) or len(rows) != 9
                    or {(r["method"], r["seed"]) for r in rows} != {(m,s) for m in PROBE_METHODS for s in (1,2,3)}):
                raise ValueError(f"Incomplete appendix probe comparison at {path}")
            for method in PROBE_METHODS:
                local[method].append(st.mean(r["test_pct"] for r in rows if r["method"] == method))
        count = len(local["uml_init"])
        result = ["—", "—", "—"]
        if count == len(VISION_ORDER):
            means = {m: st.mean(values) for m, values in local.items()}
            result = [f"{means['unimodal']:.2f}%", f"{means['uml_init']:.2f}%", f"{means['uml_init']-means['unimodal']:+.2f}"]
            numeric.extend(dict(shots=shot, profile=profile, datasets=count, method=m, local_pct=means[m], paper_pct=published[m],
                                local_gain_pp=means[m]-means["unimodal"], paper_gain_pp=published[m]-published["unimodal"])
                           for m in PROBE_METHODS)
        lines.append(f"| {label} | {count}/9 | {' | '.join(result)} | {published['unimodal']:.2f}% | "
                     f"{published['uml_init']:.2f}% | {published['uml_init']-published['unimodal']:+.2f} |")
    if numeric:
        name = "appendix_frozen_macro.csv" if profile == "pilot" else "appendix_frozen_macro_paper.csv"
        write_csv(root / name, numeric, list(numeric[0]))
        lines += ["", f"[Mean accuracy for all three classifiers]({name})"]
    for path in sorted((root / "checks/table2").glob("*/summary.json")):
        audit = json.loads(path.read_text())
        if (audit["profile"] == profile and set(audit["shots"]).issubset(regimes) and audit["success"]
                and all(file_hash(root / "reports" / n) == sha for n,sha in audit["report_sha256s"].items())):
            link = path.parent.relative_to(root) / "per-checkpoint.csv"
            lines += ["", f"Checkpoint replay matched {audit['matched']}/{audit['checkpoints']} held-out scores across "
                      f"{audit['predictions']:,} predictions. [Exact counts and hashes]({link})"]
    return lines + [""]


def public_clip_table(cells, profile="pilot"):
    rows = []
    title = "Nine-dataset fixed-settings comparison" if profile == "pilot" else "Nine-dataset validation-selected comparison"
    lines = [f"### {title}", "",
             "Local and published accuracies each give equal weight to the same nine public datasets. "
             "Table 21 lists nine full-data benchmarks. The published few-shot average in Tables 22–23 also includes ImageNet. "
             "Each local cell uses three seeds.", "",
             "| Encoder | Shots | Local image only | Local initialized UML | Local gain (pp) | Paper image only | Paper initialized UML | Paper gain (pp) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for encoder in CLIP_ENCODERS:
        for shots in (*CLIP_SHOTS, -1):
            if any((encoder, shots, ds) not in cells for ds in PUBLIC_VISION):
                continue
            row = dict(encoder=encoder, shots=shots, datasets=len(PUBLIC_VISION), profile=profile)
            for source in ("local", "paper"):
                for method in PROBE_METHODS:
                    row[f"{source}_{method}_pct"] = st.mean(cells[encoder, shots, ds][method][source+"_pct"]
                                                            for ds in PUBLIC_VISION)
                row[f"{source}_gain_pp"] = row[f"{source}_uml_init_pct"] - row[f"{source}_unimodal_pct"]
            rows.append(row)
            lines.append(f"| {encoder} | {'Full data' if shots == -1 else shots} | {row['local_unimodal_pct']:.2f}% | {row['local_uml_init_pct']:.2f}% | "
                         f"{row['local_gain_pp']:+.2f} | {row['paper_unimodal_pct']:.2f}% | {row['paper_uml_init_pct']:.2f}% | "
                         f"{row['paper_gain_pp']:+.2f} |")
    if not rows:
        return []
    filename = "clip_public_macro.csv" if profile == "pilot" else "clip_public_macro_" + profile + ".csv"
    write_csv(OUT/filename, rows, list(rows[0]))
    return lines + ["", f"[Nine-dataset means for all three methods]({filename})", ""]


def report():
    # A training process can outlive changes to the experiment or reporting code.
    subprocess.run([sys.executable, str(ROOT / "reproduce.py"), "report"], cwd=ROOT, check=True)


def render_report():
    base = OUT / "reports"
    lines = ["# Better Together reproduction", "",
             "Measured on this workstation. Accuracy is the percentage of correct target-only test predictions. "
             "SD is the sample standard deviation across seeds. Each published value comes from the matching table in the supplied version. "
             "[Paper and appendix](https://arxiv.org/html/2510.08492v1)", ""]
    raw, summary, plots = [], [], []
    gaussian_curve = None
    for path in sorted(base.glob("*.json")):
        run = json.loads(path.read_text())
        dataset, profile = run["experiment"], run["profile"]
        shots = run.get("shots")
        records = run["records"]
        groups = defaultdict(list)
        for row in records:
            groups[row["method"]].append(row)
        regime=run.get("regime","")
        if shots:
            regime = f"{shots}-shot" if shots>0 else "full-dataset probe"
        lines += [f"## {dataset.replace('_',' ')} · {regime+' · ' if regime else ''}{profile}", ""]
        if dataset == "gaussian":
            lines += [run["assumptions"], "", "| Method | Seeds | Held-out X MSE | SD |",
                      "|---|---:|---:|---:|"]
            for method, rows in groups.items():
                values = [r["test_mse"] for r in rows]
                lines.append(f"| {LABELS[method]} | {len(rows)} | {st.mean(values):.4f} | {st.stdev(values) if len(values)>1 else 0:.4f} |")
            lines += ["", f"[Learning curves](reports/{path.stem}-curve.csv) · [Per-seed results](reports/{path.name})", ""]
            gaussian_curve = base / f"{path.stem}-curve.csv"
            continue
        if profile == "pilot":
            lines += ["Fixed hyperparameters across the listed seeds. This measures one configuration from the published search space.", ""]
        elif profile == "paper":
            lines += ["Candidates were compared on validation accuracy. Test evaluation uses the selected configuration.", ""]
        if dataset=="mustard":
            lines += ["The released preprocessing removes empty-text clips and standardizes visual features within each split. "
                      "The retained counts are 412 train, 137 validation and 138 test. The downstream classifier receives only visual features.", ""]
        if dataset in ("caltech101","oxford_flowers"):
            label = "face" if dataset=="caltech101" else "ball moss"
            lines += [f"The released CuPL names have no exact match for **{label}**. The class keeps its image labels and receives a zero text prior, following the released initialization.", ""]
        lines += ["| Method | Seeds | Local mean | SD | Paper | Local − paper | Gain over target only |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        baseline = {r["seed"]:r["test_pct"] for r in groups.get("unimodal", [])}
        for method, rows in groups.items():
            if not rows:
                continue
            values = [r["test_pct"] for r in rows]
            avg = st.mean(values)
            sd = st.stdev(values) if len(values)>1 else 0.0
            ref = reference(dataset, method, shots, regime)
            gain = st.mean([r["test_pct"]-baseline[r["seed"]] for r in rows]) if all(r["seed"] in baseline for r in rows) else None
            lines.append(f"| {LABELS.get(method,method)} | {len(rows)} | {avg:.2f}% | {sd:.2f} | "
                         f"{format(ref,'.2f')+'%' if ref is not None else '—'} | {format(avg-ref,'+.2f') if ref is not None else '—'} | "
                         f"{format(gain,'+.2f') if gain is not None else '—'} |")
            summary.append(dict(run=path.stem,dataset=dataset,shots=shots,regime=regime,profile=profile,method=method,seeds=len(rows),
                                mean_test_pct=avg,sample_sd=sd,paper_pct=ref,delta_to_paper_pp=avg-ref if ref is not None else None,
                                paired_gain_over_target_pp=gain))
            for r in rows:
                raw.append(dict(run=path.stem,dataset=dataset,shots=shots,regime=regime,profile=profile,method=method,seed=r["seed"],
                                validation_pct=r["validation_pct"],test_pct=r["test_pct"],correct=r["correct"],
                                test_examples=r["n_test"],seconds=r["seconds"],configuration=json.dumps(r["config"],sort_keys=True)))
        if dataset in TABLE1 and profile=="paper":
            lines += multibench_grid(run, path)
        if path.name == "mustard-paper-x-100-0_1_2.json":
            folder = OUT/"checks"/"mustard-curriculum"/hashlib.sha256(path.read_bytes()).hexdigest()
            if (folder/"summary.json").is_file():
                study = json.loads((folder/"summary.json").read_text())
                relative = folder.relative_to(OUT)
                lines += ["", f"With {study['warm_epochs']} warmup epochs in both arms, target-first training averaged "
                          f"{study['target_first_validation_pct']:.2f}% validation accuracy and auxiliary-first training averaged "
                          f"{study['auxiliary_first_validation_pct']:.2f}% ({study['difference_pp']:+.2f} points). "
                          f"The three seeds share {study['validation_examples']} validation clips and the original selected "
                          "hyperparameters. The release uses an inclusive cutoff. This comparison fixes duration to isolate modality order. "
                          f"[Matched seeds]({relative}/per-seed.csv) · [Protocol]({relative}/protocol.json) · "
                          "[Released training loop](../../MultiBench/train.py)"]
            pooling = OUT / "checks" / "mustard-pooling" / file_hash(path)
            if (pooling / "summary.json").is_file():
                study = json.loads((pooling / "summary.json").read_text())
                relative = pooling.relative_to(OUT)
                acc = study["accuracies"]
                lines += ["", "### MUStARD visual pooling", "",
                          "The released probe averages every encoder output through the end of the longest clip in its batch. "
                          "The observed-frame probe uses the clip lengths from the release's text-aligned preprocessing to exclude "
                          "right padding. The encoder processes visual features in both cases. Each probe uses the same training clips "
                          "and logistic regression settings. The encoder weights come from the original validation grid.", "",
                          "| Probe and encoder selection | Visual only | UML | UML gain (pp) |",
                          "|---|---:|---:|---:|"]
                for key, label in (("release", "Released pooling"), ("observed_same_encoder", "Observed frames, same encoders"),
                                   ("observed_reselected", "Observed frames, encoders selected again on validation")):
                    x, u = acc["unimodal"][key], acc["uml"][key]
                    lines.append(f"| {label} | {x:.2f}% | {u:.2f}% | {u-x:+.2f} |")
                low, high = study["clip_bootstrap_95_pp"]
                lines += ["", f"Changing pooling at the fixed UML encoders moved test accuracy by {study['primary_change_pp']:+.2f} "
                          f"points (95% paired clip-bootstrap interval {low:+.2f} to {high:+.2f}, with training seeds held fixed). "
                          f"The {study['validation_fits']} original validation counts and all six original test counts matched on replay. "
                          "This exploratory comparison uses the same test set as the original result. "
                          f"[Protocol]({relative}/protocol.json) · [Validation counts]({relative}/validation.csv) · "
                          f"[Per-seed scores]({relative}/per-seed.csv) · [Clip predictions]({relative}/predictions.csv)"]
        audit_path = OUT / "checks" / "multibench" / path.stem / "summary.json"
        audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
        if audit and audit["report_sha256"] == file_hash(path):
            lines += ["", f"Refitting the target-only probes on the saved encoders matched {audit['matched']}/{audit['checkpoints']} held-out scores. "
                          f"{audit['converged']}/{audit['checkpoints']} selected probe fits finished without a solver convergence warning. "
                          f"[Checkpoint replay and solver iterations]({audit_path.parent.relative_to(OUT)}/per-checkpoint.csv)"]
        if "trimmed" in groups and "uml_init" in groups:
            initial = {r["seed"]:r["test_pct"] for r in groups["uml_init"]}
            delta = [r["test_pct"]-initial[r["seed"]] for r in groups["trimmed"] if r["seed"] in initial]
            if delta:
                lines += ["", f"Trimmed initialization versus ordinary text initialization averaged **{st.mean(delta):+.2f} percentage points** on matched seeds."]
        lines += ["", f"[Configurations and per-seed results](reports/{path.name})", ""]
        if profile=="pilot" and ((dataset=="mustard" and not regime) or (dataset=="oxford_pets" and shots==1)):
            plots.extend(r for r in summary if r["run"]==path.stem and r["paper_pct"] is not None)
    clip = clip_cells(OUT)
    coverage = ["## Project progress", "",
                "Counts use completed test reports. A fixed-settings pilot and a validation search are distinct experiments. "
                "The rows have different units and compute costs.", "",
                "| Experiment | Completed | Scope |", "|---|---:|---|"]
    for experiment, done, total, scope in project_counts(OUT, clip):
        coverage.append(f"| {experiment} | {done}/{total} | {scope} |")
    coverage += ["", "Appendix E also varies the encoder, prompt, modality, and training schedule. "
                 "The new ImageNet-ESC comparisons use released image features. Raw-image encoder training and the original "
                 "ImageNet few-shot support remain separate data requirements. "
                 "[Full experiment plan and data requirements](../../README.md#empirical-coverage-and-remaining-work)", ""]
    from .table1_pairs import report_lines as table1_paired
    from .table1_readout import report_lines as readout_lines
    from .text_tuning_report import report_lines as text_tuning_lines
    from .input_report import report_lines as input_lines
    supervised = []
    oxford_reference = OUT/"table1-readout/oxford_pets/table13"
    if (oxford_reference/"summary.json").is_file():
        joined = json.loads((oxford_reference/"summary.json").read_text())
        if any(file_hash(oxford_reference/n)!=sha for n,sha in joined["files"].items()):
            raise ValueError("Oxford Pets Table 13 reference evidence changed")
        row, = [r for r in joined["comparisons"] if (r["table1_arm"],r["table13_arm"])==("uml_raw","unimodal")]
        supervised = [f"Oxford Pets Table 13 uses the same {joined['identical_class_token_vectors']:,} input class tokens. "
                      f"Its supervised image-only head scored {row['local_table13_pct']:.2f}% locally "
                      f"and {row['paper_table13_pct']:.2f}% in the paper. The Table 1 blend exceeded this local supervised "
                      f"head by {row['gain_pp']:+.2f} pp (paired image interval {row['lower_pp']:+.2f} to {row['upper_pp']:+.2f}). "
                      "[All three Table 13 heads](table1-readout/oxford_pets/table13/comparison.csv)", ""]
    lines[4:4] = (table1_paired(OUT) + readout_lines(OUT) + plot_table1_readout(OUT) + supervised + coverage
                  + text_tuning_lines(OUT) + input_lines(OUT) + table2(raw) + additional_probe_averages(OUT) + additional_probe_averages(OUT,"paper"))
    lines += ["", "## Controlled 1-shot improvement", ""]
    for profile in ("pilot","paper"):
        paired=one_shot_comparison(raw,profile)
        if "delta" in paired:
            verdict="meets" if paired["improved"] else "falls short of"
            lines += [f"The {profile} nine-dataset average changed by {paired['delta']:+.2f} points "
                      f"(paired dataset bootstrap 95% interval {paired['lower']:+.2f} to {paired['upper']:+.2f}). "
                      f"This {verdict} the predeclared threshold of +1 point and a positive lower bound.", ""]
        else:
            lines += [f"The {profile} comparison has all three matched seeds for {paired['datasets']} of 9 datasets.", ""]
    projection = []
    trial_spec = json.loads((Path(__file__).with_name("projection_trial.json")).read_text())
    for path in sorted((OUT / "projection").glob("*/summary.json")):
        trial = json.loads(path.read_text())
        name = trial["dataset"]
        means = {key: st.mean(r["test_pct"] for r in trial["records"] if r["projection"] == key) for key in ("random","ridge")}
        projection.append(dict(dataset=name, held_out=name in trial_spec["held_out_datasets"],
                               baseline_pct=means["random"], ridge_pct=means["ridge"], mean_delta_pp=trial["mean_delta_pp"],
                               seed_sd_delta_pp=st.stdev(trial["paired_deltas"])))
    if projection:
        lines += ["## Ridge initialization trial", "",
                  "Both arms use text-initialized UML. The trial changes the initial image projection using training class means. "
                  "The formula and acceptance criterion were fixed before local one-shot results for Food101 and SUN397 were available.", "",
                  "| Dataset | Role | Baseline | Ridge | Change in points |", "|---|---|---:|---:|---:|"]
        for row in projection:
            name = row["dataset"]
            lines.append(f"| [{name}](projection/{name}/per-seed.csv) | {'Held out' if row['held_out'] else 'Exploratory'} | "
                         f"{row['baseline_pct']:.2f}% | {row['ridge_pct']:.2f}% | {row['mean_delta_pp']:+.2f} |")
        held = [r["mean_delta_pp"] for r in projection if r["held_out"]]
        decision = dict(held_out_completed=len(held), datasets=trial_spec["held_out_datasets"], measured=len(projection))
        if len(held) == len(trial_spec["held_out_datasets"]):
            effect = st.mean(held)
            passed = min(held) > 0 and effect >= 1
            decision.update(delta_pp=effect, meets_threshold=passed)
            lines += ["", f"The two held-out datasets averaged {effect:+.2f} points. This "
                          f"{'met' if passed else 'fell short of'} the locked criterion of a positive mean on each dataset and at least +1 point overall.", ""]
        else:
            lines += ["", f"The held-out check has results for {len(held)} of the two datasets.", ""]
        if len(projection) == 9:
            decision["exploratory_nine_dataset_delta_pp"] = st.mean(r["mean_delta_pp"] for r in projection)
            lines += [f"The exploratory average over all nine was {decision['exploratory_nine_dataset_delta_pp']:+.2f} points.", ""]
        write_csv(OUT / "projection" / "comparison.csv", projection, list(projection[0]))
        save_json(OUT / "projection" / "held-out.json", decision)
    from .prototype_report import report_lines as prototype_results
    lines += prototype_results(OUT)
    from .holdout_report import report_lines as prototype_holdout_results
    lines += prototype_holdout_results(OUT)
    from .clip_prototype_report import report_lines as clip_prototype_results
    lines += clip_prototype_results(OUT)
    from .backbones import report_lines as backbone_results
    lines += backbone_results(OUT)
    from .backbone_tuning_report import report_lines as full_backbones
    lines += full_backbones(OUT)
    from .ssl_report import report_lines as ssl_replays
    lines += ssl_replays(OUT)
    from .clip_finetune_report import report_lines as clip_tuned
    lines += clip_tuned(OUT)
    from .finetune_ratio_report import report_lines as finetune_schedules
    lines += finetune_schedules(OUT)
    for path in sorted((OUT / "ssl").glob("*.json")):
        run = json.loads(path.read_text())
        lines += [f"## {run['dataset'].replace('_', ' ')} · self-supervised patch/token model · {run['profile']}", "",
                  run["assumptions"], "", "| Method | Seeds | Local test accuracy | Published Table 1 |",
                  "|---|---:|---:|---:|"]
        for i, method in enumerate(("unimodal", "uml")):
            scores = [r["test_pct"] for r in run["records"] if r["method"] == method]
            lines.append(f"| {LABELS[method]} | {len(scores)} | {st.mean(scores):.2f}% | {run['paper'][i]:.2f}% |")
        lines += ["", f"[Selected configurations and individual seeds]({path.relative_to(OUT)})", ""]
    neuron_file = OUT / "analyses" / "mustard-neurons" / "latest.json"
    if neuron_file.exists():
        neuron = json.loads(neuron_file.read_text())
        folder = "analyses/mustard-neurons/" + neuron["run"]
        lines += ["## MUStARD activation correlations", "", neuron["protocol"], "",
                  "| Seed | Mean absolute test correlation at initialization | After 30 epochs |",
                  "|---|---:|---:|"]
        for row in neuron["records"]:
            lines.append(f"| {row['seed']} | {row['initial_mean_abs_r']:.3f} | {row['final_mean_abs_r']:.3f} |")
        lines += ["", f"[Per-unit, per-epoch correlations]({folder}/curves.csv) · [Held-out trajectories]({folder}/heldout-correlations.png)", ""]
    from .neuron_figure_report import report_lines as neuron_figures
    lines += neuron_figures(OUT)
    from .prompt_report import audit_lines as verified_prompt_results
    lines += verified_prompt_results(OUT)
    audio_runs = sorted((OUT / "audio").glob("esc-*/summary.json"))
    if audio_runs:
        lines += ["## Aligned audio and text", "",
                  "Each seed averages accuracy over the five ESC folds. Relative gain divides the accuracy increase by "
                  "the audio-only baseline. The published gains are printed above the audio-plus-text bars. "
                  "[Figure 38, page 58](https://arxiv.org/pdf/2510.08492v1#page=58)", "",
                  "| Classes | Shots | Profile | Seeds | Audio only | Audio plus text | Local relative gain | Paper relative gain | Per-run evidence |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|---|"]
        for path in audio_runs:
            run = json.loads(path.read_text())
            means = run["five_fold_means"]
            local = [st.mean(r[k] for r in means) for k in ("audio_only", "audio_text")]
            link = path.parent.relative_to(OUT) / "per-fold-seed.csv"
            lines.append(f"| {run['subset']} | {run['shots']} | {run['profile']} | {len(means)} | "
                         f"{local[0]:.2f}% | {local[1]:.2f}% | {(local[1]/local[0]-1)*100:+.1f}% | "
                         f"{AUDIO_RELATIVE_GAIN[run['subset']][run['shots']]:+.1f}% | [Folds and seeds]({link}) |")
        lines.append("")
    from .audio_table import report_lines as audio_table_results
    lines += audio_table_results(OUT)
    from .esc_image_report import report_lines as esc_image_results
    from .esc_pair_selection import report_lines as esc_pair_results
    from .esc_dino_report import report_lines as esc_dino_results
    from .imagenet_vit_report import report_lines as imagenet_vit_results
    from .imagenet_rn50_report import report_lines as imagenet_rn50_results
    image_comparisons = esc_image_results(OUT) + esc_pair_results(OUT) + esc_dino_results(OUT) + imagenet_vit_results(OUT) + imagenet_rn50_results(OUT)
    lines += image_comparisons
    if image_comparisons:
        atomic_write(OUT / "imagenet-comparisons.md",
                     lambda p: p.write_text("# Better Together ImageNet comparisons\n\n" + "\n".join(image_comparisons).strip() + "\n"))
    from .native_clip_normalization_report import report_lines as normalized_clip_results
    lines += normalized_clip_results(OUT)
    from .shift_report import report_lines as shifted_image_results
    lines += shifted_image_results(OUT)
    from .bert_vision_report import report_lines as language_initialization_results
    lines += language_initialization_results(OUT)
    from .audio_prototype_report import report_lines as audio_transfer
    lines += audio_transfer(OUT)
    from .audio_figure_report import report_lines as paired_audio
    lines += paired_audio(OUT)
    from .audio_setup_comparison import report_lines as compared_audio_setups
    lines += compared_audio_setups(OUT)
    unaligned_audio = sorted((OUT / "audio-unaligned").glob("esc-*/summary.json"))
    if unaligned_audio:
        lines += ["## Audio with unaligned OpenLLaMA text", "",
                  "Figure 6 gives one relative lift for the audio-plus-text arm. The reconstruction measures both random and text-initialized heads on the same audio folds and CuPL text. Each seed averages its five folds before the reported mean.", "",
                  "| ESC classes | Shots | Profile | Audio only | UML | Text-initialized UML | UML / initialized relative lift | Figure 6 relative lift |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|"]
        for path in unaligned_audio:
            run = json.loads(path.read_text())
            scores = [st.mean(r[m] for r in run["five_fold_means"]) for m in ("unimodal","uml","uml_init")]
            rel = [100*(score/scores[0]-1) for score in scores[1:]]
            folder = path.parent.relative_to(OUT)
            lines.append(f"| [{run['subset']}]({folder}/per-fold-seed.csv) | {run['shots']} | {run['profile']} | "
                         f"{scores[0]:.2f}% | {scores[1]:.2f}% | {scores[2]:.2f}% | {rel[0]:+.1f}% / {rel[1]:+.1f}% | "
                         f"{run['paper_gain_pct']:+.1f}% |")
        lines.append("")
    from .ratio_figure_report import report_lines as budget_figure_results
    lines.extend(budget_figure_results(OUT))
    from .ratio_appendix_report import report_lines as appendix_budget_results
    from .ratio_reference import APPENDIX
    lines.extend(appendix_budget_results(OUT))
    for path in sorted((OUT / "ratios").glob("*/*/summary.json")):
        run = json.loads(path.read_text())
        fit = run["plane"]
        folder = path.parent.relative_to(OUT)
        words = fit["words_per_image"]
        estimate = f"{words:.1f} words per image" if words is not None else "undefined for the observed slopes"
        encoder = "CLIP RN50" if run.get("encoder") == "clip_rn50" else "DINOv2 and OpenLLaMA"
        head = "text-initialized head" if run.get("head","text") == "text" else "random head"
        r_squared = "undefined" if fit["r_squared"] is None else f"{fit['r_squared']:.3f}"
        scope = "The local grid covers all six displayed caption budgets."
        if run["dataset"]!="oxford_pets":
            maximum = next(cap for fig,(ds,cap,_) in APPENDIX.items()
                           if ds==run["dataset"] and (fig>=24)==(run.get("encoder")=="clip_rn50"))
            scope = f"This partial grid uses 0–5 captions per class. The published panel extends to {maximum}."
        lines += [f"## {run['dataset'].replace('_',' ')} · {encoder} image and caption budgets · {head}", "",
                  f"{scope} The fitted exchange rate was {estimate}. The paper reports {run['paper_words_per_image']} words per image. "
                  f"Image and caption slopes were {fit['points_per_image']:.3f} and {fit['points_per_caption']:.3f} accuracy points per shot. "
                  f"The prompts averaged {fit['words_per_caption']:.2f} words. The plane had R² = {r_squared}.", "", run["protocol"], "",
                  f"[All budget measurements]({folder}/points.csv) · [Accuracy surface]({folder}/surface.png) · [Seed-level fits]({folder}/summary.json)", ""]
    from .unrelated import report_lines as unrelated_report
    lines.extend(unrelated_report(OUT))
    lines.extend(unrelated_report(OUT,"paper"))
    from .language_report import report_lines as language_report
    lines.extend(language_report(OUT))
    from .prompt_report import results as prompt_results
    lines += prompt_results()
    schedules = sorted((OUT/"batch-ratio"/"sun397").glob("*/summary.json"),
                       key=lambda p: (int(p.parent.name.split("shot", 1)[0]), p.parent.name))
    if schedules:
        lines += ["## SUN397 batch scheduling", "",
                  "The reference release adds image and text losses for one optimizer step. Section E.11 describes alternating modality batches. This fixed-configuration reconstruction runs each modality as a separate optimizer update and varies the ratio of text to image updates.", "",
                  "| Shots | Method | Local at 1:1 | Published at 1:1 | Local range across ratios | Local spread (pp) | Published spread (pp) |",
                  "|---:|---|---:|---:|---:|---:|---:|"]
        for path in schedules:
            run = json.loads(path.read_text())
            folder = path.parent.relative_to(OUT)
            for method in sorted({r["method"] for r in run["comparison"]}):
                data = [r for r in run["comparison"] if r["method"]==method]
                eq = next(r for r in data if r["ratio"]==1.0)
                vals = [r["local_pct"] for r in data]
                paper = [r["paper_pct"] for r in data]
                lines.append(f"| [{run['shots']}]({folder}/comparison.csv) | {LABELS[method]} | {eq['local_pct']:.2f}% | "
                             f"{eq['paper_pct']:.2f}% | {min(vals):.2f}% to {max(vals):.2f}% | "
                             f"{max(vals)-min(vals):.2f} | {max(paper)-min(paper):.2f} |")
        lines.append("")
    clip_runs = sorted((OUT / "aligned").glob("clip_*/*/*/summary.json"))
    if clip_runs:
        lines += ["## Aligned CLIP image and text", "",
                  "Both frozen encoders come from the same CLIP checkpoint. The shared classifier uses the official training split and released class descriptions. Each full-data result records the devices for feature extraction and probe training, and replays every selected checkpoint. Fixed-setting pilots use the release's CLIP optimizer and stopping schedule. Published values are from Tables 21–23.", ""]
        lines += public_clip_table(clip)
        lines += public_clip_table(clip_cells(OUT, "paper"), "paper")
        for profile in ("pilot","paper"):
            audits = []
            for path in (OUT / "checks/clip-full" / profile).glob("*/summary.json"):
                result = json.loads(path.read_text())
                folder = OUT / "aligned/clip_rn50" / result["dataset"] / f"-1shot-{profile}-1_2_3"
                if (file_hash(folder / "summary.json") == result["source_sha256"] and
                        file_hash(folder / "per-seed.csv") == result["seed_report_sha256"]):
                    audits.append(result)
            if audits:
                lines += [f"The {profile} Table 21 audit re-selected {sum(a['checkpoints'] for a in audits)} checkpoints "
                          f"from {sum(a['candidates'] for a in audits):,} validation fits across {len(audits)} datasets. "
                          f"Independent inference matched all {sum(a['predictions'] for a in audits):,} test predictions. "
                          f"[Validation scores and prediction hashes](checks/clip-full/{profile})", ""]
        from .clip_table21_pairs import report_lines as clip_full_gains
        lines += clip_full_gains(OUT)
        lines += ["| Encoder | Dataset | Shots | Profile | Method | Local | Paper | Difference in points |",
                  "|---|---|---:|---|---|---:|---:|---:|"]
        pair_plots = []
        for path in clip_runs:
            run = json.loads(path.read_text())
            directory = path.parent.relative_to(OUT)
            for row in run["comparison"]:
                lines.append(f"| {run['encoder']} | [{run['dataset']}]({directory}/per-seed.csv) | {'Full data' if run['shots'] == -1 else run['shots']} | "
                             f"{run['profile']} | {LABELS[row['method']]} | {row['local_pct']:.2f}% | "
                             f"{row['paper_pct']:.2f}% | {row['gap_pp']:+.2f} |")
            if run["pair_scores"]:
                plots_for_seeds = " · ".join(f"[Seed {s}]({directory}/decision-seed-{s}.png)" for s in run["seeds"])
                pair_plots.append(f"- **{run['dataset']}** · {plots_for_seeds} · [Pair accuracies]({directory}/pair-accuracy.csv)")
        if pair_plots:
            lines += ["", "### Decision boundaries", "",
                      "Each class pair uses its difference in classifier weights and the orthogonal component of its difference in training image means. Each panel shows the held-out two-class accuracy. The full-dataset accuracies appear above.", "", *pair_plots]
        lines.append("")
    from .clip_fewshot_report import report_lines as clip_fewshot_replays
    from .decision_report import report_lines as decision_examples
    lines += clip_fewshot_replays(OUT)
    lines += decision_examples(OUT)
    for path in sorted((OUT / "analyses" / "geometry").glob("*/*/summary.json")):
        result = json.loads(path.read_text())
        dataset, profile = result["dataset"], result["profile"]
        folder = path.parent.relative_to(OUT)
        scope = "Appendix F.3 dataset" if dataset == "sun397" else "additional dataset"
        lines += [f"## {dataset.replace('_',' ')} · classifier geometry · {profile}", "",
                  f"Scope is the {scope}. " + result["measurement"], "",
                  f"[Three-seed metrics]({folder}/metrics.csv) · [Margins and clustering]({folder}/geometry.png) · "
                  f"[Text and head inner products]({folder}/prototype-heatmap.png)", ""]
    from .geometry_comparison import report_lines as compare_geometry
    lines += compare_geometry(OUT)
    from .heatmap_alignment import report_lines as heatmap_alignment
    lines += heatmap_alignment(OUT)
    if raw:
        write_csv(OUT / "per_seed.csv", raw, list(raw[0]))
        write_csv(OUT / "comparison.csv", summary, list(summary[0]))
    if plots:
        os.environ.setdefault("MPLCONFIGDIR",str(OUT/"matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, max(2.8,len(plots)*0.56+1.2)), layout="constrained")
        ys = list(range(len(plots)))
        ax.errorbar([r["mean_test_pct"] for r in plots], ys, xerr=[r["sample_sd"] for r in plots],
                    fmt="o", color="#1d639b", capsize=3, label="Local mean ± 1 seed SD")
        ax.scatter([r["paper_pct"] for r in plots], ys, marker="D", color="#ac4b25", label="Published mean")
        ax.set_yticks(ys, [r["dataset"].replace("_"," ")+" · "+LABELS[r["method"]] for r in plots])
        ax.invert_yaxis()
        ax.set_xlabel("Target-only test accuracy (%)")
        ax.grid(axis="x", alpha=.25)
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.2), ncol=2, frameon=False)
        atomic_write(OUT / "pilot-comparison.png", lambda p: fig.savefig(p, format="png", dpi=160))
        plt.close(fig)
        lines += ["![Pilot results and published means](pilot-comparison.png)", ""]
    if gaussian_curve and gaussian_curve.exists():
        os.environ.setdefault("MPLCONFIGDIR",str(OUT/"matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        data=defaultdict(lambda:defaultdict(list))
        with gaussian_curve.open() as stream:
            for row in csv.DictReader(stream):
                data[row["method"]][int(row["step"])].append(float(row["validation_mse"]))
        fig,ax=plt.subplots(figsize=(6.2,3.8),layout="constrained")
        for method,series in data.items():
            steps=sorted(series)
            means=[st.mean(series[s]) for s in steps]
            sd=[st.stdev(series[s]) if len(series[s])>1 else 0 for s in steps]
            line,=ax.plot(steps,means,label=LABELS[method])
            ax.fill_between(steps,[m-d for m,d in zip(means,sd)],[m+d for m,d in zip(means,sd)],color=line.get_color(),alpha=.15)
        ax.set(xlabel="Optimizer steps",ylabel="Target reconstruction MSE")
        ax.legend(frameon=False)
        atomic_write(OUT/"gaussian-reconstruction.png",lambda p:fig.savefig(p,format="png",dpi=180))
        plt.close(fig)
        lines += ["![Gaussian validation learning curves with one seed SD](gaussian-reconstruction.png)",""]
    from .gaussian_curve_report import report_lines as gaussian_heldout
    lines += gaussian_heldout(OUT)
    lines += ["[Per-seed accuracy and configuration](per_seed.csv) · [Summary CSV](comparison.csv)", ""]
    atomic_write(OUT / "report.md", lambda p: p.write_text("\n".join(lines)))
    status(f"Report: {OUT/'report.md'}")
