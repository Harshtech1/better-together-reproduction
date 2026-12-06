"""Report only independently replayed runs from the prespecified one-shot holdout."""
import csv
import json
import os
import statistics
from pathlib import Path

from .common import atomic_write, file_hash, save_json
from .coverage import PUBLIC_VISION


def verified_cells(root):
    directory = root / "prototype-holdout"
    manifest_path = directory / "splits/manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text())
    protocol = Path(__file__).with_name("prototype_holdout.json")
    if manifest["protocol_sha256"] != file_hash(protocol) or set(manifest["datasets"]) != set(PUBLIC_VISION):
        raise ValueError("The one-shot holdout manifest does not match its protocol")
    cells = {}
    for ds in PUBLIC_VISION:
        run = directory / ds
        if not (run / "audit.json").is_file():
            continue
        audit = json.loads((run / "audit.json").read_text())
        summary = json.loads((run / "summary.json").read_text())
        split_hash = file_hash(directory / "splits" / (ds + ".json"))
        expected = {"prototype", "unimodal", "unimodal_prototype", "capacity_control",
                    "capacity_control_prototype", "uml_init", "uml_init_prototype"}
        if (summary["inputs"]["dataset"] != ds or summary["inputs"]["trial_sha256"] != manifest["protocol_sha256"]
                or summary["seeds"] != [1, 2, 3] or set(summary["means"]) != expected
                or len({split_hash, manifest["datasets"][ds], audit["split_sha256"], summary["inputs"]["split_sha256"]}) != 1
                or audit["summary_sha256"] != file_hash(run / "summary.json")
                or audit["replay_sha256"] != file_hash(run / "replay.csv")
                or summary["seed_report_sha256"] != file_hash(run / "per-seed.csv")
                or summary["predictions_sha256"] != file_hash(run / "predictions.pt")
                or audit["validated_checkpoints"] != 9 or audit["vectors"] != 21 or audit["predictions"] != 21 * summary["n_query"]):
            raise ValueError(f"Final holdout results disagree with the independent replay in {run}")
        cells[ds] = (summary, audit)
    return cells


def plot_comparison(root, holdout):
    from .prototype_report import DATASET_NAMES, paired_summary
    from .prototypes import PROTOCOL, source_report

    original = {}
    for ds in PUBLIC_VISION:
        path = root / "prototypes/pilot" / ds / "1shot/summary.json"
        if not path.is_file():
            return None
        run = json.loads(path.read_text())
        if (run["inputs"]["protocol_sha256"]!=file_hash(PROTOCOL) or run["seeds"]!=[1,2,3]
                or run["inputs"]["source_report_sha256"]!=file_hash(source_report(root,ds,1,"pilot"))):
            raise ValueError(f"Official one-shot comparison changed at {path}")
        original[ds] = run["mean_test_pct"]
    os.environ.setdefault("MPLCONFIGDIR",str(root/"matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.6,5.4),layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.axvline(0,color="#727980",lw=1)
    ax.axhline(len(PUBLIC_VISION)-.5,color="#b9bec4",lw=.8)
    for scores, color, marker, offset, label in (
        (original,"#276782","o",-.13,"Official one-shot splits"),
        (holdout,"#995523","D",.13,"New support and query splits")):
        values = [scores[ds]["uml_init_prototype"]-scores[ds]["uml_init"] for ds in PUBLIC_VISION]
        ax.scatter(values,[i+offset for i in range(len(values))],s=33,marker=marker,color=color,label=label,zorder=3)
        delta = paired_summary(list(scores.values()),"uml_init")
        effect = delta["change_pp"]
        ax.errorbar(effect,len(values)+offset,xerr=[[effect-delta["lower_95_pp"]],[delta["upper_95_pp"]-effect]],
                    fmt=marker,color=color,capsize=3,linewidth=1.6)
    ax.set(yticks=range(len(PUBLIC_VISION)+1),yticklabels=[DATASET_NAMES[ds] for ds in PUBLIC_VISION]+["Nine-dataset mean"],
           xlabel="Accuracy change (percentage points)",title="Adding image prototypes to one-shot UML")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x",alpha=.15)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncols=2,frameon=False,fontsize=9)
    output = root / "prototype-holdout/split-comparison.png"
    atomic_write(output,lambda p:fig.savefig(p,format="png",dpi=175))
    return output.relative_to(root)


def report_lines(root):
    from .prototype_report import paired_summary
    from .report import write_csv

    directory = root / "prototype-holdout"
    if not (directory / "splits/manifest.json").is_file():
        return []
    cells = verified_cells(root)
    lines = ["", "## One-shot prototype trial on new support images", "",
             "The same seven readouts use newly drawn labeled supports and a reserved query set from each public training "
             "partition. Earlier experiments used these underlying training partitions. All nine assignments were saved before "
             "fitting. The original one-shot validation images set the stopping point for each classifier. The two primary "
             "arms share one text-initialized UML checkpoint for each dataset and seed.", "",
             "[Prespecified design](../../reproduction/prototype_holdout.json) · [Split manifest](prototype-holdout/splits/manifest.json)", ""]
    if not cells:
        return lines
    ds_rows, seed_rows = [], []
    means = []
    for dataset, (run, _) in cells.items():
        scores = run["means"]
        means.append(scores)
        with (directory / dataset / "per-seed.csv").open(newline="") as stream:
            by_seed = {(int(r["seed"]), r["arm"]):float(r["test_pct"]) for r in csv.DictReader(stream)}
        for seed in run["seeds"]:
            current = {name:by_seed[seed,name] for name in scores}
            seed_rows.append(dict(dataset=dataset, seed=seed, n_query=run["n_query"], **current,
                                  gain_over_uml_pp=current["uml_init_prototype"]-current["uml_init"]))
        ds_rows.append(dict(dataset=dataset, n_query=run["n_query"], **scores,
                            gain_over_uml_pp=scores["uml_init_prototype"]-scores["uml_init"],
                            per_seed=f"{dataset}/per-seed.csv", replay=f"{dataset}/replay.csv"))
    write_csv(directory / "datasets.csv", ds_rows, list(ds_rows[0]))
    write_csv(directory / "paired-seeds.csv", seed_rows, list(seed_rows[0]))
    lines += [f"Independent replay is complete for {len(cells)} of nine datasets. "
              "[Dataset results](prototype-holdout/datasets.csv) · [Paired seed results](prototype-holdout/paired-seeds.csv)", ""]
    if len(cells) != len(PUBLIC_VISION):
        return lines
    macro = {name:statistics.mean(c[name] for c in means) for name in means[0]}
    contrasts = []
    for comparator in ("uml_init", "prototype", "unimodal", "unimodal_prototype", "capacity_control", "capacity_control_prototype"):
        contrasts.append(dict(comparator=comparator, combined_pct=macro["uml_init_prototype"], comparator_pct=macro[comparator],
                              **paired_summary(means, comparator)))
    primary = contrasts[0]
    passed = primary["change_pp"] >= 1.0 and primary["lower_95_pp"] > 0
    write_csv(directory / "comparisons.csv", contrasts, list(primary))
    decision = dict(protocol_sha256=file_hash(Path(__file__).with_name("prototype_holdout.json")),
                    split_manifest_sha256=file_hash(directory / "splits/manifest.json"), datasets=len(cells),
                    distinct_queries=sum(r["n_query"] for r in ds_rows), paired_seeds=len(seed_rows),
                    replayed_predictions=sum(check["predictions"] for _,check in cells.values()),
                    meets_criterion=passed, **primary)
    save_json(directory / "decision.json", decision)
    lines += [f"Across {decision['distinct_queries']:,} distinct reserved query images and 27 paired seeds, adding prototypes "
              f"changed mean accuracy from {primary['comparator_pct']:.2f}% to {primary['combined_pct']:.2f}%, a change of "
              f"{primary['change_pp']:+.2f} percentage points (95% paired dataset bootstrap interval "
              f"{primary['lower_95_pp']:+.2f} to {primary['upper_95_pp']:+.2f}). "
              f"Accuracy improved on {primary['datasets_improved']} of nine datasets. The result "
              f"{'met' if passed else 'fell short of'} the preset one-point gain with a positive lower bound.", "",
              "[All six control comparisons](prototype-holdout/comparisons.csv) · [Decision and replay totals](prototype-holdout/decision.json)", ""]
    figure = plot_comparison(root, {ds:s["means"] for ds,(s,_) in cells.items()})
    if figure:
        lines += [f"![Per-dataset prototype gains on both sets of splits]({figure})", "",
                  "Points average the three seeds. The intervals on the nine-dataset means are 95% paired dataset bootstraps.", ""]
    return lines
