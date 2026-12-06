"""Compare the printed relative changes in SUN397 Figures 44–46 across feature spaces."""
import csv
import itertools
import json
import os
import statistics
from pathlib import Path

from .common import OUT, atomic_write, file_hash, fingerprint, run_lock, save_json, status
from .coverage import PROBE_METHODS, methods_for
from .report import write_csv


REFERENCE = Path(__file__).with_name("geometry_reference.csv")
SHOTS = (1,2,4,8,16)
METRICS = {44: ("head_margin", "image_margin"), 45: ("representation_silhouette", "logit_silhouette"),
           46: ("representation_davies_bouldin", "logit_davies_bouldin")}


def comparisons(records, reference):
    train = {(r["shots"], r["method"], r["seed"]): r for r in records if r["split"] == "train"}
    rows = []
    for ref in reference:
        fig, shot = int(ref["figure"]), int(ref["shots"])
        for metric, arm in itertools.product(METRICS[fig], ("uml", "uml_init")):
            values = {m:statistics.mean(train[shot,m,s][metric] for s in (1,2,3)) for m in ("unimodal", arm)}
            baseline = values["unimodal"]
            if baseline <= 0:
                raise ValueError(f"SUN397 relative changes have a nonpositive denominator for {shot} shots in {metric}")
            change = 100 * (values[arm]/baseline - 1)
            paper = float(ref[arm + "_relative_pct"])
            rows.append(dict(figure=fig, shots=shot, metric=metric, method=arm, baseline=baseline, uml_value=values[arm],
                             relative_pct=change, paper_relative_pct=paper, same_direction=change*paper > 0))
    return rows


def run(profile):
    src = OUT / "analyses/geometry/sun397" / profile
    dest = OUT / "geometry-comparison" / profile
    with run_lock(dest):
        original = json.loads((src / "summary.json").read_text())
        records = original["records"]
        expected = set(itertools.product(SHOTS, PROBE_METHODS, (1,2,3), ("train", "test")))
        if (len(records) != len(expected) or {(r["shots"],r["method"],r["seed"],r["split"]) for r in records} != expected
                or (original["dataset"], original["profile"]) != ("sun397",profile)):
            raise ValueError("Figures 44–46 require three trained seeds for all five shot counts")
        with (src / "metrics.csv").open(newline="") as stream:
            metric_rows = list(csv.DictReader(stream))
        if len(metric_rows)!=len(records) or any(any(c[k] != ("" if v is None else str(v)) for k,v in r.items()) for r,c in zip(records,metric_rows)):
            raise ValueError("SUN397 geometry metrics differ from their saved per-seed record")
        inputs = {}
        for shot in SHOTS:
            name = f"sun397-{shot}shot-{profile}-12800-{'_'.join(methods_for(shot))}-1_2_3.json"
            path = OUT / "reports" / name
            chosen = {(r["method"],r["seed"]): fingerprint(r["config"]) for r in json.loads(path.read_text())["records"]}
            inputs[name] = file_hash(path)
            for row in (r for r in records if r["shots"]==shot and r["split"]=="train"):
                identity = chosen[row["method"], row["seed"]]
                if identity!=row["candidate"] or file_hash(OUT/"vision/candidates"/identity/"model.pt")!=row["model_sha256"]:
                    raise ValueError("SUN397 geometric analysis and the benchmark report selected different checkpoints")
        with REFERENCE.open(newline="") as stream:
            rows = comparisons(records, list(csv.DictReader(stream)))
        write_csv(dest / "comparison.csv", rows, list(rows[0]))
        directions = {metric: {arm: sum(r["same_direction"] for r in rows if r["metric"]==metric and r["method"]==arm)
                               for arm in ("uml", "uml_init")} for metrics in METRICS.values() for metric in metrics}
        save_json(dest / "summary.json", dict(dataset="sun397",profile=profile, matched_checkpoints=45, relative_comparisons=len(rows),
                  distinct_published_labels=26, direction_counts=directions, table_reports=inputs, metric_csv_sha256=file_hash(src/"metrics.csv"),
                  metric_summary_sha256=file_hash(src/"summary.json"), comparison_sha256=file_hash(dest/"comparison.csv"),
                  reference_sha256=file_hash(REFERENCE), implementation_sha256=file_hash(Path(__file__))))
        status(f"Figures 44–46 {profile}, 26 published labels compared in two spaces to 45 selected SUN397 probes")


def report_lines(root):
    sections = []
    for profile in ("pilot", "paper"):
        folder = root / "geometry-comparison" / profile
        if not (folder/"summary.json").is_file():
            continue
        run = json.loads((folder/"summary.json").read_text())
        if (run["relative_comparisons"] != 52 or file_hash(REFERENCE) != run["reference_sha256"]
                or file_hash(folder/"comparison.csv") != run["comparison_sha256"]):
            raise ValueError("Incomplete SUN397 appendix geometry comparison")
        with (folder/"comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        os.environ.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(10.5,5.1), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2,3,sharex="col")
        titles = ("Figure 44 · Margin", "Figure 45 · Silhouette", "Figure 46 · Davies–Bouldin")
        for col,(figure,metrics) in enumerate(METRICS.items()):
            for ax,arm in zip(axes[:,col], ("uml", "uml_init")):
                series = [r for r in rows if int(r["figure"])==figure and r["method"]==arm]
                items = [r for r in series if r["metric"]==metrics[0]]
                x = [int(r["shots"]) for r in items]
                ax.axhline(0, color="grey", lw=.7)
                ax.plot(x,[float(r["paper_relative_pct"]) for r in items],"o--",color="#333333",label="Paper")
                for metric,color in zip(metrics,("#176c73","#b66635")):
                    values = [float(r["relative_pct"]) for r in series if r["metric"]==metric]
                    label = "Head input" if metric.startswith(("representation", "head")) else "Image input" if metric.startswith("image") else "Logits"
                    ax.plot(x,values,"o-",color=color,label=label)
                ax.set_xscale("log",base=2)
                ax.set_xticks(x, x)
                ax.spines[["top","right"]].set_visible(False)
                ax.grid(axis="y",alpha=.15)
            axes[0,col].set_title(titles[col],fontsize=11)
            axes[0,col].legend(frameon=False,fontsize=8)
            axes[1,col].set_xlabel("Images per class")
        axes[0,0].set_ylabel("UML\nRelative change (%)")
        axes[1,0].set_ylabel("Text-initialized UML\nRelative change (%)")
        atomic_write(folder/"comparison.png",lambda p:fig.savefig(p,format="png",dpi=150))
        base = str(folder.relative_to(root))
        sections += [f"## SUN397 Figures 44–46 relative changes · {profile}", "",
                     "The paper prints each method's percentage change from image-only. The local calculation divides the "
                     "three-seed method mean by the three-seed image-only mean on labeled support images. Each paper label "
                     "is compared in both relevant spaces. The appendix leaves the evaluation split and clustering space unspecified. "
                     "One-shot training has only one point per class, so the two clustering panels start at two shots.", "",
                     f"[Per-shot comparisons]({base}/comparison.csv) · [Per-seed geometry](analyses/geometry/sun397/{profile}/metrics.csv)", "",
                     f"![SUN397 margin, silhouette and Davies–Bouldin changes]({base}/comparison.png)", ""]
    return sections
