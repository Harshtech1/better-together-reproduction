"""Build comparison tables from completed multi-seed runs, including unfavorable results."""
import csv
import json
import statistics as st
from collections import defaultdict

from .common import OUT, atomic_write, status

TABLE1 = {"mustard": (59.66, 63.28), "mimic": (55.16, 57.10), "mosei": (70.62, 71.98),
          "mosi": (56.17, 58.16), "ur_funny": (56.99, 57.34)}
VISION_ORDER = ["stanford_cars","sun397","fgvc_aircraft","dtd","ucf101","food101","oxford_pets","oxford_flowers","caltech101"]
# Row order is unimodal, ordinary UML, UML with text initialization (Tables 8 and 17).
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
}
LABELS = {"unimodal":"Target only","uml":"UML","uml_init":"Text-initialized UML",
          "trimmed":"Trimmed text initialization","capacity_control":"Image only, matched projection"}


def reference(dataset, method, shots):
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


def report():
    base = OUT / "reports"
    lines = ["# Better Together reproduction", "",
             "Measured on this workstation. Accuracy is the percentage of correct target-only test predictions. "
             "SD is the sample standard deviation across seeds. Each published value comes from the matching table in the supplied version. "
             "[Paper and appendix](https://arxiv.org/html/2510.08492v1)", ""]
    raw, summary, plots = [], [], []
    for path in sorted(base.glob("*.json")):
        run = json.loads(path.read_text())
        dataset, profile = run["experiment"], run["profile"]
        shots = run.get("shots")
        records = run["records"]
        groups = defaultdict(list)
        for row in records:
            groups[row["method"]].append(row)
        lines += [f"## {dataset.replace('_',' ')} · {str(shots)+'-shot · ' if shots else ''}{profile}", ""]
        if dataset == "gaussian":
            lines += [run["assumptions"], "", "| Method | Seeds | Held-out X MSE | SD |",
                      "|---|---:|---:|---:|"]
            for method, rows in groups.items():
                values = [r["test_mse"] for r in rows]
                lines.append(f"| {LABELS[method]} | {len(rows)} | {st.mean(values):.4f} | {st.stdev(values) if len(values)>1 else 0:.4f} |")
            lines += ["", f"[Learning curves](reports/{path.stem}-curve.csv) · [Per-seed results](reports/{path.name})", ""]
            continue
        if profile == "pilot":
            lines += ["Fixed hyperparameters across the listed seeds. This measures one configuration from the published search space.", ""]
        elif profile == "paper":
            lines += ["Candidates were compared on validation accuracy. Test evaluation uses the selected configuration.", ""]
        lines += ["| Method | Seeds | Local mean | SD | Paper | Local − paper | Gain over target only |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        baseline = {r["seed"]:r["test_pct"] for r in groups.get("unimodal", [])}
        for method, rows in groups.items():
            if not rows:
                continue
            values = [r["test_pct"] for r in rows]
            avg = st.mean(values)
            sd = st.stdev(values) if len(values)>1 else 0.0
            ref = reference(dataset, method, shots)
            gain = st.mean([r["test_pct"]-baseline[r["seed"]] for r in rows]) if all(r["seed"] in baseline for r in rows) else None
            lines.append(f"| {LABELS.get(method,method)} | {len(rows)} | {avg:.2f}% | {sd:.2f} | "
                         f"{format(ref,'.2f')+'%' if ref is not None else '—'} | {format(avg-ref,'+.2f') if ref is not None else '—'} | "
                         f"{format(gain,'+.2f') if gain is not None else '—'} |")
            summary.append(dict(run=path.stem,dataset=dataset,shots=shots,profile=profile,method=method,seeds=len(rows),
                                mean_test_pct=avg,sample_sd=sd,paper_pct=ref,delta_to_paper_pp=avg-ref if ref is not None else None,
                                paired_gain_over_target_pp=gain))
            for r in rows:
                raw.append(dict(run=path.stem,dataset=dataset,shots=shots,profile=profile,method=method,seed=r["seed"],
                                validation_pct=r["validation_pct"],test_pct=r["test_pct"],correct=r["correct"],
                                test_examples=r["n_test"],seconds=r["seconds"],configuration=json.dumps(r["config"],sort_keys=True)))
        if "trimmed" in groups and "uml_init" in groups:
            initial = {r["seed"]:r["test_pct"] for r in groups["uml_init"]}
            delta = [r["test_pct"]-initial[r["seed"]] for r in groups["trimmed"] if r["seed"] in initial]
            if delta:
                lines += ["", f"Trimmed initialization versus ordinary text initialization averaged **{st.mean(delta):+.2f} percentage points** on matched seeds."]
        lines += ["", f"[Configurations and per-seed results](reports/{path.name})", ""]
        if profile=="pilot" and dataset in ("mustard","oxford_pets") and shots in (1,None):
            plots.extend(r for r in summary if r["run"]==path.stem and r["paper_pct"] is not None)
    lines += ["## Coverage", "",
              "Tables 1 and 2 require all their datasets and training regimes. Each measured run above has its own record. "
              "MIMIC-III and ImageNet-1K access remains unconfirmed. The nine-dataset improvement comparison will use matched 1-shot runs.", ""]
    if raw:
        write_csv(OUT / "per_seed.csv", raw, list(raw[0]))
        write_csv(OUT / "comparison.csv", summary, list(summary[0]))
    if plots:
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
    lines += ["[Per-seed accuracy and configuration](per_seed.csv) · [Summary CSV](comparison.csv)", ""]
    atomic_write(OUT / "report.md", lambda p: p.write_text("\n".join(lines)))
    status(f"Report: {OUT/'report.md'}")
