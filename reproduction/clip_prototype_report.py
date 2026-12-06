"""Aggregate the aligned-CLIP transfer with both encoders paired within each dataset."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from .common import atomic_write, file_hash, fingerprint, save_json
from .coverage import CLIP_ENCODERS, PROBE_METHODS, PUBLIC_VISION


PROTOCOL = Path(__file__).with_name("clip_prototype_trial.json")


def completed(root):
    cells = {}
    for path in (root/"clip-prototypes").glob("*/*/summary.json"):
        summary = json.loads(path.read_text())
        n = summary["images"]
        cfg = summary["inputs"]
        ds, enc = cfg["dataset"], cfg["encoder"]
        base = root/"checks/clip-fewshot/pilot"/enc/ds/"1shot/summary.json"
        if (ds not in PUBLIC_VISION or enc not in CLIP_ENCODERS or cfg["seeds"]!=[1,2,3]
                or cfg["shots"]!=1 or cfg["profile"]!="pilot" or cfg["protocol_sha256"]!=file_hash(PROTOCOL)
                or n<1 or summary["predictions"]!=21*n
                or summary["verified_baseline_predictions"]!=9*n
                or any(file_hash(path.parent/k)!=v for k,v in summary["evidence_sha256"].items())):
            raise ValueError(f"Invalid aligned prototype evidence at {path}")
        if not base.is_file() or cfg["baseline_sha256"]!=file_hash(base):
            continue
        with (path.parent/"per-seed.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        by_key = {(int(r["seed"]),r["arm"]):r for r in rows}
        arms = ["prototype", *PROBE_METHODS, *(m+"_prototype" for m in PROBE_METHODS)]
        if len(rows)!=21 or set(by_key)!={(seed,arm) for seed in (1,2,3) for arm in arms}:
            raise ValueError(f"Missing paired CLIP controls at {path}")
        if any(int(r["n_test"])!=n or not np.isclose(100*int(r["correct"])/n,float(r["accuracy"]),rtol=0,atol=1e-9)
               for r in rows):
            raise ValueError(f"Invalid CLIP test denominator at {path}")
        means = {arm:sum(100*int(by_key[s,arm]["correct"])/n for s in (1,2,3))/3 for arm in arms}
        cells[ds,enc] = (means,summary,path.parent)
    return cells


def contrast(cells, method, encoders):
    before, after = [], []
    for ds in PUBLIC_VISION:
        means = [cells[ds,enc][0] for enc in encoders]
        before.append(np.mean([r[method] for r in means]))
        after.append(np.mean([r[method+"_prototype"] for r in means]))
    delta = np.subtract(after,before)
    sample = np.random.default_rng(2025).choice(delta, (20000,len(delta)), replace=True)
    lo,hi = np.quantile(sample.mean(axis=1), [.025,.975])
    return dict(encoders="+".join(encoders), method=method, baseline_pct=float(np.mean(before)), combined_pct=float(np.mean(after)),
                delta_pp=float(delta.mean()), lower_95_pp=float(lo), upper_95_pp=float(hi),
                improved_datasets=int(np.count_nonzero(delta>0)))


def plot(root,cells,contrasts):
    folder = root/"clip-prototypes"
    path, marker = folder/"one-shot-transfer.png",folder/"plot.json"
    inputs = fingerprint([file_hash(Path(__file__)),*[file_hash(p/"summary.json") for _,_,p in (cells[k] for k in sorted(cells))]])
    if marker.is_file() and path.is_file():
        saved = json.loads(marker.read_text())
        if saved["inputs"]==inputs and saved["sha256"]==file_hash(path):
            return
    os.environ.setdefault("MPLCONFIGDIR",str(root/"matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    names = ("Oxford Pets","DTD","Caltech101","Oxford Flowers","UCF101","FGVC Aircraft","Stanford Cars","Food101","SUN397","Nine-dataset mean")
    colors = ("#66666f","#247ba0","#b84d50")
    labels = ("Image only","Ordinary UML","Text-initialized UML")
    fig = Figure(figsize=(9.7,5.9))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1,2,sharex=True,sharey=True)
    fig.subplots_adjust(left=.16,right=.99,top=.88,bottom=.18,wspace=.065)
    for ax,enc,title in zip(axes,CLIP_ENCODERS,("CLIP RN50","CLIP ViT-B/16"),strict=True):
        ax.axvline(0,color="#333",lw=.8)
        ax.axhline(8.5,color="#aaa",lw=.65)
        for method,color,label,off in zip(PROBE_METHODS,colors,labels,(-.19,0,.19),strict=True):
            gains = [cells[ds,enc][0][method+"_prototype"]-cells[ds,enc][0][method] for ds in PUBLIC_VISION]
            avg, = [r for r in contrasts if r["method"]==method and r["encoders"]==enc]
            ax.scatter(gains,np.arange(9)+off,c=color,s=26,label=label,zorder=3)
            ax.hlines(9+off,avg["lower_95_pp"],avg["upper_95_pp"],lw=1.6,color=color)
            ax.scatter(avg["delta_pp"],9+off,c=color,s=31,marker="D",zorder=3)
        ax.set_title(title,fontsize=12)
        ax.grid(axis="x",alpha=.16)
        ax.spines[["top","right","left"]].set_visible(False)
    axes[0].set_yticks(range(10),names)
    axes[0].set_ylim(9.65,-.65)
    fig.suptitle("Adding one labeled image prototype per class to a fixed classifier",fontsize=14)
    fig.supxlabel("Change in held-out accuracy (percentage points)",fontsize=11,y=.073)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.006),ncols=3,frameon=False)
    atomic_write(path,lambda dest:fig.savefig(dest,format="png",dpi=160))
    save_json(marker,dict(inputs=inputs,sha256=file_hash(path)))


def report_lines(root):
    from .report import write_csv
    cells = completed(root)
    if not cells:
        return []
    folder = root/"clip-prototypes"
    details = [dict(dataset=ds,encoder=enc,n_test=meta["images"],**means,per_seed=(p/"per-seed.csv").relative_to(root).as_posix(),
                    predictions=(p/"predictions.csv.gz").relative_to(root).as_posix())
               for (ds,enc),(means,meta,p) in sorted(cells.items())]
    write_csv(folder/"datasets.csv",details,list(details[0]))
    if len(cells)!=18:
        return ["## Support-prototype transfer to aligned CLIP", "",
                f"Completed {len(cells)} of 18 one-shot encoder/dataset pairs across three seeds. "
                "[Completed pairs and per-seed predictions](clip-prototypes/datasets.csv)", ""]
    contrasts = [contrast(cells,method,encoders) for encoders in (CLIP_ENCODERS, (CLIP_ENCODERS[0],), (CLIP_ENCODERS[1],))
                 for method in PROBE_METHODS]
    write_csv(folder/"contrasts.csv",contrasts,list(contrasts[0]))
    primary, = [r for r in contrasts if r["method"]=="uml_init" and "+" in r["encoders"]]
    plot(root,cells,contrasts)
    passing = primary["delta_pp"]>=1 and primary["lower_95_pp"]>0
    save_json(folder/"decision.json",dict(primary=primary,criterion_met=passing,protocol_sha256=file_hash(PROTOCOL),
              total_predictions=sum(s["predictions"] for _,s,_ in cells.values()),
              verified_baseline_predictions=sum(s["verified_baseline_predictions"] for _,s,_ in cells.values()),
              evidence_sha256={p:file_hash(folder/p) for p in ("datasets.csv","contrasts.csv")}))
    outcome = "met" if passing else "missed"
    lines = ["## One-shot support-prototype transfer to aligned CLIP", "",
             "Each pair shares the exact checkpoint, support and held-out images. The prototype uses the previously fixed equal-weight rule. "
             "The primary endpoint gives both encoders equal weight within each of the nine datasets. Its interval resamples whole datasets 20,000 times. "
             "Earlier work had used these datasets and baseline scores. [Recorded transfer protocol](../../reproduction/clip_prototype_trial.json)", "",
             "| Text-initialized UML | Baseline accuracy | With prototype | Paired gain in pp (95% interval) |",
             "|---|---:|---:|---:|"]
    for r,label in zip((r for r in contrasts if r["method"]=="uml_init"),("Both encoders","RN50","ViT-B/16"),strict=True):
        lines.append(f"| {label} | {r['baseline_pct']:.2f}% | {r['combined_pct']:.2f}% | "
                     f"{r['delta_pp']:+.2f} ({r['lower_95_pp']:+.2f}, {r['upper_95_pp']:+.2f}) |")
    ordinary, = [r for r in contrasts if r["method"]=="uml" and "+" in r["encoders"]]
    lines += ["",f"The primary result {outcome} the prespecified requirement of a 1.00-point increase and a positive lower bound. "
              f"For ordinary UML the same intervention changed {ordinary['baseline_pct']:.2f}% to {ordinary['combined_pct']:.2f}% across the two encoders, "
              f"a gain of {ordinary['delta_pp']:+.2f} points ({ordinary['lower_95_pp']:+.2f}, {ordinary['upper_95_pp']:+.2f}). "
              "[All seven readouts and per-image predictions](clip-prototypes/datasets.csv) · "
              "[Image-only and ordinary UML controls](clip-prototypes/contrasts.csv) · [Primary decision](clip-prototypes/decision.json)", "",
              "![Per-dataset changes after adding the support prototype](clip-prototypes/one-shot-transfer.png)", ""]
    audit = folder/"float64/summary.json"
    if audit.is_file():
        check = json.loads(audit.read_text())
        if any(check["sources"][f"{e}/{ds}"]!=file_hash(p/"summary.json") for (ds,e),(_,_,p) in cells.items()):
            return lines
        if (check["predictions"] != sum(s["predictions"] for _,s,_ in cells.values())
                or any(file_hash(audit.parent/k)!=v for k,v in check["evidence_sha256"].items())):
            raise ValueError("The float64 prototype replay refers to different evidence")
        lines += [f"An independent CPU float64 implementation reconstructed all {check['predictions']:,} decisions from the raw support rows and class weights. "
                  f"{check['differences']} class choices differed. The independently computed primary gain was {check['primary']['delta_pp']:+.4f} points. "
                  "[Paired counts by seed and arm](clip-prototypes/float64/per-seed-arm.csv) · "
                  "[Every disagreement and its score margin](clip-prototypes/float64/differences.csv)", ""]
    return lines
