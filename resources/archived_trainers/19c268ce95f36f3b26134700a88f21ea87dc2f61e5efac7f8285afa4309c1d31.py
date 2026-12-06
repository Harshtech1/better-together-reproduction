"""Summarize the checked Oxford Pets image and caption budget surfaces."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from .common import atomic_write, file_hash


def completed(root):
    result = {}
    for path in sorted((root/"ratio-figures").glob("*/*/summary.json")):
        r = json.loads(path.read_text())
        source = root/r["source"]
        key = r["encoder"],r["head"]
        if (key!=(path.parent.parent.name,path.parent.name) or r["checkpoints"]!=90 or r["predictions"]!=90*3669
                or r["reference_sha256"]!=file_hash(Path(__file__).with_name("ratio_figure_reference.csv"))
                or any(file_hash(source/f)!=h for f,h in r["source_sha256"].items())
                or any(file_hash(path.parent/f)!=h for f,h in r["evidence_sha256"].items())):
            raise ValueError(f"Oxford Pets contour evidence changed at {path}")
        result[key] = (path.parent,r)
    return result


def plot(root, data):
    os.environ.setdefault("MPLCONFIGDIR",str(root/"matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    encoders = (("clip_rn50","CLIP RN50"),("dino","DINOv2 + OpenLLaMA"))
    heads = (("text","Text initialization"),("random","Random initialization"))
    matrices = {}
    for key,(directory,_) in data.items():
        with (directory/"bands.csv").open(newline="") as stream:
            matrix = np.zeros((6,5))
            for row in csv.DictReader(stream):
                acc = float(row["local_pct"])
                lower,upper = float(row["tick_low_pct"])-.5,float(row["tick_high_pct"])+.5
                matrix[int(row["captions_per_class"]),int(row["images_per_class"])-1] = acc-np.clip(acc,lower,upper)
            matrices[key] = matrix
    limit = max(1,int(np.ceil(max(abs(v).max() for v in matrices.values()))))
    fig,axes = plt.subplots(2,2,figsize=(8.5,6.6),sharex=True,sharey=True,layout="constrained")
    for i,(encoder,name) in enumerate(encoders):
        for j,(head,label) in enumerate(heads):
            ax = axes[i,j]
            values = matrices[encoder,head]
            colors = ax.imshow(values,origin="lower",cmap="RdBu_r",vmin=-limit,vmax=limit,aspect="auto")
            ax.set(title=f"{name}\n{label}",xticks=range(5),xticklabels=range(1,6),yticks=range(6))
            for (m,n),v in np.ndenumerate(values):
                text = "0" if v==0 else f"{v:+.1f}"
                ax.text(n,m,text,ha="center",va="center",fontsize=8,color="white" if abs(v)>.55*limit else "#252525")
    fig.supxlabel("Training images per class")
    fig.supylabel("Training captions per class")
    fig.colorbar(colors,ax=axes,label="Local accuracy relative to the printed band (pp)",shrink=.83)
    atomic_write(root/"ratio-figures/paper-bands.png",lambda tmp:fig.savefig(tmp,dpi=165,format="png"))
    plt.close(fig)


def report_lines(root):
    data = completed(root)
    if not data:
        return []
    lines = ["## Oxford Pets image and caption budgets in Figures 8 and 9","",
             "Each surface uses five image budgets, six caption budgets and three seeds. Replaying the classifiers checks the "
             "sampled image and caption indices, validation scores and all held-out decisions. Independent image and caption slope "
             "contrasts recover the fitted plane. The sensitivity column refits the 25 coordinates with at least one caption. "
             "A positive exchange rate requires positive slopes for both modalities.","",
             "| Encoder | Head initialization | Paper words/image | Local words/image, 0–5 captions | Local words/image, 1–5 captions | Points inside printed band | Evidence |",
             "|---|---|---:|---:|---:|---:|---|"]
    for encoder,head in (("clip_rn50","text"),("clip_rn50","random"),("dino","text"),("dino","random")):
        if (encoder,head) not in data:
            continue
        dest,r = data[encoder,head]
        fits = ["Undefined" if f["words_per_image"] is None else f"{f['words_per_image']:.1f}" for f in r["fits"]]
        rel = dest.relative_to(root)
        name = "CLIP RN50" if encoder=="clip_rn50" else "DINOv2 + OpenLLaMA"
        lines.append(f"| {name} | {head.capitalize()} | {r['paper_words']} | {fits[0]} | {fits[1]} | {r['inside_band']}/30 | "
                     f"[Seed-level slopes]({rel}/per-seed-slopes.csv) · [Checkpoints]({rel}/per-checkpoint.csv) · "
                     f"[Image predictions]({rel}/predictions.pt) · [Band comparisons]({rel}/bands.csv) |")
    lines += ["","The printed contours give accuracy bands at integer coordinates. Each boundary has a half-point allowance "
              "for rounding in the color-bar label. The figure omits the caption sampling indices, mean word count and head initialization. "
              "The local word counts use the sampled released descriptions. [Printed bands and pixel coordinates](../../reproduction/ratio_figure_reference.csv)",""]
    if len(data)==4:
        weights = set()
        for folder,_ in data.values():
            with (folder/"per-checkpoint.csv").open(newline="") as stream:
                weights.update(r["checkpoint_sha256"] for r in csv.DictReader(stream))
        total = sum(r["predictions"] for _,r in data.values())
        lines += [f"The four surfaces account for {total:,} held-out decisions and {len(weights)} distinct weight files. "
                  "The zero-caption controls recur across initializations.",""]
        plot(root,data)
        lines += ["![Local accuracy deviations from the v1 plotted bands](ratio-figures/paper-bands.png)",""]
    return lines
