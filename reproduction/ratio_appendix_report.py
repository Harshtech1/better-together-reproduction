"""Account for the actual caption ranges in appendix Figures 16–31."""
import csv
import json
import os
from pathlib import Path

from .common import atomic_write, file_hash, save_json
from .ratio_reference import APPENDIX


def measured(root):
    reference = file_hash(Path(__file__).with_name("ratio_appendix_reference.csv"))
    result = {}
    for fig,(dataset,maximum,_) in APPENDIX.items():
        dest = root/"ratio-appendix"/f"figure{fig}"
        if not (dest/"protocol.json").is_file():
            continue
        protocol = json.loads((dest/"protocol.json").read_text())
        if protocol["reference_sha256"]!=reference:
            continue
        if (protocol["figure"]!=fig or protocol["max_captions"]!=maximum or protocol["dataset"]!=dataset
                or protocol["samples_sha256"]!=file_hash(dest/"samples.json")
                or protocol["source_sha256"]!=file_hash(root/protocol["source"]/"points.csv")):
            raise ValueError(f"Wrong figure, caption range or inputs at {dest}")
        counts = {}
        for m in range(maximum+1):
            folder = dest/f"{m}captions"
            path = folder/"summary.json"
            if not path.is_file():
                continue
            run = json.loads(path.read_text())
            if run["protocol"]!=protocol:
                continue
            if (run["count"]!=m or run["checkpoints"]!=15
                    or run["predictions"]!=15*protocol["n_test"]
                    or any(file_hash(folder/k)!=h for k,h in run["evidence_sha256"].items())):
                raise ValueError(f"Wrong checkpoint count or test evidence for {folder}")
            counts[m] = file_hash(path)
        full = None
        if len(counts)==maximum+1 and (dest/"summary.json").is_file():
            full = json.loads((dest/"summary.json").read_text())
            if full["reference_sha256"]!=reference:
                result[fig] = (counts,None,dest)
                continue
            if (len(counts)!=maximum+1 or full["captions"]!={str(m):h for m,h in counts.items()}
                    or full["coordinates"]!=5*(maximum+1) or full["checkpoints"]!=3*full["coordinates"]
                    or full["reference_sha256"]!=reference or any(file_hash(dest/k)!=h for k,h in full["evidence_sha256"].items())):
                raise ValueError(f"Incomplete assembled budget surface at {dest}")
        result[fig] = (counts,full,dest)
    return result


def plot_surface(root,dest,full):
    source = dest/"comparison.csv"
    output, marker = dest/"curves.png",dest/"plot.json"
    identity = dict(data=file_hash(source),renderer=file_hash(Path(__file__)))
    if marker.is_file() and output.is_file() and json.loads(marker.read_text())==identity:
        return
    os.environ.setdefault("MPLCONFIGDIR",str(root/"matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig,axes = plt.subplots(1,5,figsize=(11.4,3.7),sharex=True,sharey=True,layout="constrained")
    cap = full["max_captions"]
    for n,ax in enumerate(axes,1):
        points = sorted((r for r in rows if int(r["images_per_class"])==n),key=lambda r:int(r["captions_per_class"]))
        x = [int(r["captions_per_class"]) for r in points]
        band = ax.fill_between(x,[float(r["tick_low_pct"])-.5 for r in points],[float(r["tick_high_pct"])+.5 for r in points],
                               color="#cbd2d8",step="mid",label="Published accuracy band")
        line, = ax.plot(x,[float(r["local_pct"]) for r in points],"o-",color="#146474",ms=3,lw=1.5,
                        label="Local three-seed accuracy")
        ax.set(title=f"{n} image"+("s" if n>1 else ""),xticks=(0,5,10,cap))
        ax.grid(axis="y",alpha=.22)
    axes[0].set_ylabel("Held-out accuracy (%)")
    axes[2].set_xlabel("Captions per class")
    fig.legend([band,line],[band.get_label(),line.get_label()],loc="outside lower center",ncols=2,frameon=False)
    atomic_write(output,lambda tmp:fig.savefig(tmp,dpi=165,format="png"))
    plt.close(fig)
    save_json(marker,identity)


def report_lines(root):
    from .ratio import PUBLISHED,PUBLISHED_CLIP
    data = measured(root)
    lines = ["## Full image and caption ranges in Figures 16–31","",
             "The Oxford Pets figures cover zero to five captions per class. The appendix extends to 15 captions on all eight DINOv2 panels and "
             "16 on all eight CLIP panels. Together the appendix panels contain 1,320 integer budget coordinates. The local extension checks "
             "the existing heads through five captions and fits additional heads on the same nested supports through each panel's maximum. "
             "Every coordinate uses three seeds. The reconstructions initialize class weights from their sampled descriptions. "
             "The plane gives equal weight to all integer coordinates. The conversion to words uses the mean caption length in each "
             "seed's largest nested sample, averaged across the three seeds. "
             "The PDF shows interpolated contours and omits the underlying point accuracies and sampling indices. "
             "[Printed ranges, bands and sampling coordinates](../../reproduction/ratio_appendix_reference.csv)","",
             "| Figure | Dataset | Encoder | Caption range | Verified coordinates | Paper words/image | Local full-range words/image | Evidence |",
             "|---:|---|---|---|---:|---:|---:|---|"]
    examples = []
    for fig,(dataset,maximum,_) in APPENDIX.items():
        counts,full,dest = data.get(fig,({},None,None))
        encoder = "DINOv2 + OpenLLaMA" if fig<24 else "CLIP RN50"
        paper = (PUBLISHED if fig<24 else PUBLISHED_CLIP)[dataset]
        estimate = "Pending"
        evidence = "—"
        if counts:
            rel = dest.relative_to(root)
            endpoint = max(counts)
            evidence = f"[{endpoint}-caption seed counts]({rel}/{endpoint}captions/per-seed.csv) · [Sampled rows]({rel}/samples.json)"
        if full is not None:
            words = full["words_per_image"]
            estimate = "Undefined" if words is None else f"{words:.1f}"
            evidence += f" · [Full surface]({rel}/comparison.csv) · [Slopes]({rel}/slopes.csv)"
            plot_surface(root,dest,full)
            evidence += f" · [Budget curves]({rel}/curves.png)"
            audit = dest/"prediction-audit/summary.json"
            if audit.is_file():
                checked = json.loads(audit.read_text())
                if checked["source"]==file_hash(dest/"summary.json"):
                    evidence += f" · [Image-paired uncertainty]({rel}/prediction-audit/summary.json)"
                    if fig==27:
                        all_budgets,positive = checked["outcomes"]
                        original = json.loads((dest/"protocol.json").read_text())["source"]
                        short = json.loads((root/original/"summary.json").read_text())["plane"]["words_per_image"]
                        bounds = all_budgets["positive_draw_words_per_image_95"]
                        if short is not None and words is not None and bounds and all_budgets["draws_with_positive_slopes"]==checked["samples"]:
                            examples += [f"On DTD the 0–5 caption estimate was {short:.1f} words per image. Across 0–16 captions it was "
                                         f"{words:.1f} (95% paired image-bootstrap interval {bounds[0]:.1f} to {bounds[1]:.1f}), compared with "
                                         f"{paper} in Figure 27. Over 1–16 captions the caption slope was {positive['caption_slope']:+.3f} "
                                         "percentage points per caption. These intervals condition on the three fitted seeds.",
                                         "",f"![Published and local DTD budget curves]({rel}/curves.png)",""]
        lines.append(f"| {fig} | {dataset.replace('_',' ')} | {encoder} | 0–{maximum} | {5*len(counts)}/{5*(maximum+1)} | "
                     f"{paper} | {estimate} | {evidence} |")
    return lines+[""]+examples
