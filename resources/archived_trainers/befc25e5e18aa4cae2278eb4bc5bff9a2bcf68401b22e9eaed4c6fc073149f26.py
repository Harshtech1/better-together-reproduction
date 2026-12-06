"""Account for the actual caption ranges in appendix Figures 16–31."""
import json
from pathlib import Path

from .common import file_hash
from .ratio_reference import APPENDIX


def measured(root):
    reference = file_hash(Path(__file__).with_name("ratio_appendix_reference.csv"))
    result = {}
    for fig,(dataset,maximum,_) in APPENDIX.items():
        dest = root/"ratio-appendix"/f"figure{fig}"
        if not (dest/"protocol.json").is_file():
            continue
        protocol = json.loads((dest/"protocol.json").read_text())
        if (protocol["figure"]!=fig or protocol["max_captions"]!=maximum or protocol["dataset"]!=dataset
                or protocol["reference_sha256"]!=reference or protocol["samples_sha256"]!=file_hash(dest/"samples.json")
                or protocol["source_sha256"]!=file_hash(root/protocol["source"]/"points.csv")):
            raise ValueError(f"Wrong figure, caption range or inputs at {dest}")
        counts = {}
        for m in range(maximum+1):
            folder = dest/f"{m}captions"
            path = folder/"summary.json"
            if not path.is_file():
                continue
            run = json.loads(path.read_text())
            if (run["count"]!=m or run["protocol"]!=protocol or run["checkpoints"]!=15
                    or run["predictions"]!=15*protocol["n_test"]
                    or any(file_hash(folder/k)!=h for k,h in run["evidence_sha256"].items())):
                raise ValueError(f"Wrong checkpoint count or test evidence for {folder}")
            counts[m] = file_hash(path)
        full = None
        if (dest/"summary.json").is_file():
            full = json.loads((dest/"summary.json").read_text())
            if (len(counts)!=maximum+1 or full["captions"]!={str(m):h for m,h in counts.items()}
                    or full["coordinates"]!=5*(maximum+1) or full["checkpoints"]!=3*full["coordinates"]
                    or full["reference_sha256"]!=reference or any(file_hash(dest/k)!=h for k,h in full["evidence_sha256"].items())):
                raise ValueError(f"Incomplete assembled budget surface at {dest}")
        result[fig] = (counts,full,dest)
    return result


def report_lines(root):
    from .ratio import PUBLISHED,PUBLISHED_CLIP
    data = measured(root)
    lines = ["## Full image and caption ranges in Figures 16–31","",
             "The Oxford Pets figures cover zero to five captions per class. The appendix extends to 15 captions on nine panels and "
             "16 on seven panels. Together the appendix panels contain 1,315 integer budget coordinates. The local extension checks "
             "the existing heads through five captions and fits additional heads on the same nested supports through each panel's maximum. "
             "Every coordinate uses three seeds. The reconstructions initialize class weights from their sampled descriptions. "
             "The PDF shows interpolated contours and omits the underlying point accuracies and sampling indices. "
             "[Printed ranges, bands and sampling coordinates](../../reproduction/ratio_appendix_reference.csv)","",
             "| Figure | Dataset | Encoder | Caption range | Verified coordinates | Paper words/image | Local full-range words/image | Evidence |",
             "|---:|---|---|---|---:|---:|---:|---|"]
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
        lines.append(f"| {fig} | {dataset.replace('_',' ')} | {encoder} | 0–{maximum} | {5*len(counts)}/{5*(maximum+1)} | "
                     f"{paper} | {estimate} | {evidence} |")
    return lines+[""]
