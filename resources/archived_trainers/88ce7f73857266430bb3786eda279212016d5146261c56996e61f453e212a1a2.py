"""Report the explicitly alternate-support full-class RN50 comparison in Table 22."""
import json
import statistics

from .common import atomic_write, file_hash
from .coverage import PUBLIC_VISION
from .native_clip_normalization import result_folder
from .report import write_csv


def report_lines(root):
    base=root/"imagenet-rn50"
    marker=base/"inputs/summary.json"
    if not marker.is_file():
        return []
    source=json.loads(marker.read_text())
    if source["identity"]["matched_evaluation"]!=file_hash(root/"imagenet-esc/inputs/summary.json"):
        raise ValueError("The RN50 inputs use a different held-out image correspondence")
    lines=["## Table 22 on all 1,000 ImageNet classes with alternate training support","",
           f"The named TARP caches cover {source['distinct_source_images']:,} distinct training or validation images. "
           f"All {source['duplicate_top1']:,}/{source['duplicate_pairs']:,} repeated-image checks found the expected nearest "
           "neighbor within the class. Each training image averages ten augmented views. All 50,000 evaluation photographs "
           "were independently matched between two RN50 releases. "
           f"The cache contains {source['original_occurrences']:,} of the {source['requested']:,} image occurrences requested "
           "across the original fifteen splits. Missing examples were replaced within the same class and original partition. "
           "[Overlap per seed](imagenet-rn50/inputs/overlap.csv) · [Every original and replacement filename](imagenet-rn50/inputs/occurrences.csv)",""]
    prior=base/"caption-prior/summary.json"
    if prior.is_file():
        init=json.loads(prior.read_text())
        if (init["inputs"]["image"]!=file_hash(marker) or init["inputs"]["text"]!=file_hash(base/"text/summary.json") or
                any(file_hash(prior.parent/p)!=h for p,h in init["files"].items())):
            raise ValueError("The RN50 caption-only classifier references different inputs")
        row=next(r for r in init["results"] if r["release"]=="test")
        lines += [f"The class means of the 30,000 CuPL captions classify {row['correct']:,}/{row['images']:,} evaluation "
                  f"photographs correctly before any image or text training updates ({row['test_pct']:.2f}%). "
                  "[Caption classifier scores](imagenet-rn50/caption-prior/accuracy.csv)",""]
    output=[]
    for profile in ("pilot","paper"):
        for summary in sorted((base/"table22"/profile).glob("*shot/summary.json")):
            cell=json.loads(summary.read_text())
            if (cell["validation_candidates"]!=(9 if profile=="pilot" else 378) or cell["runs"]!=9 or
                    cell["input_evidence"]["image"]!=file_hash(marker) or cell["input_evidence"]["text"]!=file_hash(base/"text/summary.json") or
                    any(file_hash(summary.parent/p)!=h for p,h in cell["files"].items())):
                raise ValueError("The Table 22 ImageNet results disagree with their supporting evidence")
            k=cell["shots"]
            for row in cell["comparisons"]:
                comparable=[]
                if profile=="pilot":
                    for ds in PUBLIC_VISION:
                        meta=result_folder(root,ds,"clip_rn50",k)/"summary.json"
                        if meta.is_file():
                            found=next(r for r in json.loads(meta.read_text())["comparisons"] if r["method"]==row["method"])
                            comparable.append((found["unit_pct"],found["paper_pct"]))
                ten,printed=None,None
                if len(comparable)==9:
                    comparable.append((row["local_pct"],row["paper_pct"]))
                    ten,printed=map(statistics.mean,zip(*comparable))
                output.append(dict(profile=profile,shots=k,method=row["method"],imagenet_pct=row["local_pct"],paper_pct=row["paper_pct"],
                                   second_pct=row["second_pct"],ten_pct=ten,ten_paper=printed,
                                   evidence=(summary.parent/"per-run.csv").relative_to(root).as_posix()))
    if output:
        write_csv(base/"table22/comparison.csv",output,list(output[0]))
        lines += ["| Settings | Shots | Method | ImageNet local / paper | Second release | Ten-dataset local / paper |",
                  "|---|---:|---|---:|---:|---:|"]
        for r in sorted(output,key=lambda x:(x["profile"],x["shots"],x["method"])):
            ten="Pending" if r["ten_pct"] is None else f"{r['ten_pct']:.2f} / {r['ten_paper']:.2f}"
            lines.append(f"| {r['profile']} | {r['shots']} | {r['method']} | [{r['imagenet_pct']:.2f} / "
                         f"{r['paper_pct']:.2f}]({r['evidence']}) | {r['second_pct']:.2f} | {ten} |")
        lines += ["","The ten-dataset mean uses the same unit-norm convention on every benchmark and weights each dataset equally. "
                  "[Completed settings](imagenet-rn50/table22/comparison.csv)",""]
    atomic_write(root/"imagenet-table22.md",lambda p:p.write_text("\n".join(lines)+"\n"))
    return lines
