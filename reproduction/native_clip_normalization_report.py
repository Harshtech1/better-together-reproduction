"""Report the held-aside native benchmark test of feature normalization."""
import itertools
import json
import os

import numpy as np

from .common import atomic_write, file_hash, fingerprint, save_json
from .coverage import CLIP_ENCODERS, CLIP_SHOTS, PUBLIC_VISION
from .native_clip_normalization import result_folder
from .report import write_csv


def plot_primary(root, rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    top = root / "native-clip-normalization"
    image, marker = top / "one-shot.png", top / "one-shot-figure.json"
    keys = ("encoder", "dataset", "raw_pct", "unit_pct", "paper_pct")
    identity = fingerprint([[r[key] for key in keys] for r in rows])
    if marker.is_file() and image.is_file():
        saved = json.loads(marker.read_text())
        if saved["inputs"] == identity and saved["image"] == file_hash(image):
            return
    names = dict(dtd="DTD", caltech101="Caltech101", oxford_flowers="Oxford Flowers", ucf101="UCF101",
                 fgvc_aircraft="FGVC Aircraft", stanford_cars="Stanford Cars", food101="Food101", sun397="SUN397")
    lookup = {(r["encoder"], r["dataset"]): r for r in rows}
    datasets = sorted(names, key=lambda d: lookup["clip_vit_b16", d]["paper_pct"], reverse=True)
    figure = Figure(figsize=(9.5, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for axis, (encoder, label) in zip(axes, (("clip_rn50","CLIP ResNet-50"), ("clip_vit_b16","CLIP ViT-B/16")), strict=True):
        for i, ds in enumerate(datasets):
            row = lookup[encoder, ds]
            axis.hlines(i, row["raw_pct"], row["unit_pct"], color="#a6b1b6", linewidth=1.4, zorder=1)
            for key, offset, shape, color, title in (("raw_pct", 0, "s", "#68727e", "Raw"),
                                                    ("unit_pct", 0, "o", "#08796f", "Unit norm"),
                                                    ("paper_pct", -.2, "D", "#984e30", "Paper")):
                axis.scatter(row[key], i+offset, marker=shape, s=34, color=color, zorder=3, label=title if i==0 else None)
        axis.set_title(label, fontsize=11)
        axis.set_xlim(0, 100)
        axis.set_xticks(range(0, 101, 20))
        axis.set_xlabel("Test accuracy (%)")
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=.2)
        axis.tick_params(axis="y", length=0, pad=6)
        axis.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(range(len(datasets)), [names[d] for d in datasets])
    axes[0].set_ylim(len(datasets)-.5, -.65)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle("One-shot UML on the eight held-aside datasets", fontsize=14)
    atomic_write(image, lambda p: figure.savefig(p, format="png", dpi=170))
    save_json(marker, dict(inputs=identity, image=file_hash(image)))


def report_lines(root):
    top = root / "native-clip-normalization"
    design = top / "design.json"
    if not design.is_file():
        return []
    registration = file_hash(design)
    rows = []
    for k, encoder, ds in itertools.product(CLIP_SHOTS, CLIP_ENCODERS, PUBLIC_VISION):
        folder = result_folder(root,ds,encoder,k)
        marker = folder/"summary.json"
        if not marker.is_file():
            continue
        result = json.loads(marker.read_text())
        if any(file_hash(folder/p)!=h for p,h in result["files"].items()):
            raise ValueError("The native feature normalization evidence changed")
        if (ds,encoder,k) == ("oxford_pets","clip_vit_b16",1):
            if file_hash(marker) != json.loads(design.read_text())["development_sha256"]:
                raise ValueError("The normalization development result changed")
        else:
            source = root / "checks/clip-fewshot/pilot" / encoder / ds / f"{k}shot/summary.json"
            if result["identity"]["registration"]!=registration or result["identity"]["native"]!=file_hash(source):
                raise ValueError("The native normalization study references a different audited cohort")
        for r in result["comparisons"]:
            rows.append(dict(dataset=ds,encoder=encoder,shots=k,method=r["method"],raw_pct=r["raw_pct"],unit_pct=r["unit_pct"],
                             paper_pct=r["paper_pct"],gain_pp=r["gain_pp"],lower_pp=r["lower_pp"],upper_pp=r["upper_pp"],
                             raw_gap=abs(r["raw_pct"]-r["paper_pct"]),unit_gap=abs(r["unit_pct"]-r["paper_pct"]),
                             evidence=(folder/"per-run.csv").relative_to(root).as_posix()))
    if not rows:
        return []
    write_csv(top/"comparison.csv",rows,list(rows[0]))
    primary = []
    lines = ["## Native Tables 22 and 23 with unit-normalized embeddings", "",
             "The one-shot Oxford Pets ViT-B/16 result informed this analysis. Its primary comparison uses the other "
             "eight datasets and ordinary UML. Each dataset contributes one absolute gap between its three-seed accuracy "
             "and the published result, in percentage points. The results file gives the accuracy and signed change for each method and dataset. "
             "[Design](native-clip-normalization/design.json) · [All completed settings](native-clip-normalization/comparison.csv)","",
             "| Encoder | Held-aside datasets | Mean absolute gap, raw | Mean absolute gap, unit norm | Reduction, pp [95%] |",
             "|---|---:|---:|---:|---:|"]
    for enc in CLIP_ENCODERS:
        group = [r for r in rows if r["shots"]==1 and r["encoder"]==enc and r["dataset"]!="oxford_pets" and r["method"]=="uml"]
        if len(group)!=8:
            lines.append(f"| {enc} | {len(group)}/8 | Pending | Pending | Pending |")
            continue
        raw, unit = (np.array([r[key] for r in group]) for key in ("raw_gap","unit_gap"))
        reduction = raw-unit
        sampled = np.random.default_rng(2025).choice(reduction,(20000,8),replace=True).mean(1)
        lo,hi = np.quantile(sampled,[.025,.975])
        primary.append(dict(encoder=enc,datasets=8,raw_gap=float(raw.mean()),unit_gap=float(unit.mean()),
                            reduction_pp=float(reduction.mean()),lower_pp=float(lo),upper_pp=float(hi),closer=int((reduction>0).sum())))
        lines.append(f"| {enc} | 8/8 | {raw.mean():.2f} | {unit.mean():.2f} | {reduction.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    if primary:
        write_csv(top/"primary.csv",primary,list(primary[0]))
        lines += ["","[Paired intervals resampling datasets](native-clip-normalization/primary.csv)"]
    if len(primary)==2:
        os.environ.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
        plot_primary(root, [r for r in rows if r["shots"]==1 and r["method"]=="uml" and r["dataset"]!="oxford_pets"])
        lines += ["", "![Raw, unit-normalized and published accuracies](native-clip-normalization/one-shot.png)"]
    lines += ["", f"Completed {len(rows)//3}/90 native conditions. Each condition includes image only, ordinary UML and "
              "text-initialized UML for the original three seeds.",""]
    comparable = []
    for k in CLIP_SHOTS:
        image_file = root / "imagenet-vitb16/table23/pilot" / f"{k}shot/summary.json"
        if not image_file.is_file():
            continue
        image = json.loads(image_file.read_text())
        if any(file_hash(image_file.parent/p)!=h for p,h in image["files"].items()):
            raise ValueError("The 1,000-class ImageNet row changed")
        for ir in image["comparison"]:
            group = [r for r in rows if r["shots"]==k and r["encoder"]=="clip_vit_b16" and r["method"]==ir["method"]]
            if len(group)==9:
                comparable.append(dict(shots=k,method=ir["method"],datasets=10,
                         unit_pct=float(np.mean([r["unit_pct"] for r in group]+[ir["local_pct"]])),
                         paper_pct=float(np.mean([r["paper_pct"] for r in group]+[ir["paper_pct"]]))))
    if comparable:
        write_csv(top/"ten-datasets.csv",comparable,list(comparable[0]))
        lines+=["All ten datasets use unit-normalized features. The ImageNet training crop and inferred filename order "
                "are described in the Table 23 comparison. Each column gives local and published accuracy. "
                "[Ten-dataset means](native-clip-normalization/ten-datasets.csv)","",
                "| Shots | Image only | Ordinary UML | Text-initialized UML |","|---:|---:|---:|---:|"]
        for k in sorted({r["shots"] for r in comparable}):
            records = {r["method"]:r for r in comparable if r["shots"]==k}
            lines.append(f"| {k} | " + " | ".join(f"{records[m]['unit_pct']:.2f} / {records[m]['paper_pct']:.2f}"
                         for m in ("unimodal","uml","uml_init")) + " |")
        lines.append("")
    for summary in sorted((top/"validation-grid").glob("*/*/*shot/summary.json")):
        cell = json.loads(summary.read_text())
        folder = summary.parent
        if (cell["validation_candidates"]!=378 or cell["identity"]["registration"]!=file_hash(folder/"design.json")
                or any(file_hash(folder/p)!=h for p,h in cell["files"].items())):
            raise ValueError("The validation-selected normalized CLIP results changed")
        e,d,k = cell["encoder"],cell["dataset"],cell["shots"]
        for row in cell["comparisons"]:
            evidence = (folder/"per-run.csv").relative_to(root).as_posix()
            lines.append(f"With independent validation selection, {e} {d} {k}-shot {row['method']} scored "
                         f"{row['raw_pct']:.2f}% with raw features and {row['unit_pct']:.2f}% with unit-normalized "
                         f"features. The paper gives {row['paper_pct']:.2f}%. [Per-run results]({evidence})")
            lines.append("")
    atomic_write(root/"native-clip-normalization.md",lambda p:p.write_text("\n".join(lines)+"\n"))
    return lines
