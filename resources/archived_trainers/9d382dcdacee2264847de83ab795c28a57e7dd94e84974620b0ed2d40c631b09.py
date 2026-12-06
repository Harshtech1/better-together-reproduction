"""Summarize SUN397 prompt experiments alongside the corresponding published curves."""
import csv
import json
import os

from .common import OUT, atomic_write, file_hash
from .coverage import CLIP_SHOTS, prompt_runs
from .prompt_reference import TEXT_SHOTS


def audited(root, profile):
    found = {}
    for study in ("counts","granularity"):
        for shot,(source,summary) in prompt_runs(root,study,profile).items():
            folder = root/"checks/prompts"/profile/study/f"{shot}shot"
            path = folder/"summary.json"
            if not path.is_file():
                continue
            checked = json.loads(path.read_text())
            if (checked["checkpoints"]!=summary["checkpoints"] or checked["validation_candidates"]!=summary["fits"]
                    or checked["plot_points"]!=len(summary["comparison"]) or checked["test_predictions"]!=19850*checked["checkpoints"]
                    or any(file_hash(source/k)!=v for k,v in checked["sources"].items())
                    or any(file_hash(folder/k)!=v for k,v in checked["evidence_sha256"].items())):
                raise ValueError(f"Prompt figure replay evidence disagrees at {path}")
            found[study,shot] = (checked,folder)
    return found


def audit_lines(root):
    lines = []
    for profile in ("pilot","paper"):
        checked = audited(root,profile)
        if not checked:
            continue
        checkpoints = set()
        for (study,shot),(r,p) in sorted(checked.items()):
            with (p/"per-checkpoint.csv").open(newline="") as f:
                checkpoints.update(row["candidate"] for row in csv.DictReader(f))
            lines.append(f"| {profile} | {study} | {shot} | {r['plot_points']} | {r['validation_candidates']} | {r['test_predictions']:,} | "
                         f"[Run counts and hashes]({(p/'per-checkpoint.csv').relative_to(root)}) · [Test vectors]({(p/'predictions.pt').relative_to(root)}) |")
        if len(checked)==10:
            total = sum(r["test_predictions"] for r,_ in checked.values())
            lines.append(f"| {profile} | Both studies | All five | 110 | {sum(r['validation_candidates'] for r,_ in checked.values()):,} | "
                         f"{total:,} | {len(checkpoints)} distinct selected checkpoints |")
    if not lines:
        return []
    return ["## Independent SUN397 prompt replay", "",
            "The replay checks the ordered CuPL caption rows, the 397 class-name prompts, validation choices and each selected classifier's held-out predictions. "
            "The two experiments share their image-only controls. Decision counts include a control each time it appears in a study.", "",
            "| Settings | Study | Image shots | Published points | Validation fits | Test decisions | Evidence |",
            "|---|---|---:|---:|---:|---:|---|",*lines,""]


def plot_panels(study, profile, data):
    os.environ.setdefault("MPLCONFIGDIR", str(OUT/"matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if study == "granularity":
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
        panels = [(axis, [r for r in data if r["figure"] == number], "shots", CLIP_SHOTS, "prompt", title)
                  for axis,number,title in zip(axes,(33,34),("Random initialization","Text initialization"))]
        groups = {"none": ("Image only", "#4c5762"), "vanilla": ("Class name", "#bb651b"), "cupl": ("CuPL descriptions", "#226e8c")}
    else:
        fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.7), layout="constrained")
        panels = [(axis, [r for r in data if r["shots"] == shot], "text_shots", TEXT_SHOTS, "method", f"{shot} image shot"+("s" if shot!=1 else ""))
                  for axis,shot in zip(axes.flat,CLIP_SHOTS)]
        axes.flat[-1].set_visible(False)
        groups = {"uml": ("Random initialization", "#bb651b"), "uml_init": ("Text initialization", "#226e8c")}
    for ax, rows, x, ticks, group, title in panels:
        for key,(label,color) in groups.items():
            line = sorted((r for r in rows if r[group] == key), key=lambda r:r[x])
            ax.plot([r[x] for r in line], [r["local_pct"] for r in line], "o-", color=color, ms=3, label=f"{label} · local")
            ax.plot([r[x] for r in line], [r["paper_plot_pct"] for r in line], "x--", color=color, ms=4, label=f"{label} · paper")
        ax.set(title=title, xticks=ticks, xlabel="Training images per class" if study=="granularity" else "Prompts per class")
        ax.grid(axis="y", alpha=.22)
    fig.supylabel("SUN397 test accuracy (%)")
    handles, labels = panels[0][0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=len(groups),frameon=False)
    path = OUT/"prompts"/study/f"{profile}-comparison.png"
    atomic_write(path, lambda target: fig.savefig(target,format="png",dpi=165))
    plt.close(fig)
    return path.relative_to(OUT)


def results():
    lines = []
    for study in ("granularity","counts"):
        for profile in ("pilot","paper"):
            runs = prompt_runs(OUT, study, profile)
            if not runs:
                continue
            data = [r for _,run in runs.values() for r in run["comparison"]]
            title = "Class names and descriptions" if study=="granularity" else "Number of text prompts"
            page = 53 if study=="granularity" else 54
            lines += [f"## SUN397 · {title} · {profile}", "",
                      "Each local point averages three official splits. The published values were digitized from the vector curves "
                      f"and rounded to 0.01 percentage points. [Published figures](https://arxiv.org/pdf/2510.08492v1#page={page})", ""]
            if study == "granularity":
                lines += ["| Shots | Initialization | Local image only | Local class name | Local descriptions | Local descriptions − class name (pp) | Paper difference (pp) |",
                          "|---:|---|---:|---:|---:|---:|---:|"]
                for shot in runs:
                    for figure, label in ((33,"Random"),(34,"Text")):
                        points = {r["prompt"]:r for r in data if r["shots"]==shot and r["figure"]==figure}
                        base, vanilla, cupl = [points[k] for k in ("none","vanilla","cupl")]
                        lines.append(f"| {shot} | {label} | {base['local_pct']:.2f}% | {vanilla['local_pct']:.2f}% | {cupl['local_pct']:.2f}% | "
                                     f"{cupl['local_pct']-vanilla['local_pct']:+.2f} | {cupl['paper_plot_pct']-vanilla['paper_plot_pct']:+.2f} |")
            else:
                lines += ["Prompts are nested within each class and shared by both methods for a given seed. Both curves use the same image-only checkpoint at zero prompts.", "",
                          "| Image shots | Initialization | Local, 0 prompts | Local, 1 prompt | Local, 15 prompts | Local 15 − 1 (pp) | Paper 15 − 1 (pp) |",
                          "|---:|---|---:|---:|---:|---:|---:|"]
                for shot in runs:
                    for method,label in (("uml","Random"),("uml_init","Text")):
                        points = {r["text_shots"]:r for r in data if r["shots"]==shot and r["method"]==method}
                        zero, one, last = [points[k] for k in (0,1,15)]
                        lines.append(f"| {shot} | {label} | {zero['local_pct']:.2f}% | {one['local_pct']:.2f}% | {last['local_pct']:.2f}% | "
                                     f"{last['local_pct']-one['local_pct']:+.2f} | {last['paper_plot_pct']-one['paper_plot_pct']:+.2f} |")
            lines.append("")
            for shot,(folder,_) in runs.items():
                relative = folder.relative_to(OUT)
                links = [f"[Curve values]({relative}/comparison.csv)", f"[Seeds and checkpoints]({relative}/per-seed.csv)",
                         f"[Validation selection]({relative}/validation.csv)", f"[Protocol]({relative}/protocol.json)"]
                if study=="counts":
                    links.append(f"[Prompt indices]({relative}/prompt-indices.json)")
                lines.append(f"- {shot}-shot · " + " · ".join(links))
            lines.append("")
            if len(runs)==len(CLIP_SHOTS):
                path = plot_panels(study, profile, data)
                lines += ["![Local and published SUN397 prompt curves]("+str(path)+")", ""]
    return lines
