"""Compare the local test curves against the displayed trajectories in Figure 39."""
import csv
import json
import math
import os
from pathlib import Path

from .common import atomic_write, file_hash


def report_lines(root):
    folder = root/"gaussian-curve"
    path = folder/"summary.json"
    if not path.is_file():
        return []
    run = json.loads(path.read_text())
    if (run["seeds"]!=[0,1,2] or run["validated_states"]!=3006 or run["saved_checkpoints"]!=30
            or file_hash(Path(__file__).with_name("gaussian_reference.csv"))!=run["reference_sha256"]
            or any(file_hash(folder/f)!=digest for f,digest in run["evidence_sha256"].items())):
        raise ValueError("Figure 39 evidence disagrees with the saved summary")
    with (folder/"comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=500 or any(not math.isclose(float(rows[-1][k]),v,abs_tol=1e-10) for k,v in run["endpoint"].items()):
        raise ValueError("Figure 39 endpoint differs from its displayed curve")
    os.environ.setdefault("MPLCONFIGDIR",str(root/"matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9.4,4.1),layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1,2,sharey=True)
    steps = list(range(500))
    for ax,prefix,title in zip(axes,("","paper_"),("Local three-seed mean","Paper Figure 39")):
        for name,label,color in (("unimodal","X only","#9d426a"),("uml","Unpaired X and Y","#157c84")):
            values = [float(r[prefix+name+"_mse"]) for r in rows]
            ax.plot(steps,values,color=color,label=label,lw=1.8)
            if not prefix:
                sd = [float(r[name+"_seed_sd"]) for r in rows]
                ax.fill_between(steps,[v-s for v,s in zip(values,sd)],[v+s for v,s in zip(values,sd)],color=color,alpha=.13)
        ax.set(title=title,xlabel="Training steps")
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Held-out reconstruction MSE on X")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=2,frameon=False)
    atomic_write(folder/"figure39.png",lambda p:fig.savefig(p,format="png",dpi=160))
    final = run["endpoint"]
    return ["## Figure 39 Gaussian reconstruction at a fixed sample budget", "",
            "Both arms train on 10,000 samples. UML replaces 5,000 target observations with independent auxiliary "
            "observations. The local arms share their initial weights and the same 2,000 held-out target observations "
            "within each seed. The reconstruction records error throughout training without model selection. "
            "The paper leaves the optimizer, projection scale and seed details unspecified. Published values come "
            "from the displayed vector curves, with linear interpolation between retained vertices.", "",
            "| Last plotted step | X only MSE | UML MSE | Error reduction |","|---|---:|---:|---:|",
            f"| Local, 499 | {final['unimodal_mse']:.4f} | {final['uml_mse']:.4f} | {final['local_reduction']:.4f} |",
            f"| Paper, 499 | {final['paper_unimodal_mse']:.4f} | {final['paper_uml_mse']:.4f} | {final['paper_reduction']:.4f} |","",
            "Shading shows one local seed standard deviation. All six trajectories passed raw-matrix replay. "
            "[Step-by-seed results](gaussian-curve/per-step-seed.csv) · [Saved checkpoints](gaussian-curve/checkpoints.csv) · "
            "[Matched curve values](gaussian-curve/comparison.csv)","",
            "![Gaussian reconstruction on held-out target samples](gaussian-curve/figure39.png)",""]
