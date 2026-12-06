"""Plot paired local Table 1 gains beside the corresponding differences reported in the paper."""
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .common import atomic_write, file_hash
from .report import write_csv


def render(root):
    base = root/"table1-paired"
    names = {"mustard":"MUStARD","oxford_pets":"Oxford Pets","mosi":"CMU-MOSI","ur_funny":"UR-FUNNY",
             "mosei":"CMU-MOSEI","dtd":"DTD","ucf101":"UCF101"}
    profiles = {"paper":"validation grid","pilot":"fixed settings","lr-grid":"three learning rates"}
    rows = []
    for dataset,label in names.items():
        for part in ("","pilot","paper","lr-grid"):
            path = base/dataset/part/"summary.json"
            if not path.is_file():
                continue
            run = json.loads(path.read_text())
            if any(file_hash(path.parent/n)!=h for n,h in run["evidence_sha256"].items()):
                raise ValueError("Table 1 figure input differs from its archived paired predictions")
            lo,hi = run["item_bootstrap_95_pp"]
            rows.append(dict(dataset=dataset,name=label,profile=run["profile"],items=run["unique_items"],
                             local_gain_pp=run["gain_pp"],low_pp=lo,high_pp=hi,published_gain_pp=run["paper_gain_pp"],
                             source=str(path.relative_to(root)),source_sha256=file_hash(path)))
    if not rows:
        return []
    write_csv(base/"comparison.csv",rows,list(rows[0]))
    fig,ax = plt.subplots(figsize=(8.2,2.0+.60*len(rows)))
    for i,r in enumerate(rows):
        ax.hlines(i,r["low_pp"],r["high_pp"],color="#164e70",linewidth=1.7)
        ax.plot([r["low_pp"],r["high_pp"]],[i,i],linestyle="none",marker="|",color="#164e70",markersize=8)
        ax.scatter(r["local_gain_pp"],i,s=37,color="#164e70",zorder=4)
        ax.scatter(r["published_gain_pp"],i,s=47,marker="D",facecolor="white",edgecolor="#a24418",linewidth=1.6,zorder=3)
    ax.axvline(0,color="#777777",linewidth=.85,linestyle="--",zorder=0)
    ax.set_yticks(range(len(rows)),[f"{r['name']} · {profiles[r['profile']]}" for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("UML accuracy minus target-only accuracy (percentage points)")
    ax.set_title("Better Together · Table 1",loc="left",fontweight="bold")
    ax.spines[["left","right","top"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=7)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True,alpha=.15)
    legend = [Line2D([],[],marker="o",color="#164e70",label="GB10 with paired 95% item interval"),
              Line2D([],[],marker="D",linestyle="none",markeredgecolor="#a24418",markerfacecolor="white",label="Paper")]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,0),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.10,1,1))
    atomic_write(base/"comparison.png",lambda p:fig.savefig(p,format="png",dpi=180,bbox_inches="tight"))
    plt.close(fig)
    return ["[Paired Table 1 figure](table1-paired/comparison.png) · [Figure data and source reports](table1-paired/comparison.csv)",""]
