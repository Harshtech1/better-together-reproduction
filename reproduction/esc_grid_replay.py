"""Replay validation-selected ESC classifiers and repeat the sketch test on unique file contents."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import esc_initialization as fixed, esc_initialization_grid as grid, esc_initialization_holdout as heldout
from . import esc_v2_holdout, imagenet_embeddings
from .audio import class_maps
from .audio_prototypes import prediction_hash
from .common import OUT, atomic_write, file_hash, run_lock, save_json
from .esc_image_transfer import test_images
from .esc_initialization_audit import unique_sketch
from .report import write_csv


def figure(path, fixed_rows, selected):
    os.environ.setdefault("MPLCONFIGDIR",str(OUT/"matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig=Figure(figsize=(8.2,3.7),layout="constrained")
    FigureCanvasAgg(fig)
    ax=fig.subplots()
    for index,(key,label) in enumerate((("sketch","ImageNet-Sketch"),("imagenet","ImageNet"),("imagenetv2","ImageNetV2"))):
        for data,offset,color,name in ((fixed_rows,-.13,"#9b553a","Fixed settings"),(selected,.13,"#18736e","Validation search")):
            row=next(r for r in data if r["cohort"]=="all" and r["dataset"]==key and r["control"]=="baseline")
            lo,mid,hi=(float(row[k]) for k in ("low_pp","gain_pp","high_pp"))
            y=index+offset
            ax.hlines(y,lo,hi,color=color,linewidth=2)
            ax.scatter(mid,y,marker="o" if offset>0 else "s",s=40,color=color,zorder=3,label=name if index==0 else None)
    ax.set_yticks([0,1,2],["ImageNet-Sketch","ImageNet","ImageNetV2"])
    ax.set_ylim(2.55,-.55)
    ax.axvline(0,color="#666",linewidth=.8)
    ax.set_xlabel("Change in class-weighted accuracy (percentage points, paired 95% interval)")
    ax.tick_params(axis="y",length=0,pad=5)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2,frameon=False)
    ax.set_title("Starting the three-modality ESC-27 classifier from class-name text")
    atomic_write(path,lambda p:fig.savefig(p,format="png",dpi=170))


def run():
    dest=grid.DEST/"audit"
    with run_lock(dest):
        parent=grid.DEST/"summary.json"
        summary=json.loads(parent.read_text())
        if summary["treatment_candidates"]!=180 or summary["cohorts"]!=15 or any(file_hash(grid.DEST/p)!=h for p,h in summary["files"].items()):
            raise ValueError("The completed validation grid changed")
        images,_=imagenet_embeddings.load()
        x,_,y,names=test_images(images,sorted(class_maps()[27]))
        datasets={"imagenet":(x,y,names),"imagenetv2":heldout.external(esc_v2_holdout.DEST/"inputs"),
                  "sketch":heldout.external(heldout.SKETCH)}
        models=grid.read_rows(grid.DEST/"models.csv")
        records={(r["dataset"],r["fold"],r["seed"],r["arm"]):r for r in grid.read_rows(grid.DEST/"per-run.csv")}
        keys={(str(f),str(s),a) for f,s in grid.COHORT for a in ("baseline","text_pair","treatment")}
        if {(r["fold"],r["seed"],r["arm"]) for r in models}!=keys or len(models)!=45 or len(records)!=135:
            raise ValueError("Missing a selected fold, seed or classifier")
        archived=torch.load(grid.DEST/"decisions.pt",weights_only=True,map_location="cpu")
        original={(r["dataset"],r["control"]):r for r in summary["comparison"]}
        effects,disagreements=[],[]
        total=0
        draws=np.random.default_rng(2025).integers(27,size=(20000,27))
        for ds,(features,labels,paths) in datasets.items():
            truth=labels.numpy()
            if list(paths)!=list(archived[ds]["paths"]) or not torch.equal(labels,archived[ds]["labels"]):
                raise ValueError("A held-out image roster changed")
            inputs=features.numpy().astype("float64")
            correct={a:[] for a in ("baseline","text_pair","treatment")}
            for model in models:
                fold,seed,arm=(model[k] for k in ("fold","seed","arm"))
                row=records[ds,fold,seed,arm]
                weight_file=OUT/model["candidate"]/"model.pt"
                saved=archived[ds]["predictions"][f"{fold}/{seed}/{arm}"]
                if (file_hash(weight_file)!=row["checkpoint_sha256"] or row["checkpoint_sha256"]!=model["checkpoint_sha256"]
                        or prediction_hash(saved)!=row["predictions_sha256"]):
                    raise ValueError("A selected classifier or prediction vector changed")
                weights=torch.load(weight_file,weights_only=True,map_location="cpu").numpy().astype("float64")
                scores=inputs@weights.T
                actual=scores.argmax(1)
                expected=saved.numpy()
                if int((expected==truth).sum())!=int(row["correct"]):
                    raise ValueError("The selected checkpoint's accuracy differs from its prediction file")
                for j in np.flatnonzero(actual!=expected):
                    gap=float(scores[j,actual[j]]-scores[j,expected[j]])
                    if gap>2e-6:
                        raise ValueError("A classifier decision differs beyond floating-point tolerance")
                    disagreements.append(dict(dataset=ds,fold=fold,seed=seed,arm=arm,image=paths[j],
                                              stored=int(expected[j]),float64=int(actual[j]),unscaled_gap=gap))
                correct[arm].append(expected==truth)
                total+=len(truth)
            cohorts={"all":np.arange(len(truth))}
            if ds=="sketch":
                cohorts["one_per_unambiguous_payload"],_=unique_sketch(paths,truth)
            for cohort,ids in cohorts.items():
                cls=truth[ids]
                counts=np.bincount(cls,minlength=27)
                rates={}
                for arm,fit in correct.items():
                    per_image=np.stack(fit)[:,ids].mean(0)
                    rates[arm]=100*np.bincount(cls,weights=per_image,minlength=27)/counts
                for control in ("baseline","text_pair"):
                    delta=rates["treatment"]-rates[control]
                    lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
                    row=dict(dataset=ds,cohort=cohort,control=control,images=len(ids),baseline_pct=float(rates[control].mean()),
                             alternative_pct=float(rates["treatment"].mean()),gain_pp=float(delta.mean()),low_pp=float(lo),high_pp=float(hi))
                    if cohort=="all" and any(abs(original[ds,control][k]-row[k])>1e-9 for k in ("baseline_pct","alternative_pct","gain_pp","low_pp","high_pp")):
                        raise ValueError("The independent bootstrap disagrees with the stored full-grid result")
                    effects.append(row)
        write_csv(dest/"comparison.csv",effects,list(effects[0]))
        write_csv(dest/"near-ties.csv",disagreements,["dataset","fold","seed","arm","image","stored","float64","unscaled_gap"])
        fixed_source=fixed.DEST/"audit/contrasts.csv"
        figure(dest/"comparison.png",grid.read_rows(fixed_source),effects)
        save_json(dest/"summary.json",dict(source_sha256=file_hash(parent),implementation=file_hash(Path(__file__)),
                  fixed_contrasts_sha256=file_hash(fixed_source),decisions=total,float64_agreements=total-len(disagreements),comparison=effects,
                  files={p:file_hash(dest/p) for p in ("comparison.csv","near-ties.csv","comparison.png")}))
