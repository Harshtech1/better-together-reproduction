"""Verify all saved external ESC decisions and put the five image-domain contrasts in one figure."""
import itertools
import json
import os

import numpy as np
import torch

from . import esc_initialization as trial, esc_initialization_grid as grid, esc_shift_transfer as extra
from .audio_prototypes import prediction_hash
from .common import OUT, atomic_write, file_hash, run_lock, save_json, status
from .report import write_csv


def run():
    dest=extra.DEST/"audit"
    with run_lock(dest):
        source=json.loads((extra.DEST/"summary.json").read_text())
        if any(file_hash(extra.DEST/p)!=h for p,h in source["files"].items()):
            raise ValueError("The extra-domain result files changed")
        comparisons=grid.read_rows(extra.DEST/"comparison.csv")
        records=grid.read_rows(extra.DEST/"per-run.csv")
        all_rows=[]
        for profile,path in (("fixed",trial.DEST/"audit/contrasts.csv"),("validation_grid",grid.DEST/"audit/comparison.csv")):
            for r in grid.read_rows(path):
                if r["cohort"]=="all" and r["control"]=="baseline":
                    all_rows.append(dict(domain=r["dataset"],profile=profile,images=int(r["images"]),classes=27,
                                         baseline_pct=float(r["baseline_pct"]),treatment_pct=float(r["alternative_pct"]),
                                         gain_pp=float(r["gain_pp"]),low_pp=float(r["low_pp"]),high_pp=float(r["high_pp"])))
        checked,ties=0,0
        for domain in extra.DOMAINS:
            inputs=extra.DEST/domain/"inputs"
            features=json.loads((inputs/"summary.json").read_text())
            path=extra.DEST/domain/"decisions.pt"
            if (file_hash(path)!=source["evidence"][domain+"_decisions"] or file_hash(inputs/"summary.json")!=source["evidence"][domain]
                    or any(file_hash(inputs/f)!=h for f,h in features["files"].items())):
                raise ValueError("The additional target features or predictions changed")
            data=torch.load(path,map_location="cpu",weights_only=True)
            if data["paths"]!=[r["path"] for r in grid.read_rows(inputs/"images.csv")]:
                raise ValueError("Extra-domain prediction order differs from the source image manifest")
            x=torch.load(inputs/"features.pt",map_location="cpu",weights_only=True)
            if not torch.equal(data["labels"],x["y"]):
                raise ValueError("The external labels differ from the image features")
            y=x["y"].numpy()
            classes=np.unique(y)
            seen=set()
            hits={}
            for r in (r for r in records if r["domain"]==domain):
                profile,arm,space=r["profile"],r["arm"],r["label_space"]
                key=f"{profile}/{r['fold']}/{r['seed']}/{arm}/{space}"
                src=OUT/r["candidate"]/"model.pt"
                p=data["predictions"][key]
                allowed=classes if space=="represented" else np.arange(27)
                if (file_hash(src)!=r["checkpoint_sha256"] or prediction_hash(p)!=r["predictions_sha256"]
                        or key in seen or not np.isin(p.numpy(),allowed).all()):
                    raise ValueError("External prediction identity or label space changed")
                seen.add(key)
                w=torch.load(src,weights_only=True,map_location="cpu").numpy()[allowed]
                # Recompute class scores independently in double precision, with the image axis grouped in chunks.
                verify=np.concatenate([allowed[np.einsum("ij,kj->ik",b.astype(np.float64),w.astype(np.float64)).argmax(1)]
                                       for b in np.array_split(x["x"].numpy(),8)])
                if not np.array_equal(verify,p.numpy()):
                    raise ValueError("FP64 replay disagrees with a stored external prediction")
                hit=verify==y
                if int(hit.sum())!=int(r["correct"]) or int(r["images"])!=len(y):
                    raise ValueError("Saved external correct count disagrees with per-image predictions")
                hits.setdefault((profile,arm,space),[]).append(hit)
                ties+=int(r["float32_ties"])
                checked+=len(y)
            if len(seen)!=180:
                raise ValueError("Every domain requires 45 checkpoints per profile and two label spaces")
            for row in (r for r in comparisons if r["domain"]==domain):
                profile,space,base=row["profile"],row["label_space"],row["control"]
                a,b=(np.stack(hits[profile,arm,space]) for arm in (base,"treatment"))
                diff=b.astype(float)-a
                by_class=np.array([100*diff[:,y==c].mean() for c in classes])
                draws=[np.mean(by_class[list(d)]) for d in itertools.product(range(len(classes)),repeat=len(classes))]
                lo,hi=np.quantile(draws,[.025,.975])
                expect=[float(row[n]) for n in ("gain_pp","micro_gain_pp","low_pp","high_pp")]
                if not np.allclose(expect,[by_class.mean(),100*diff.mean(),lo,hi],rtol=0,atol=1e-10):
                    raise ValueError("Independent class-bootstrap or image-weighted effect differs")
                if space=="esc27" and base=="baseline":
                    all_rows.append(dict(domain=domain,profile=profile,images=len(y),classes=len(classes),
                                         baseline_pct=float(row["control_pct"]),treatment_pct=float(row["treatment_pct"]),
                                         gain_pp=float(row["gain_pp"]),low_pp=float(lo),high_pp=float(hi)))
        if len(all_rows)!=10:
            raise ValueError("Expected fixed and validation-selected contrasts on five image domains")
        write_csv(dest/"five-domains.csv",all_rows,list(all_rows[0]))
        plot(dest,all_rows)
        save_json(dest/"summary.json",dict(source_sha256=file_hash(extra.DEST/"summary.json"),decisions=checked,
                matched_fp64=checked,float32_tie_differences=ties,original_fixed_sha256=file_hash(trial.DEST/"audit/contrasts.csv"),
                original_grid_sha256=file_hash(grid.DEST/"audit/comparison.csv"),
                files={p:file_hash(dest/p) for p in ("five-domains.csv","five-domains.png")}))
        status(f"Verified {checked:,}/{checked:,} external decisions and all sixteen paired contrasts")


def plot(folder,rows):
    os.environ.setdefault("MPLCONFIGDIR",str(OUT/"matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    figure=Figure(figsize=(9,4.6),layout="constrained")
    FigureCanvasAgg(figure)
    ax=figure.subplots()
    labels=(("sketch","ImageNet-Sketch · primary"),("imagenet","ImageNet"),("imagenetv2","ImageNetV2"),
            ("imagenet_a","ImageNet-A"),("imagenet_r","ImageNet-R"))
    for prof,shift,color,name in (("fixed",.13,"#255f63","Fixed settings"),("validation_grid",-.13,"#a74731","Validation-selected settings")):
        for j,(domain,_) in enumerate(labels):
            row=next(r for r in rows if r["profile"]==prof and r["domain"]==domain)
            y=4-j+shift
            ax.plot([row["low_pp"],row["high_pp"]],[y,y],color=color,lw=2)
            ax.scatter(row["gain_pp"],y,color=color,label=name if j==0 else None,s=38,zorder=3)
    ticks=[f"{title}\n{next(r['images'] for r in rows if r['domain']==domain):,} images · "
           f"{next(r['classes'] for r in rows if r['domain']==domain)} classes" for domain,title in labels]
    ax.set_yticks(range(4,-1,-1),ticks,fontsize=9)
    ax.axvline(0,color="#585858",lw=.8)
    ax.set_xlabel("Change in class-average accuracy (percentage points)\nLines show 95% class-bootstrap intervals.")
    ax.set_title("Text initialization of the same one-shot, three-modality classifier",loc="left")
    ax.grid(axis="x",alpha=.2)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),frameon=False,ncol=2)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    atomic_write(folder/"five-domains.png",lambda p:figure.savefig(p,format="png",dpi=160))
