"""Independently replay the initialization trial, including controls and exact duplicate sensitivity."""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import esc_initialization as trial, esc_initialization_holdout as heldout, esc_v2_holdout, imagenet_embeddings
from .audio import class_maps, split_fold
from .audio_prototypes import load_inputs
from .common import OUT, atomic_write, file_hash, run_lock, save_json
from .esc_image_transfer import test_images
from .report import write_csv


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def paired(a,b,truth):
    a,b=a.mean(0),b.mean(0)
    ca=np.array([a[truth==c].mean() for c in range(27)])*100
    cb=np.array([b[truth==c].mean() for c in range(27)])*100
    delta=cb-ca
    samples=np.random.default_rng(2025).integers(27,size=(20000,27))
    low,high=np.quantile(delta[samples].mean(1),[.025,.975])
    return dict(baseline_pct=float(ca.mean()),alternative_pct=float(cb.mean()),gain_pp=float(delta.mean()),
                low_pp=float(low),high_pp=float(high))


def unique_sketch(names, labels):
    with (heldout.SKETCH/"images.csv").open(newline="") as stream:
        records={r["path"]:r["sha256"] for r in csv.DictReader(stream)}
    groups=defaultdict(list)
    for i,name in enumerate(names):
        groups[records[name]].append(i)
    keep=[idx[0] for idx in groups.values() if len(set(labels[idx]))==1]
    return np.array(sorted(keep)),dict(unique_payloads=len(groups),duplicate_groups=sum(len(v)>1 for v in groups.values()),
             cross_class_groups=sum(len(set(labels[v]))>1 for v in groups.values()),included=len(keep))


def plot_trial(destination, contrasts):
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / "matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.8, 3.4), layout="constrained")
    FigureCanvasAgg(figure)
    accuracy, gain = figure.subplots(1, 2, width_ratios=[1.5, 1], sharey=True)
    rows = {(r["dataset"], r["control"]): r for r in contrasts if r["cohort"] == "all"}
    colors = ["#854637", "#176568", "#4a4c68"]
    for index, dataset in enumerate(("sketch", "imagenet", "imagenetv2")):
        effect = rows[dataset, "baseline"]
        pair = rows[dataset, "text_pair"]
        for offset, value, label, color, marker in zip(
            (-.16, 0, .16), (effect["baseline_pct"], effect["alternative_pct"], pair["baseline_pct"]),
            ("Original UML", "Text-initialized UML", "Image + text"), colors, ("s", "o", "D"), strict=True
        ):
            accuracy.scatter(value, index + offset, color=color, s=42, marker=marker,
                             label=label if index == 0 else None, zorder=3)
        gain.hlines(index, effect["low_pp"], effect["high_pp"], color=colors[1], lw=2)
        gain.scatter(effect["gain_pp"], index, color=colors[1], s=42, zorder=3)
        gain.text(effect["gain_pp"], index - .14, f'{effect["gain_pp"]:+.2f}', ha="center", fontsize=9)
    accuracy.set_yticks(range(3), ["ImageNet-Sketch\n(primary)", "ImageNet", "ImageNetV2"])
    accuracy.set_ylim(2.5, -.6)
    accuracy.set_xlim(59, 87)
    accuracy.set_xlabel("Class-weighted accuracy (%)")
    accuracy.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=3, fontsize=8,
                    frameon=False, columnspacing=.9, handletextpad=.3)
    gain.set_xlim(-1, 20)
    gain.axvline(0, lw=.8, color="#70787c")
    gain.set_xlabel("Gain over original UML (percentage points)")
    for axis in (accuracy, gain):
        axis.spines[["left", "right", "top"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", alpha=.18)
    figure.suptitle("Classifier initialization in one-shot ESC-27 image classification", fontsize=13)
    figure.supxlabel("Five support folds and three training seeds. Intervals resample the 27 classes.", fontsize=9)
    atomic_write(destination, lambda path: figure.savefig(path, format="png", dpi=150))


def run():
    dest=trial.DEST/"audit"
    with run_lock(dest):
        source=json.loads((trial.DEST/"summary.json").read_text())
        if (source["registration_sha256"]!=file_hash(trial.DEST/"registration.json") or
                any(file_hash(trial.DEST/p)!=h for p,h in source["evidence_sha256"].items())):
            raise ValueError("Registered predictions changed")
        archived=torch.load(trial.DEST/"decisions.pt",weights_only=True,map_location="cpu")
        images,_=imagenet_embeddings.load()
        ix,_,iy,names=test_images(images,sorted(class_maps()[27]))
        datasets=dict(imagenet=(ix,iy,names),imagenetv2=heldout.external(esc_v2_holdout.DEST/"inputs"),sketch=heldout.external(heldout.SKETCH))
        audio,_,_,_=load_inputs(27,1,"pilot")
        with (trial.DEST/"models.csv").open(newline="") as stream:
            models=list(csv.DictReader(stream))
        contrasts,perrun,replications=[],[],[]
        for ds,(features,y,paths) in datasets.items():
            truth=y.numpy()
            if archived[ds]["paths"]!=paths or not np.array_equal(archived[ds]["y"].numpy(),truth):
                raise ValueError("Saved evaluation rows have a different order")
            features64 = features.numpy().astype("float64")
            correct=defaultdict(list)
            exact,decisions=0,0
            for row in models:
                fold,seed=int(row["fold"]),int(row["seed"])
                for arm in ("baseline","treatment","text_pair"):
                    model = OUT / row[arm] / "model.pt"
                    if file_hash(model) != row[arm + "_sha256"]:
                        raise ValueError(f"Changed {arm} checkpoint for fold {fold}, seed {seed}")
                    w=torch.load(model,map_location="cpu",weights_only=True)
                    # NumPy and double precision are independent of the float32 PyTorch test path.
                    scores=features64@w.numpy().astype("float64").T
                    pred=scores.argmax(1)
                    saved=archived[ds]["predictions"][f"{fold}/{seed}/{arm}"].numpy()
                    exact+=int((saved==pred).sum())
                    decisions+=len(y)
                    if np.any(saved!=pred):
                        margins=scores.max(1)-scores[np.arange(len(y)),saved]
                        if np.any(margins[saved!=pred]>2e-6):
                            raise ValueError("Independent higher-precision replay changed a substantive decision")
                    correct[arm].append(saved==truth)
                parts,text,_=split_fold(audio,class_maps()[27],seed+1,1)
                audio_x,labels=parts[0]
                if not torch.equal(labels,torch.arange(27)):
                    raise ValueError("Zero-update auxiliary roster has a different class order")
                original_prior=unit(unit(audio_x.numpy())+unit(text.numpy()))
                for arm,w in (("initial_audio_text",original_prior),("initial_text",unit(text.numpy()))):
                    hits=((features.numpy()@w.T).argmax(1)==truth)
                    correct[arm].append(hits)
                    perrun.append(dict(dataset=ds,fold=fold,seed=seed,arm=arm,correct=int(hits.sum()),images=len(y)))
            correct={m:np.stack(rows) for m,rows in correct.items()}
            contrasts_to_run=[("baseline","treatment"),("text_pair","treatment"),("initial_audio_text","initial_text"),
                              ("initial_text","treatment")]
            subsets={"all":np.arange(len(y))}
            if ds=="sketch":
                subsets["one_per_unambiguous_payload"],duplicates=unique_sketch(paths,truth)
            for cohort,indices in subsets.items():
                for a,b in contrasts_to_run:
                    effect=paired(correct[a][:,indices],correct[b][:,indices],truth[indices])
                    contrasts.append(dict(dataset=ds,cohort=cohort,images=len(indices),control=a,alternative=b,**effect))
                    if cohort=="all" and (a,b)==("baseline","treatment"):
                        original=next(r for r in source["comparison"] if r["dataset"]==ds)
                        expected=[original[k] for k in ("baseline","treatment","gain_pp","lower_pp","upper_pp")]
                        np.testing.assert_allclose(list(effect.values()),expected,rtol=0,atol=1e-9)
            replications.append(dict(dataset=ds,float64_agreements=exact,decisions=decisions))
        write_csv(dest/"contrasts.csv",contrasts,list(contrasts[0]))
        write_csv(dest/"untrained-per-run.csv",perrun,list(perrun[0]))
        plot_trial(dest/"comparison.png", contrasts)
        save_json(dest/"summary.json",dict(independent_replay=replications,sketch_deduplication=duplicates,
                  source_sha256=file_hash(trial.DEST/"summary.json"),implementation_sha256=file_hash(Path(__file__)),
                  contrasts_sha256=file_hash(dest/"contrasts.csv"),untrained_sha256=file_hash(dest/"untrained-per-run.csv"),
                  plot_sha256=file_hash(dest/"comparison.png")))
