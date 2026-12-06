"""Reconstruct each illustrated CLIP decision and compare it with its complete held-out class pair."""
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from . import vision
from .aligned import PAIRS, decision_axes, settings
from .audio_prototypes import prediction_hash
from .audit import predictions
from .clip_fewshot_audit import checked_count, feature_inputs
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .decision_reference import FIGURES
from .report import write_csv
from .table1_pairs import paired_interval


REFERENCE = Path(__file__).with_name("decision_figure_reference.csv")
PLAN = Path(__file__).with_name("decision_support_protocol.json")
ARMS = ("unimodal","uml")


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def matched_support(dataset, refs, train):
    support = {r["file"]:int(r["label"]) for r in refs if r["paper_role"]=="train"}
    rosters = {}
    for seed in (1,2,3):
        path = VISION/"indices"/dataset/f"shot_2-seed_{seed}.json"
        official = json.loads(path.read_text())["train"]
        indices = vision.sampled_indices(train,official)
        rosters[seed] = [train["paths"][i] for i in indices]
    overlap = {s:len(set(paths)&support.keys()) for s,paths in rosters.items()}
    winners = [s for s,n in overlap.items() if n==max(overlap.values())]
    if len(winners)!=1:
        raise ValueError(f"The four illustrated supports do not determine a unique closest seed for {dataset}")
    seed = winners[0]
    lookup = {p:i for i,p in enumerate(train["paths"])}
    original = rosters[seed]
    replacement = original.copy()
    for label in sorted(set(support.values())):
        remove = [i for i,p in enumerate(original) if int(train["y"][lookup[p]])==label and p not in support]
        add = sorted(p for p,k in support.items() if k==label and p not in original)
        for index,p in zip(remove,add,strict=True):
            replacement[index] = p
    if len(set(replacement))!=len(original) or not set(support).issubset(replacement):
        raise ValueError("The reconstructed support does not contain all four published photographs")
    return seed,overlap,[(p,q,lookup[q]) for p,q in zip(original,replacement,strict=True)]


def evaluate(seed, method, support_type, state, tensors, labels, classes, target_file):
    test = tensors["test"]
    mask = (test["y"]==labels[0]) | (test["y"]==labels[1])
    ix = mask.nonzero().flatten()
    x, truth = test["x"][ix],test["y"][ix]
    w = state["head.weight"][labels]
    scores = x @ w.T
    pair = torch.tensor(labels)[scores.argmax(1)]
    # Signed distance to the separating hyperplane in original CLIP embedding coordinates.
    distance = ((x.double()@(w[0].double()-w[1].double())) / (w[0].double()-w[1].double()).norm())
    true_margin = distance * torch.where(truth==labels[0],1.,-1.)
    if not torch.equal(pair,torch.where(distance>=0,labels[0],labels[1])):
        raise ValueError("Pair decisions differ between the direct head and a float64 boundary reconstruction")
    multi = predictions(x,state,torch.device("cpu"))
    observations = [dict(seed=seed,method=method,support=support_type,file=test["paths"][int(i)],label=int(truth[j]),
                         pair_prediction=int(pair[j]),full_prediction=int(multi[j]),true_margin=float(true_margin[j]))
                    for j,i in enumerate(ix)]
    pictured, = [r for r in observations if r["file"]==target_file]
    metrics = dict(seed=seed,method=method,support=support_type,pair_n=len(truth),pair_correct=int((pair==truth).sum()),
                   pair_pct=100*float((pair==truth).double().mean()),multiclass_correct=int((multi==truth).sum()),
                   pictured_pair=classes[str(pictured["pair_prediction"])],pictured_full=classes[str(pictured["full_prediction"])],
                   pictured_correct=pictured["pair_prediction"]==pictured["label"],pictured_margin=pictured["true_margin"])
    return observations,metrics


def check_coordinates(source, tensors, train, seed, labels, states):
    rows = read_rows(source/f"coordinates-seed-{seed}.csv")
    used = 0
    classes = PAIRS[source.parent.name]
    means = torch.stack([train["x"][train["y"]==i].mean(0) for i in labels])
    for method in ARMS:
        basis = decision_axes(states[method]["head.weight"][labels],means)
        for group,data in (("test",tensors["test"]),("train",train),("text",tensors["text"])):
            for cls,label in zip(classes,labels,strict=True):
                ref = [r for r in rows if (r["method"],r["group"],r["label"])==(method,group,cls)]
                indices = (data["y"]==label).nonzero().flatten()
                if [int(r["row"]) for r in ref]!=indices.tolist():
                    raise ValueError(f"Wrong projection plot roster at {source} for {group}, {cls}")
                if ref:
                    xy = data["x"][indices]@basis
                    published = np.array([[float(r["axis_1"]),float(r["axis_2"])] for r in ref])
                    if not np.allclose(xy.numpy(),published,rtol=1e-5,atol=2e-5):
                        raise ValueError(f"Saved pair coordinates differ at {source} for {method}, {group}, {cls}")
                used += len(ref)
    if used!=len(rows):
        raise ValueError("Unexpected plotted items or arms")
    return used


def fit_pictured(dataset, seed, method, profile, roster, tensors, val, base, root):
    device_name = "cpu" if base["environment"]["device"]=="cpu" else "cuda"
    device = resolve_device(device_name)
    if base["environment"]!=environment(device) or base["trainer"]!=file_hash(Path(vision.__file__)):
        raise ValueError("The matched-support fit requires the original probe trainer and device")
    indices = [i for _,_,i in roster]
    support = {k:tensors["train"][k][indices] for k in ("x","y")}
    fits = []
    for lr,wd,alpha,text_shots in settings(profile,method=="uml"):
        config = dict(base,split_sha256=fingerprint([p for _,p,_ in roster]),lr=lr,wd=wd,alpha=alpha,
                      text_shots=text_shots,original_split_sha256=base["split_sha256"],matching_protocol=file_hash(PLAN))
        folder = root/"candidates"/fingerprint(config)
        metrics = vision.fit(config,support,val,tensors["text"] if method=="uml" else None,device,folder)
        state = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
        pred = predictions(val["x"],state,device)
        count = checked_count(pred,val["y"],metrics["validation_pct"],folder)
        fits.append(dict(method=method,seed=seed,candidate=folder.name,validation_correct=count,n_val=len(pred),
                         selected_step=metrics["selected_step"],validation_sha256=prediction_hash(pred),
                         checkpoint_sha256=file_hash(folder/"model.pt")))
    winner = max(fits,key=lambda r:r["validation_correct"])
    for fit in fits:
        fit["selected"] = fit is winner
    weights = torch.load(root/"candidates"/winner["candidate"]/"model.pt",weights_only=True,map_location="cpu")
    return weights,winner,fits


def run(datasets, profile):
    for dataset in datasets:
        figure, = [k for k,v in FIGURES.items() if v[0]==dataset]
        root = OUT/"decision-figures"/profile/dataset
        source = OUT/"aligned/clip_rn50"/dataset/f"2shot-{profile}-1_2_3"
        verified = OUT/"checks/clip-fewshot"/profile/"clip_rn50"/dataset/"2shot"
        with run_lock(root):
            refs = [r for r in read_rows(REFERENCE) if r["dataset"]==dataset]
            if len(refs)!=5 or any(file_hash(VISION/"data"/r["file"])!=r["jpeg_sha256"] for r in refs):
                raise ValueError(f"PDF-to-dataset image identity differs for {dataset}")
            target, = [r for r in refs if r["paper_role"]=="test"]
            audit = json.loads((verified/"summary.json").read_text())
            if (audit["source_sha256"]!=file_hash(source/"summary.json") or audit["seeds_sha256"]!=file_hash(source/"per-seed.csv")
                    or any(file_hash(verified/f)!=sha for f,sha in audit["evidence_sha256"].items())):
                raise ValueError(f"The original few-shot CLIP replay has changed at {verified}")
            summary = json.loads((source/"summary.json").read_text())
            tensors,meta = feature_inputs(dataset,"clip_rn50",summary)
            classes = meta["config"]["classes"]
            by_name = {v.lower().replace("_"," "):int(k) for k,v in classes.items()}
            labels = [by_name[k.lower()] for k in PAIRS[dataset]]
            seed,overlap,roster = matched_support(dataset,refs,tensors["train"])
            if seed!=1 or overlap[seed]!=sum(int(r["seed_1_support"]) for r in refs):
                raise ValueError("The PDF and current official two-shot support rosters disagree")
            originals = {(int(r["seed"]),r["method"]):r for r in read_rows(verified/"per-checkpoint.csv")}
            pair_results = {(int(r["seed"]),r["method"]):r for r in read_rows(source/"pair-accuracy.csv")}
            observed, scores, coordinate_rows, fits = [], [], 0, []
            for s in (1,2,3):
                tr,val,_ = vision.split_for_seed(tensors,dataset,2,s)
                models = {}
                for method in ARMS:
                    fitted = originals[s,method]
                    folder = OUT/"aligned/candidates"/fitted["candidate"]
                    model_file = folder/"model.pt"
                    if file_hash(model_file)!=fitted["checkpoint_sha256"]:
                        raise ValueError("The original illustrated-pair checkpoint changed")
                    models[method] = torch.load(model_file,map_location="cpu",weights_only=True)
                    items,score = evaluate(s,method,"official",models[method],tensors,labels,classes,target["file"])
                    ref = pair_results[s,method]
                    if score["pair_n"]!=int(ref["n_pair_test"]) or not math.isclose(score["pair_pct"],float(ref["pair_test_pct"]),abs_tol=1e-9):
                        raise ValueError("Conditional two-class decisions disagree with the original projection experiment")
                    scores.append(dict(**score,candidate=fitted["candidate"],checkpoint_sha256=fitted["checkpoint_sha256"]))
                    observed.extend(items)
                    if s==seed:
                        if overlap[seed]==4:
                            alt,fits_row = models[method],fitted
                        else:
                            base = json.loads((folder/"validation.json").read_text())["config"]
                            alt,fits_row,trials = fit_pictured(dataset,s,method,profile,roster,tensors,val,base,root)
                            fits.extend(trials)
                        others,other = evaluate(s,method,"pictured",alt,tensors,labels,classes,target["file"])
                        scores.append(dict(**other,candidate=fits_row["candidate"],checkpoint_sha256=fits_row["checkpoint_sha256"]))
                        observed.extend(others)
                coordinate_rows += check_coordinates(source,tensors,tr,s,labels,models)
            deltas = []
            for s in (1,2,3):
                arms = [[r for r in observed if (r["seed"],r["support"],r["method"])==(s,"official",m)] for m in ARMS]
                if [r["file"] for r in arms[0]]!=[r["file"] for r in arms[1]]:
                    raise ValueError("The conditional pair rosters differ between arms")
                deltas.append([int(b["pair_prediction"]==b["label"])-int(a["pair_prediction"]==a["label"]) for a,b in zip(*arms,strict=True)])
            roster_rows = [dict(official=p,pictured=q,label=int(tensors["train"]["y"][i]),pictured_sha256=file_hash(VISION/"data"/q)) for p,q,i in roster]
            files = ("per-seed.csv","predictions.csv","support.csv")
            for f,rows in zip(files,(scores,observed,roster_rows),strict=True):
                write_csv(root/f,rows,list(rows[0]))
            if fits:
                write_csv(root/"pictured-validation.csv",fits,list(fits[0]))
                files += ("pictured-validation.csv",)
            means = {m:statistics.mean(r["pair_pct"] for r in scores if r["method"]==m and r["support"]=="official") for m in ARMS}
            save_json(root/"summary.json",dict(dataset=dataset,figure=figure,profile=profile,pair=PAIRS[dataset],classes=labels,
                      paper_test=target,official_support_overlap=overlap,closest_seed=seed,official_pair_pct=means,
                      gain_pp=100*float(np.mean(deltas)),item_bootstrap_95_pp=paired_interval(deltas),pair_images=len(deltas[0]),
                      plotted_coordinates=2*coordinate_rows,replayed_pair_predictions=len(observed),protocol_sha256=file_hash(PLAN),
                      jpeg_reference_sha256=file_hash(REFERENCE),baseline_audit_sha256=file_hash(verified/"summary.json"),
                      implementation_sha256=file_hash(Path(__file__)),evidence_sha256={f:file_hash(root/f) for f in files}))
            status(f"Figure {figure} {dataset}: matched all five JPEGs, {overlap[seed]}/4 seed-{seed} supports, {len(deltas[0])} pair test images")
