"""Tables 25 and 26 on released RN50 features with the original ImageNet partitions."""
import itertools
import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import imagenet_embeddings
from .audio import class_maps, split_fold
from .audio_prototypes import bootstrap_classes, load_inputs, load_weights, prediction_hash
from .audio_table import PUBLISHED
from .common import OUT, VISION, environment, file_hash, fingerprint, run_lock, save_json, save_tensor, status
from .esc_image_transfer import test_images
from .report import write_csv
from .vision import Batches, build_lr_scheduler, build_optimizer


IMAGE_PAPER = {
    19: {"image_only": (60.28,74.10,78.70), "image_audio": (64.63,76.17,85.02),
         "image_text": (88.84,89.71,92.07), "image_audio_text": (90.55,91.08,91.72)},
    27: {"image_only": (55.33,65.60,77.85), "image_audio": (59.75,70.93,78.14),
         "image_text": (86.39,88.91,90.14), "image_audio_text": (88.22,88.96,91.78)},
}
MAX_STEPS = 12800


def support_pool(images):
    by_name = defaultdict(list)
    group = defaultdict(set)
    for i,(name,part,label) in enumerate(zip(images["support_paths"], images["support_partitions"],
                                               images["support_labels"].tolist(), strict=True)):
        by_name[name].append(i)
        group[part,label].add(name)
    if len(by_name) != sum(map(len,group.values())) or set(by_name).intersection(images["test_path"]):
        raise ValueError("A support image has multiple roles or overlaps the held-out images")
    features = {name:F.normalize(images["support"][idx].mean(0),dim=0) for name,idx in by_name.items()}
    return group, features


def select_paths(wanted, available, rng):
    """Keep every available official example, then fill missing positions without replacement."""
    if len(wanted)!=len(set(wanted)) or len(available)<len(wanted):
        raise ValueError("Insufficient distinct support images for this class and partition")
    missing = [p for p in wanted if p not in available]
    substitutes = iter(rng.sample(sorted(available-set(wanted)), len(missing)))
    return [p if p in available else next(substitutes) for p in wanted]


@lru_cache(maxsize=15)
def published_split(shots, fold):
    return json.loads((VISION / f"indices/imagenet/shot_{shots}-seed_{fold}.json").read_text())


def image_split(group, features, classes, shots, fold):
    original = published_split(shots, fold)
    parts, paths, exact = [], [], []
    for part in ("train","val"):
        by_class = defaultdict(list)
        for row in original[part]["data"]:
            by_class[row["label"]].append(row["impath"].split("/images/")[-1])
        selected, matched = [], []
        for c in classes:
            wanted = by_class[c]
            if len(wanted)!=shots:
                raise ValueError("Unexpected official image shot count")
            rng = random.Random(f"better-together-rn50-v1/{part}/{fold}/{shots}/{c}")
            chosen = select_paths(wanted,group[part,c],rng)
            selected.extend(chosen)
            matched.extend(a==b for a,b in zip(chosen,wanted,strict=True))
        paths.append(selected)
        exact.append(matched)
        parts.append((torch.stack([features[p] for p in selected]),torch.arange(len(classes)).repeat_interleave(shots)))
    if set(paths[0]).intersection(paths[1]):
        raise ValueError("A target image was used for both optimization and validation")
    return parts, paths, exact


def auxiliary(method, other, text, classes):
    if method.endswith("_only"):
        return None, None
    values = []
    if method.split("_")[1] != "text":
        values.append(other)
    if method.endswith("_text"):
        values.append((text,torch.arange(classes)))
    x = torch.cat([F.normalize(v[0]) for v in values])
    y = torch.cat([v[1] for v in values])
    prior = F.normalize(torch.stack([x[y==label].mean(0) for label in range(classes)]))
    return (x,y), prior


def candidate(config, tr, va, aux, prior):
    folder = imagenet_embeddings.DEST / "candidates" / fingerprint(config)
    with run_lock(folder):
        record, model = folder/"validation.json", folder/"model.pt"
        if record.is_file() and model.is_file():
            saved = json.loads(record.read_text())
            if saved["config"]!=config or file_hash(model)!=saved["checkpoint_sha256"]:
                raise ValueError(f"Candidate identity changed at {folder}")
            return saved,folder
        seed = config["seed"]
        torch.manual_seed(seed)
        head = nn.Linear(tr[0].shape[1],config["subset"],bias=False)
        if prior is not None:
            with torch.no_grad():
                head.weight.copy_(prior)
        sampler = Batches(len(tr[1]),8 if aux is None else 4,1000+2*seed,"cpu")
        extra = Batches(len(aux[1]),4,1001+2*seed,"cpu") if aux is not None else None
        optimizer = build_optimizer(head.parameters(),"adamw",config["lr"],config["wd"])
        schedule = build_lr_scheduler(optimizer,"cosine",50,MAX_STEPS,warmup_type="linear",warmup_lr=1e-5)
        scale = math.exp(4.60517)
        best = -1
        for step in range(MAX_STEPS):
            idx = sampler.next()
            x,y = tr[0][idx],tr[1][idx]
            if extra is not None:
                idx = extra.next()
                x,y = torch.cat((x,aux[0][idx])),torch.cat((y,aux[1][idx]))
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(head(x)*scale,y).backward()
            optimizer.step()
            schedule.step()
            if step%100==0:
                with torch.no_grad():
                    correct = int((head(va[0]).argmax(1)==va[1]).sum())
                if correct>best:
                    best,best_step,weights = correct,step+1,head.weight.detach().clone()
                    # A strict first-maximum rule can never replace a perfect validation score.
                    if best==len(va[1]):
                        break
        save_tensor(model,weights)
        saved = dict(config=config,validation_correct=best,validation_total=len(va[1]),selected_step=best_step,
                     executed_updates=step+1,checkpoint_sha256=file_hash(model))
        save_json(record,saved)
        return saved,folder


def run_cell(images, manifest_id, pool, subset, shots, target, profile):
    directory = imagenet_embeddings.DEST / "three-modal" / profile / f"{target}-{subset}-{shots}shot"
    mapping = class_maps()[subset]
    ids = sorted(mapping)
    references = (PUBLISHED if target=="audio" else IMAGE_PAPER)[subset]
    settings = [(0.001,0.0)] if profile=="pilot" else list(itertools.product((.1,.01,.001,.0001),(0.,.01,.0001)))
    data, selected, audio_source, meta = load_inputs(subset,shots,profile)
    audit = OUT/f"checks/audio/{profile}/esc-{subset}-{shots}shot/summary.json"
    config_base = dict(inputs=manifest_id, subset=subset, shots=shots, target=target, audio=meta["feature_sha256"],
                       split_protocol="keep available official rows, sample replacements within official partition",
                       implementation=file_hash(Path(__file__)), runtime=environment(torch.device("cpu")))
    identity = fingerprint(dict(base=config_base, profile=profile, original_audio_audit=file_hash(audit)))
    with run_lock(directory):
        summary_path = directory/"summary.json"
        if summary_path.is_file():
            completed = json.loads(summary_path.read_text())
            if (completed["identity"]==identity and all(file_hash(directory/p)==h for p,h in completed["evidence_sha256"].items())):
                return
        samples, runs, trials, decisions = {}, [], [], {}
        correct_by_class = defaultdict(list)
        image_x, independent_x, image_y, image_test_paths = test_images(images, ids)
        for fold in range(1,6):
            image_parts, image_paths, exact = image_split(*pool,ids,shots,fold)
            audio_parts, text, audio_paths = split_fold(data,mapping,fold,shots)
            if dict(zip(("train","validation","test"),audio_paths))!=json.loads((audio_source/f"split-{fold}.json").read_text()):
                raise ValueError("Original recording fold differs from the audited Table 25 control")
            audio_parts = [(F.normalize(x),y) for x,y in audio_parts]
            text = F.normalize(text)
            if target=="image":
                tr,va = image_parts
                tx,ty,test_paths = image_x,image_y,image_test_paths
                train_paths,val_paths = image_paths
            else:
                tr,va,(tx,ty) = audio_parts
                train_paths,val_paths,test_paths = audio_paths
            samples[str(fold)] = dict(train=train_paths,val=val_paths,test=test_paths,auxiliary={})
            if target=="image":
                samples[str(fold)]["official_image_matches"] = dict(train=exact[0],val=exact[1])
            for seed in (0,1,2):
                if target=="image":
                    aux_parts,_,aux_paths = split_fold(data,mapping,seed+1,1)
                    other,other_names = aux_parts[0],aux_paths[0]
                else:
                    aux_parts,aux_paths,aux_exact = image_split(*pool,ids,1,seed+1)
                    other,other_names = aux_parts[0],aux_paths[0]
                samples[str(fold)]["auxiliary"][str(seed)] = dict(one_per_class=other_names,
                        **({"official_image_matches":aux_exact[0]} if target=="audio" else {}))
                weights = load_weights(selected,fold,seed,meta["feature_sha256"],fingerprint(audio_paths)) if target=="audio" else {}
                for method in references:
                    if method in weights:
                        ref = selected[fold,seed,method]
                        w = weights[method]
                        name = f"audio/candidates/{ref['candidate']}"
                        score,step,sha = float(ref["validation_pct"]),int(ref["selected_step"]),ref["checkpoint_sha256"]
                    else:
                        aux,prior = auxiliary(method,other,text,subset)
                        roster = [train_paths,val_paths,other_names if aux is not None and method.split("_")[1]!="text" else []]
                        candidates = []
                        for lr,wd in settings:
                            config = dict(config_base,fold=fold,seed=seed,method=method,lr=lr,wd=wd,split=fingerprint(roster))
                            fitted,path = candidate(config,tr,va,aux,prior)
                            candidates.append((fitted,path))
                        best,path = max(candidates,key=lambda v:v[0]["validation_correct"])
                        for fit,loc in candidates:
                            trials.append(dict(fold=fold,seed=seed,method=method,lr=fit["config"]["lr"],wd=fit["config"]["wd"],
                                        selected=loc==path,validation_correct=fit["validation_correct"],validation_total=len(va[1]),
                                        selected_step=fit["selected_step"],candidate=str(loc.relative_to(OUT))))
                        w = torch.load(path/"model.pt",map_location="cpu",weights_only=True)
                        name,sha,step = str(path.relative_to(OUT)),best["checkpoint_sha256"],best["selected_step"]
                        score = 100*best["validation_correct"]/len(va[1])
                    val_pred = F.linear(va[0],w).argmax(1)
                    if abs(100*int((val_pred==va[1]).sum())/len(val_pred)-score)>1e-8:
                        raise ValueError(f"Independent validation replay failed at {name}")
                    pred = F.linear(tx,w).argmax(1)
                    correct = int((pred==ty).sum())
                    digest = prediction_hash(pred)
                    if method in weights and (digest!=ref["predictions_sha256"] or correct!=int(ref["correct"])):
                        raise ValueError("Audio-only or audio-plus-text replay differs from original Table 25 result")
                    repeat = int((F.linear(independent_x,w).argmax(1)==pred).sum()) if target=="image" else None
                    decisions[f"{fold}/{seed}/{method}"]=pred.to(torch.int16)
                    correct_by_class[method].append([100*float((pred[ty==c]==c).double().mean()) for c in range(subset)])
                    runs.append(dict(fold=fold,seed=seed,method=method,validation_pct=score,selected_step=step,correct=correct,
                                     total=len(ty),test_pct=100*correct/len(ty),predictions_sha256=digest,
                                     independent_image_agreement=repeat,candidate=name,checkpoint_sha256=sha))
            status(f"ESC {target} {subset} {shots}-shot {profile}: {fold}/5 folds")
        base = np.mean(correct_by_class[target+"_only"],axis=0)
        means = []
        for method in references:
            values = np.mean(correct_by_class[method],axis=0)
            ref = references[method][(1,2,4).index(shots)]
            delta = values-base
            lo,hi = bootstrap_classes(delta)
            means.append(dict(target=target,subset=subset,shots=shots,method=method,local_pct=float(values.mean()),
                              paper_pct=ref,gap_pp=float(values.mean())-ref,gain_pp=float(delta.mean()),
                              lower_pp=lo,upper_pp=hi))
        save_json(directory/"splits.json",samples)
        save_tensor(directory/"decisions.pt",dict(imagenet_class_ids=ids,predictions=decisions,
                    truth_by_fold={str(f): (image_y if target=="image" else split_fold(data,mapping,f,shots)[0][2][1]) for f in range(1,6)}))
        write_csv(directory/"per-run.csv",runs,list(runs[0]))
        write_csv(directory/"validation.csv",trials,list(trials[0]))
        write_csv(directory/"comparison.csv",means,list(means[0]))
        files = ("splits.json","decisions.pt","per-run.csv","validation.csv","comparison.csv")
        save_json(summary_path,dict(identity=identity,target=target,subset=subset,shots=shots,profile=profile,
                    runner_sha256=config_base["implementation"],input_manifest_sha256=manifest_id,audio_audit_sha256=file_hash(audit),
                    selected_heads=len(runs),new_candidates=len(trials),original_audio_heads=30 if target=="audio" else 0,
                    comparison=means,evidence_sha256={p:file_hash(directory/p) for p in files}))


def run(targets, subsets, shot_counts, profiles):
    images, input_id = imagenet_embeddings.load()
    pool = support_pool(images)
    for profile,shots,subset,target in itertools.product(profiles,shot_counts,subsets,targets):
        run_cell(images,input_id,pool,subset,shots,target,profile)
