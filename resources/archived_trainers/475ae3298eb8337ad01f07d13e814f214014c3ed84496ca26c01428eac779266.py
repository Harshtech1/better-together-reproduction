"""Independently score both CLIP prototype transfers in float64 and compare every decision with its GB10 result."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from .clip_fewshot_audit import feature_inputs
from .clip_prototype_report import completed, contrast
from .common import OUT, VISION, file_hash, save_json, status
from .coverage import CLIP_ENCODERS, PROBE_METHODS
from .report import write_csv


def unit_rows(x):
    return x/np.maximum(np.sqrt((x*x).sum(axis=1,keepdims=True)),1e-12)


def class_scores(x, support, heads):
    center = np.mean(support,axis=0)
    prototypes = unit_rows(unit_rows(support-center))
    cosine = unit_rows(x-center)@prototypes.T
    def normalize(scores):
        return unit_rows(scores-scores.mean(axis=1,keepdims=True))
    scores = {"prototype":cosine}
    normalized_cosine = normalize(cosine)
    for arm,(weight,scale) in heads.items():
        base = (x@weight.T)*scale
        scores[arm] = base
        scores[arm+"_prototype"] = normalize(base) + normalized_cosine
    return scores


def independent_support(data, dataset, seed):
    path = VISION/"indices"/dataset/f"shot_1-seed_{seed}.json"
    samples = json.loads(path.read_text())["train"]
    lookup = {p:i for i,p in enumerate(data["paths"])}
    sup = []
    for row, released_index in zip(samples["data"],samples["indices"],strict=True):
        p = Path(row["impath"]).relative_to("data").as_posix()
        label = row["label"]
        i = lookup[p]
        if i!=released_index or int(data["y"][i])!=label:
            raise ValueError("The independent support labels differ from the official one-shot roster")
        sup.append((label,i))
    sup.sort()
    if [s for s,_ in sup]!=list(range(len(sup))):
        raise ValueError("The independent CLIP control requires exactly one support per class")
    chosen = [i for _,i in sup]
    return data["x"][chosen].numpy().astype(np.float64), file_hash(path)


def run():
    implementation_hash = file_hash(Path(__file__))
    source = completed(OUT)
    if len(source)!=18:
        raise ValueError("The matched native transfer requires all 18 encoder and dataset pairs")
    dest = OUT/"clip-prototypes"/"float64"
    seed_rows,differences,alt,source_hashes = [],[],{},{}
    for (ds,enc),(native,meta,folder) in sorted(source.items()):
        manifest = json.loads((OUT/"aligned"/enc/ds/"1shot-pilot-1_2_3/summary.json").read_text())
        data,_ = feature_inputs(ds,enc,manifest)
        test = data["test"]
        with (folder/"per-seed.csv").open(newline="") as stream:
            ref = {(int(r["seed"]),r["arm"]):r for r in csv.DictReader(stream)}
        fixed = {arm:[] for arm in native}
        with gzip.open(folder/"predictions.csv.gz","rt",newline="") as stream:
            rows = csv.DictReader(stream)
            for seed in (1,2,3):
                sup,support_sha = independent_support(data["train"],ds,seed)
                heads = {}
                for method in PROBE_METHODS:
                    r = ref[seed,method]
                    pt = OUT/"aligned/candidates"/r["candidate"]/"model.pt"
                    if file_hash(pt)!=r["checkpoint_sha256"]:
                        raise ValueError(f"Independent CLIP readout has a different checkpoint at {pt}")
                    state = torch.load(pt,map_location="cpu",weights_only=True)
                    heads[method] = (state["head.weight"].double().numpy(),float(state["img_scale"]))
                tally = {arm:{"archive_correct":0,"float64_correct":0,"differences":0} for arm in native}
                for start in range(0,len(test["y"]),512):
                    stop = min(start+512,len(test["y"]))
                    rows_batch = [next(rows) for _ in range(stop-start)]
                    truth = test["y"][start:stop].numpy()
                    if ([r["image"] for r in rows_batch]!=test["paths"][start:stop]
                            or any(int(r["seed"])!=seed for r in rows_batch) or [int(r["label"]) for r in rows_batch]!=truth.tolist()):
                        raise ValueError("Archived held-out labels, image order or seed differs from the official roster")
                    scores = class_scores(test["x"][start:stop].double().numpy(),sup,heads)
                    for arm,values in scores.items():
                        pred = np.argmax(values,axis=1)
                        saved = np.array([int(r[arm]) for r in rows_batch])
                        mismatch = np.flatnonzero(saved!=pred)
                        tt = tally[arm]
                        tt["archive_correct"] += int(np.sum(saved==truth))
                        tt["float64_correct"] += int(np.sum(pred==truth))
                        tt["differences"] += len(mismatch)
                        for j in mismatch:
                            differences.append(dict(encoder=enc,dataset=ds,seed=seed,arm=arm,image=rows_batch[j]["image"],
                                                    label=int(truth[j]),native=int(saved[j]),float64=int(pred[j]),
                                                    score_gap=float(values[j,pred[j]]-values[j,saved[j]])))
                for arm,tt in tally.items():
                    if tt["archive_correct"]!=int(ref[seed,arm]["correct"]):
                        raise ValueError(f"Stored per-image predictions disagree with the reported {ds}/{enc}/{arm} count")
                    fixed[arm].append(100*tt["float64_correct"]/len(test["y"]))
                    seed_rows.append(dict(dataset=ds,encoder=enc,seed=seed,arm=arm,n_test=len(test["y"]),
                                          official_support_sha256=support_sha,**tt))
            if next(rows,None) is not None:
                raise ValueError("Unexpected extra rows in the archived native decisions")
        alt[ds,enc] = ({k:np.mean(v) for k,v in fixed.items()},None,None)
        source_hashes[f"{enc}/{ds}"] = file_hash(folder/"summary.json")
        status(f"Float64 replay scored all seven {enc} readouts on {ds}")
    write_csv(dest/"per-seed-arm.csv",seed_rows,list(seed_rows[0]))
    write_csv(dest/"differences.csv",differences,["encoder","dataset","seed","arm","image","label","native","float64","score_gap"])
    expected = sum(m["predictions"] for _,m,_ in source.values())
    if sum(r["n_test"] for r in seed_rows)!=expected:
        raise ValueError("The two CLIP transfer implementations scored different numbers of decisions")
    primary = contrast(alt,"uml_init",CLIP_ENCODERS)
    save_json(dest/"summary.json",dict(predictions=expected,differences=len(differences),sources=source_hashes,primary=primary,
              original_primary=contrast(source,"uml_init",CLIP_ENCODERS),implementation_sha256=implementation_hash,
              evidence_sha256={k:file_hash(dest/k) for k in ("per-seed-arm.csv","differences.csv")}))
    status(f"Independently replayed {expected:,} CLIP transfer decisions, {len(differences)} precision-dependent class choices")
