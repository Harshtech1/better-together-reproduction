"""Prepare named, partition-matched replacement support for the full Table 22 ImageNet row."""
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from . import esc_three_modal, imagenet_embeddings as sources
from .common import DOWNLOADS, OUT, VISION, file_hash, run_lock, save_json, save_tensor
from .native_clip_normalization import read_rows
from .report import write_csv


DEST = OUT / "imagenet-rn50"
SHOTS, SEEDS = (1, 2, 4, 8, 16), (1, 2, 3)


def split_rows(meta, pool):
    splits, rows, source_hashes = {}, [], {}
    for k,seed in itertools.product(SHOTS,SEEDS):
        split_file = VISION / f"indices/imagenet/shot_{k}-seed_{seed}.json"
        native = json.loads(split_file.read_text())
        source_hashes[f"{k}/{seed}"] = file_hash(split_file)
        for part in ("train","val"):
            wanted = defaultdict(list)
            order = []
            for ix,row in zip(native[part]["indices"],native[part]["data"],strict=True):
                name = row["impath"].split("/images/")[-1]
                label = row["label"]
                if meta[part][ix] != [name, label, row["classname"]]:
                    raise ValueError("The Table 22 filename differs from its published index")
                wanted[label].append(name)
                order.append(name)
            actual = {}
            for label, names in sorted(wanted.items()):
                if len(names) != (k if part=="train" else min(k,4)):
                    raise ValueError("A published Table 22 class is missing support")
                rng = random.Random(f"better-together-table22-rn50/{part}/{seed}/{k}/{label}")
                chosen = esc_three_modal.select_paths(names, pool[part,label], rng)
                actual.update(zip(names,chosen,strict=True))
            selected = [actual[n] for n in order]
            if len(selected)!=len(set(selected)) or len(wanted)!=1000:
                raise ValueError("Duplicate or incomplete replacement support")
            key = f"{k}/{seed}/{part}"
            splits[key] = selected
            rows.extend(dict(shots=k,seed=seed,partition=part,requested=a,used=b,exact=a==b) for a,b in zip(order,selected,strict=True))
        if set(splits[f"{k}/{seed}/train"]).intersection(splits[f"{k}/{seed}/val"]):
            raise ValueError("A replacement image appeared in both training and validation")
    return splits,rows,source_hashes


def prepare():
    torch.set_num_threads(2)
    folder = DEST/"inputs"
    with run_lock(folder):
        public = sources.DEST/"inputs/summary.json"
        source = json.loads(public.read_text())
        source_manifest = json.loads(sources.SOURCES.read_text())
        signature = dict(rn_sources=file_hash(sources.SOURCES), matched_evaluation=file_hash(public),
                         implementation=file_hash(Path(__file__)))
        marker = folder/"summary.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved["identity"]==signature and all(file_hash(folder/p)==h for p,h in saved["files"].items()):
                return
        if source["source_sha256"]!=signature["rn_sources"] or source["matched_test_rows"]!=50000:
            raise ValueError("The two RN50 evaluation releases require the verified filename mapping")
        source_dir = public.parent
        roster = source_dir/"test-matches.csv"
        if file_hash(roster)!=source["evidence_sha256"]["test-matches.csv"]:
            raise ValueError("The independent ImageNet evaluation correspondence changed")
        for key,row in source_manifest["files"].items():
            if key.startswith("tarp/rn50/") or key in ("split_ImageNet.json","ezpc/ImageNet/embeddings/RN50_test_embeddings.pt"):
                if file_hash(DOWNLOADS/key)!=row["sha256"]:
                    raise ValueError(f"Changed RN50 input {key}")
        meta = json.loads((DOWNLOADS/"split_ImageNet.json").read_text())
        rosters = sources.support_rosters(meta)
        val = {r[0] for r in meta["val"]}
        names, vectors, entries = [], [], []
        classes = list(range(1000))
        for (k, seed),roster_by_class in rosters.items():
            x, paths = sources.support_features(k,seed,roster_by_class,classes)
            names.extend(paths)
            vectors.append(x)
            entries.extend(dict(path=name,shots=k,seed=seed,imagenet_class=i//k) for i,name in enumerate(paths))
        features = torch.cat(vectors)
        del vectors
        repeated = sources.repeated_support(entries,features)
        write_csv(folder/"duplicate-anchors.csv",repeated,list(repeated[0]))
        unique = sorted(set(names))
        index = {p:i for i,p in enumerate(unique)}
        reduced = torch.zeros(len(unique),1024)
        reduced.index_add_(0,torch.tensor([index[n] for n in names]),features)
        reduced = F.normalize(reduced)
        del features
        label_of = {r["path"]:r["imagenet_class"] for r in entries}
        pool = defaultdict(set)
        for name in unique:
            pool["val" if name in val else "train",label_of[name]].add(name)
        if len(pool)!=2000 or min(len(pool["val",c]) for c in classes)<4 or min(len(pool["train",c]) for c in classes)<16:
            raise ValueError("The named support cannot cover each published class and partition")
        split, used, hashes = split_rows(meta,pool)
        scores = read_rows(source_dir/"test-matches.csv")
        test_paths = [r["path"] for r in scores]
        test_y = torch.tensor([int(r["label"]) for r in scores])
        canonical = sorted(meta["test"],key=lambda r:r[0])
        if test_paths != [r[0] for r in canonical] or not torch.equal(test_y,torch.tensor([r[1] for r in canonical])):
            raise ValueError("The RN50 test identity differs from the official test roster")
        del meta
        tarp = DOWNLOADS/"tarp/rn50/seed1/imagenet"
        a = F.normalize(sources.tensor(tarp/"seed1_test_clip_f.pt").float())
        b = F.normalize(sources.tensor(DOWNLOADS/"ezpc/ImageNet/embeddings/RN50_test_embeddings.pt")[[int(r["ezpc_row"]) for r in scores]].float())
        if a.shape!=b.shape or a.shape!=(50000,1024) or not torch.equal(test_y,sources.tensor(tarp/"seed1_test_clip_l.pt")) or set(unique).intersection(test_paths):
            raise ValueError("The RN50 support or test releases disagree on the official roster")
        cosine=(a*b).sum(1)
        if abs(float(cosine.min())-source["minimum_cosine"])>.00001:
            raise ValueError("The RN50 test correspondence differs from the verified image matches")
        overlap=[]
        for k,seed,part in itertools.product(SHOTS,SEEDS,("train","val")):
            selected=[r for r in used if (r["shots"],r["seed"],r["partition"])==(k,seed,part)]
            overlap.append(dict(shots=k,seed=seed,partition=part,exact=sum(r["exact"] for r in selected),total=len(selected)))
        write_csv(folder/"occurrences.csv",used,list(used[0]))
        write_csv(folder/"overlap.csv",overlap,list(overlap[0]))
        save_json(folder/"splits.json",split)
        save_tensor(folder/"features.pt",dict(paths=unique,support=reduced,y=torch.tensor([label_of[p] for p in unique]),
                                              test_x=a, second_test=b, test_paths=test_paths, test_y=test_y))
        files=("duplicate-anchors.csv","occurrences.csv","overlap.csv","splits.json","features.pt")
        save_json(marker,dict(identity=signature,original_splits=hashes,classes=1000,distinct_source_images=len(unique),
                              support_occurrences=len(names),requested=len(used),original_occurrences=sum(r["exact"] for r in used),
                              duplicate_pairs=len(repeated),duplicate_top1=sum(r["rank_within_class"]==1 for r in repeated),
                              test_images=len(a),minimum_matched_test_cosine=float(cosine.min()),files={p:file_hash(folder/p) for p in files}))
