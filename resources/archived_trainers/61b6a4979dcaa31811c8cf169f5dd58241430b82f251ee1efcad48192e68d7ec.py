"""Prepare disjoint DINOv2 image support, either the actual paper splits or supplemental ImageNetV2 photos."""
import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import shift_assets, shift_features
from .assets import download
from .common import DOWNLOADS, VISION, atomic_write, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import build_transform
from .report import write_csv


DEST=shift_features.DEST/"dino"
METADATA="https://raw.githubusercontent.com/modestyachts/ImageNetV2/0b0c3fe89058e4c7ee2348938b3f4f706a931bf3/data/"
ROSTERS={"v2_threshold":"datasets/imagenetv2-a-44.json","imagenetv2":"datasets/imagenetv2-b-33.json","v2_top":"datasets/imagenetv2-c-12.json"}
DIGESTS={
    ROSTERS["v2_threshold"]:"6a7d6f805762c653b624e49ff15a65dc94672cf4a9f7fcae7aa04fedc1591c41",
    ROSTERS["imagenetv2"]:"ca1ebce4c2f450835a8640ed447304d3d4318647f3930d7ba752b12ee692728d",
    ROSTERS["v2_top"]:"1740edd79b830431423096ab8401df6a145c89c09696ce2d926aa59ddbb0e7a9",
    "metadata/near_duplicates.json":"857d9c3b83fb6838c6a46fa8ad09a19191080b17b9af816b2875ad3becd32c4b",
    "metadata/candidate_blacklist.json":"20f85b7a480b2e546b8842c3ebe3a0de0bd62f6f788973b9fa93c590fa8c6089",
}


def metadata(fetch):
    values={}
    for name,digest in DIGESTS.items():
        path=DOWNLOADS/"imagenetv2/metadata"/Path(name).name
        if not path.is_file() and fetch:
            atomic_write(path,lambda tmp:download(METADATA+name,tmp))
        if file_hash(path)!=digest:
            raise ValueError("Unexpected ImageNetV2 author metadata")
        values[name]=json.loads(path.read_text())
    return values


def components(neighbors):
    parent={}

    def root(key):
        parent.setdefault(key,key)
        while parent[key]!=key:
            parent[key]=parent[parent[key]]
            key=parent[key]
        return key

    for key,links in neighbors.items():
        for other in links:
            a,b=root(key),root(other)
            parent[max(a,b)]=min(a,b)
    return {key:root(key) for key in parent}


def supplemental(folder, fetch):
    sources=metadata(fetch)
    synsets,_=shift_features.synset_labels()
    roster={name:{cid:synsets[wnid] for cid,wnid in sources[path]["image_filenames"]} for name,path in ROSTERS.items()}
    if any(Counter(labels.values())!=Counter({c:10 for c in range(1000)}) for labels in roster.values()):
        raise ValueError("Each official ImageNetV2 roster must have ten images per class")
    groups=components(sources["metadata/near_duplicates.json"])
    matched=roster["imagenetv2"]
    excluded_groups={groups.get(cid,cid) for cid in matched}
    blocked=set(sources["metadata/candidate_blacklist.json"])
    forbidden_hashes=set()
    for domain in shift_assets.SOURCES:
        receipts=set()
        for name,c,content in shift_features.images(shift_assets.archive(domain,fetch),domain,synsets):
            if domain=="imagenetv2" and matched.get(Path(name).stem)!=c:
                raise ValueError("The actual matched-frequency archive differs from its official photograph roster")
            receipts.add(name)
            forbidden_hashes.add(hashlib.sha256(content).hexdigest())
        if len(receipts)!=shift_assets.SOURCES[domain][1]:
            raise ValueError("An external test archive has missing filenames")
    pool=defaultdict(list)
    info={}
    for source in ("v2_threshold","v2_top"):
        seen=set()
        for name,c,content in shift_features.images(shift_assets.archive(source,fetch),"imagenetv2",synsets):
            cid=Path(name).stem
            if cid in seen or roster[source].get(cid)!=c:
                raise ValueError("A supplemental image is repeated or disagrees with its official source label")
            seen.add(cid)
            digest=hashlib.sha256(content).hexdigest()
            group=groups.get(cid,cid)
            if cid in info:
                if (info[cid]["sha256"],info[cid]["class"])!=(digest,c):
                    raise ValueError("Two author releases disagree about the same candidate")
                continue
            if group in excluded_groups or cid in blocked or digest in forbidden_hashes:
                continue
            info[cid]={"class":c,"sha256":digest,"group":group,"source":source,"member":name}
        if seen!=set(roster[source]):
            raise ValueError("The supplemental release differs from its pinned official photograph list")
    # Collapse both types of duplicate relation transitively, including cross-class conflicts.
    relations=defaultdict(list)
    for cid,r in info.items():
        relations[cid]=["group/"+r["group"],"sha256/"+r["sha256"]]
    duplicate_groups=components(relations)
    by_group=defaultdict(list)
    for cid in info:
        by_group[duplicate_groups[cid]].append(cid)
    for members in by_group.values():
        if len({info[cid]["class"] for cid in members})==1:
            cid=min(members)
            pool[info[cid]["class"]].append(cid)
    counts={c:len(pool[c]) for c in range(1000)}
    if min(counts.values())<1:
        raise ValueError("After duplicate exclusion the supplemental pool lacks a training example in some ImageNet classes")
    splits={}
    for seed in (1,2,3):
        train,val=[],[]
        for c in range(1000):
            rng=np.random.default_rng(np.random.SeedSequence([251008492,seed,c]))
            order=rng.permutation(sorted(pool[c])).tolist()
            train.append(order[0])
            val.extend(order[1:2])
        splits[f"1/{seed}/train"]=train
        splits[f"1/{seed}/val"]=val
    selected=set().union(*splits.values())
    needed={}
    for source in ("v2_threshold","v2_top"):
        for name,c,content in shift_features.images(shift_assets.archive(source),"imagenetv2",synsets):
            cid=Path(name).stem
            if cid in selected and info[cid]["source"]==source:
                needed[cid]=content
    details=dict(protocol="Train one shot per ImageNet class on independent Threshold0.7 or TopImages photographs. "
                 "Use one separate validation photograph wherever available. Keep the complete matched-frequency set external.",
                 author_rosters=DIGESTS,external_archives={d:r[3] for d,r in shift_assets.SOURCES.items()},
                 source_archives={d:r[3] for d,r in shift_assets.SUPPLEMENTAL.items()},eligible=sum(counts.values()),
                 source_min=min(counts.values()),source_max=max(counts.values()),val_classes=sum(n>=2 for n in counts.values()),
                 matched_candidate_ids=len(matched),target_distinct_payloads=len(forbidden_hashes))
    write_csv(folder/"pool.csv",[dict(candidate=k,**v,representative=k in pool[v["class"]],selected=k in selected)
               for k,v in sorted(info.items())],["candidate","class","sha256","group","source","member","representative","selected"])
    return splits,{cid:info[cid] for cid in selected},lambda key:needed[key],details


def original(root, shots):
    root=Path(root).resolve()
    paths,info,origins={},{},{}
    for k in shots:
        for seed in (1,2,3):
            path=VISION/f"indices/imagenet/shot_{k}-seed_{seed}.json"
            origins[f"{k}/{seed}"]=file_hash(path)
            parts=json.loads(path.read_text())
            for part in ("train","val"):
                keys=[]
                for r in parts[part]["data"]:
                    relative=Path(r["impath"]).relative_to("data/imagenet/images").as_posix()
                    key=root/relative
                    if not key.is_file():
                        raise FileNotFoundError(f"Original ImageNet support requires {key}")
                    c=int(r["label"])
                    if relative not in info:
                        info[relative]={"class":c,"sha256":file_hash(key),"source":"ILSVRC2012","member":relative}
                    if info[relative]["class"]!=c:
                        raise ValueError("One original support filename has conflicting labels")
                    keys.append(relative)
                if len(keys)!=len(set(keys)) or Counter(info[n]["class"] for n in keys)!=Counter({c:k if part=="train" else min(k,4) for c in range(1000)}):
                    raise ValueError("The original support differs from the published balanced split")
                paths[f"{k}/{seed}/{part}"]=keys
            if set(paths[f"{k}/{seed}/train"])&set(paths[f"{k}/{seed}/val"]):
                raise ValueError("An original training image appeared in source validation")
    return paths,info,lambda key:(root/key).read_bytes(),dict(protocol="Original published ImageNet training and validation filenames.",splits=origins)


@torch.inference_mode()
def prepare(source,device_name,fetch=False,root=None,shots=(1,2,4,8,16)):
    torch.set_num_threads(2)
    device=resolve_device(device_name)
    folder=DEST/source
    if source=="supplemental" and root is not None:
        raise ValueError("The supplemental source uses the two public ImageNetV2 archives")
    if source=="imagenet":
        if root is None:
            raise ValueError("Supply a local ImageNet image root containing the published train filenames")
        folder=folder/("shots-"+"-".join(map(str,shots)))
    with run_lock(folder):
        weights,digest=shift_features.weight_artifact("dinov2_small")
        spec=dict(source=source,root=str(Path(root).resolve()) if root else None,shots=list(shots) if root else [1],
                  runner=file_hash(Path(__file__)),encoder=file_hash(Path(shift_features.__file__)),weights=digest,
                  transform=file_hash(VISION/"engine/transforms/default.py"),environment=environment(device))
        marker=folder/"summary.json"
        if marker.is_file():
            old=json.loads(marker.read_text())
            if old["spec"]==spec and all(file_hash(folder/p)==h for p,h in old["files"].items()):
                return folder
        splits,info,read,details=original(root,shots) if source=="imagenet" else supplemental(folder,fetch)
        keys=sorted(info)
        if set(keys)!=set().union(*splits.values()):
            raise ValueError("DINO support does not match the three training and validation rosters")
        model=shift_features.image_encoder("dinov2_small",weights,device)
        transform=build_transform("crop")
        def decode(key):
            content=read(key)
            if hashlib.sha256(content).hexdigest()!=info[key]["sha256"]:
                raise ValueError("A support photograph changed during extraction")
            with Image.open(io.BytesIO(content)) as im:
                return transform(im.convert("RGB"))
        xs=[]
        with ThreadPoolExecutor(max_workers=3) as workers:
            for i in range(0,len(keys),48):
                batch=torch.stack(list(workers.map(decode,keys[i:i+48])))
                xs.append(model(batch.to(device)).float().cpu())
                if i%1200==0:
                    status(f"{source} DINOv2 support {min(i+48,len(keys)):,}/{len(keys):,}")
        x=torch.cat(xs)
        if x.shape!=(len(keys),384) or not torch.isfinite(x).all():
            raise ValueError("Invalid DINOv2-S/14 support embeddings")
        save_tensor(folder/"features.pt",dict(x=x,y=torch.tensor([info[key]["class"] for key in keys]),keys=keys))
        write_csv(folder/"images.csv",[dict(key=key,**info[key]) for key in keys],["key",*info[keys[0]]])
        save_json(folder/"splits.json",splits)
        files=["features.pt","images.csv","splits.json"]+(["pool.csv"] if source=="supplemental" else [])
        save_json(marker,dict(spec=spec,details=details,unique_images=len(keys),split_identity=fingerprint(splits),
                              files={p:file_hash(folder/p) for p in files}))
        return folder
