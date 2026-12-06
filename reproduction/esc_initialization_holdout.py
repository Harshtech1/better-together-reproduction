"""Score the registered initialization trial on its unseen sketch holdout and two secondary sets."""
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from . import esc_initialization as trial, esc_v2_holdout, imagenet_embeddings
from .assets import CLIP_WEIGHTS
from .audio import class_maps
from .audio_prototypes import bootstrap_classes, prediction_hash
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, resolve_device, run_lock, save_json, save_tensor, status
from .esc_image_transfer import test_images
from .report import write_csv
from engine.clip import clip
from engine.transforms.default import build_transform


REPO = "songweig/imagenet_sketch"
REV = "0d8b8b5380efe50baae075842505918ad43c88fe"
SHA = "4d3ce6b82a7c48aabf14aeac105eb533e75707f152cc858f55bfc022031a72ed"
FILE = "data/ImageNet-Sketch.zip"
SKETCH = imagenet_embeddings.DEST/"sketch"


@torch.inference_mode()
def extract(device_name,fetch=False):
    device = resolve_device(device_name)
    archive=DOWNLOADS/"imagenet-sketch"/FILE
    if fetch and not archive.is_file():
        from huggingface_hub import hf_hub_download
        hf_hub_download(REPO,FILE,repo_type="dataset",revision=REV,local_dir=DOWNLOADS/"imagenet-sketch",token=False)
    raw_id=file_hash(archive)
    name,digest=CLIP_WEIGHTS["clip_rn50"]
    weights=DOWNLOADS/name
    if raw_id!=SHA or file_hash(weights)!=digest:
        raise ValueError("Sketch archive or RN50 encoder differs from its verified checksum")
    split=VISION/"indices/imagenet/shot_1-seed_1.json"
    rows=json.loads(split.read_text())["train"]["data"]
    synsets={PurePosixPath(r["impath"]).parent.name:r["label"] for r in rows}
    if len(synsets)!=1000 or set(synsets.values())!=set(range(1000)):
        raise ValueError("Unknown ImageNet synset order")
    classes=sorted(class_maps()[27])
    spec=dict(repo=REPO,revision=REV,archive_sha256=raw_id,encoder_sha256=digest,classes=classes,split_sha256=file_hash(split),
              implementation_sha256=file_hash(Path(__file__)),transform_sha256=file_hash(VISION/"engine/transforms/default.py"),
              runtime=environment(device))
    with run_lock(SKETCH):
        marker=SKETCH/"summary.json"
        if marker.is_file():
            old=json.loads(marker.read_text())
            if old["spec"]==spec and all(file_hash(SKETCH/p)==h for p,h in old["files"].items()):
                return
        with zipfile.ZipFile(archive) as source:
            selected,counts=[],Counter()
            for member in source.infolist():
                path=PurePosixPath(member.filename)
                if (member.is_dir() or path.name.startswith(".") or "__MACOSX" in path.parts
                        or path.parent.name not in synsets or path.suffix.lower() not in (".jpg",".jpeg",".png")):
                    continue
                label=synsets[path.parent.name]
                counts[label]+=1
                if label in classes:
                    selected.append((member.filename,label))
            if sum(counts.values())!=50889 or len(counts)!=1000 or len(set(x[0] for x in selected))!=len(selected):
                raise ValueError(f"Incomplete ImageNet-Sketch release: {sum(counts.values())} images in {len(counts)} classes")
            model,_=clip.load(str(weights),device="cpu",jit=False)
            model.float().eval().requires_grad_(False).to(device)
            transform=build_transform("crop")
            ordered=sorted(selected)
            chunks,items=[],[]
            for offset in range(0,len(ordered),32):
                batch=[]
                for path,c in ordered[offset:offset+32]:
                    content=source.read(path)
                    with Image.open(io.BytesIO(content)) as im:
                        batch.append(transform(im.convert("RGB")))
                    items.append(dict(path=path,imagenet_class=c,sha256=hashlib.sha256(content).hexdigest()))
                chunks.append(F.normalize(model.encode_image(torch.stack(batch).to(device)).float()).cpu())
        x=torch.cat(chunks)
        if x.shape!=(len(ordered),1024) or not torch.isfinite(x).all():
            raise ValueError("Invalid ImageNet-Sketch feature rows")
        save_tensor(SKETCH/"features.pt",dict(x=x,y=torch.tensor([c for _,c in ordered]),paths=[p for p,c in ordered]))
        write_csv(SKETCH/"images.csv",items,list(items[0]))
        save_json(marker,dict(spec=spec,archive_images=sum(counts.values()),test_images=len(ordered),
                unique_bytes=len({r["sha256"] for r in items}),per_class={c:counts[c] for c in classes},
                files={p:file_hash(SKETCH/p) for p in ("features.pt","images.csv")}))
        status(f"Encoded all {len(ordered)} sketch files in the 27 ESC classes")


def external(folder):
    meta=json.loads((folder/"summary.json").read_text())
    if any(file_hash(folder/p)!=h for p,h in meta["files"].items()):
        raise ValueError("External holdout identity changed")
    data=torch.load(folder/"features.pt",map_location="cpu",weights_only=True)
    lookup=torch.full((1000,),-1)
    lookup[sorted(class_maps()[27])]=torch.arange(27)
    labels=lookup[data["y"]]
    if labels.min()<0 or len(set(data["paths"]))!=len(labels):
        raise ValueError("Wrong class or repeated filename in the outside test set")
    return data["x"],labels,data["paths"]


@torch.inference_mode()
def score():
    with run_lock(trial.DEST):
        registration=trial.register()
        trained=json.loads((trial.DEST/"training.json").read_text())
        if (trained["registration_sha256"]!=registration or trained["matching_fits"]!=15 or
                trained["models_sha256"]!=file_hash(trial.DEST/"models.csv")):
            raise ValueError("The treatment requires fifteen controlled, reproduced baseline fits")
        images,_=imagenet_embeddings.load()
        ix,_,iy,inames=test_images(images,sorted(class_maps()[27]))
        v2=esc_v2_holdout.DEST/"inputs"
        tests={"imagenet":(ix,iy,inames),"imagenetv2":external(v2),"sketch":external(SKETCH)}
        native=torch.load(trial.BASE/"decisions.pt",weights_only=True,map_location="cpu")["predictions"]
        ext=torch.load(esc_v2_holdout.DEST/"pilot/image-27-1shot/decisions.pt",weights_only=True,map_location="cpu")
        if ext["filenames"]!=tests["imagenetv2"][2] or not torch.equal(ext["y"],tests["imagenetv2"][1]):
            raise ValueError("The secondary V2 test collection changed")
        with (trial.DEST/"models.csv").open(newline="") as stream:
            models=list(csv.DictReader(stream))
        if {(int(r["fold"]),int(r["seed"])) for r in models}!={(f,s) for f in range(1,6) for s in range(3)}:
            raise ValueError("Missing controlled training pair")
        summaries,per_class,per_run,by_dataset=[],[],[],{}
        mapping=class_maps()[27]
        for ds,(x,y,names) in tests.items():
            acc=defaultdict(list)
            rows=defaultdict(list)
            predictions={}
            for model in models:
                f,s=model["fold"],model["seed"]
                for arm in ("baseline","treatment","text_pair"):
                    path=OUT/model[arm]/"model.pt"
                    if file_hash(path)!=model[arm+"_sha256"]:
                        raise ValueError(f"Changed {arm} checkpoint for {f}/{s}")
                    w=torch.load(path,map_location="cpu",weights_only=True)
                    pred=(x@w.T).argmax(1)
                    if ds in ("imagenet","imagenetv2") and arm!="treatment":
                        original=native if ds=="imagenet" else ext["predictions"]
                        key="image_audio_text" if arm=="baseline" else "image_text"
                        if not torch.equal(original[f"{f}/{s}/{key}"].long(),pred):
                            raise ValueError("The original secondary-test predictions failed independent replay")
                    predictions[f"{f}/{s}/{arm}"]=pred.to(torch.int16)
                    correct=int((y==pred).sum())
                    values=[100*float((pred[y==c]==c).double().mean()) for c in range(27)]
                    acc[arm].append(values)
                    rows[arm].append(100*correct/len(y))
                    per_run.append(dict(dataset=ds,fold=f,seed=s,arm=arm,correct=correct,total=len(y),
                                        macro_pct=float(np.mean(values)),predictions_sha256=prediction_hash(pred),
                                        checkpoint_sha256=model[arm+"_sha256"]))
            means={m:np.mean(v,axis=0) for m,v in acc.items()}
            delta=means["treatment"]-means["baseline"]
            lo,hi=bootstrap_classes(delta)
            for i,c in enumerate(sorted(mapping)):
                per_class.append(dict(dataset=ds,imagenet_class=c,category=mapping[c],images=int((y==i).sum()),
                                      **{m:float(v[i]) for m,v in means.items()},gain_pp=float(delta[i])))
            summaries.append(dict(dataset=ds,images=len(y),**{m:float(v.mean()) for m,v in means.items()},
                                  **{m+"_row_pct":float(np.mean(v)) for m,v in rows.items()},gain_pp=float(delta.mean()),
                                  lower_pp=lo,upper_pp=hi,positive_classes=int(np.count_nonzero(delta>1e-9))))
            by_dataset[ds]=dict(y=y,paths=names,predictions=predictions)
        primary=next(r for r in summaries if r["dataset"]=="sketch")
        save_tensor(trial.DEST/"decisions.pt",by_dataset)
        write_csv(trial.DEST/"per-class.csv",per_class,list(per_class[0]))
        write_csv(trial.DEST/"per-run.csv",per_run,list(per_run[0]))
        write_csv(trial.DEST/"comparison.csv",summaries,list(summaries[0]))
        files=("decisions.pt","per-class.csv","per-run.csv","comparison.csv","models.csv")
        save_json(trial.DEST/"summary.json",dict(registration_sha256=registration,protocol_sha256=trial.LOCKED,
                  training_sha256=file_hash(trial.DEST/"training.json"),implementation_sha256=file_hash(Path(__file__)),
                  sketch_manifest_sha256=file_hash(SKETCH/"summary.json"),v2_manifest_sha256=file_hash(v2/"summary.json"),
                  primary=primary,criterion_met=primary["gain_pp"]>=1.0 and primary["lower_pp"]>0,
                  comparison=summaries,evidence_sha256={p:file_hash(trial.DEST/p) for p in files}))
        status(f"Registered sketch result: {primary['baseline']:.2f}% to {primary['treatment']:.2f}% ({primary['gain_pp']:+.2f} pp)")
