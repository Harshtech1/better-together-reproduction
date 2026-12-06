"""Transfer the same fitted ImageNet-ESC heads to the independent ImageNetV2 matched-frequency test."""
import csv
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .assets import CLIP_WEIGHTS
from .audio import class_maps
from .audio_prototypes import bootstrap_classes, prediction_hash
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, resolve_device, run_lock, save_json, save_tensor, status
from .esc_image_report import completed
from .report import write_csv
from engine.clip import clip
from engine.transforms.default import build_transform


REPO = "vaishaal/ImageNetV2"
REV = "d626240be2538720e83103a0e1178d24aca8b12c"
FILENAME = "imagenetv2-matched-frequency.tar.gz"
SHA = "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c"
DEST = OUT/"imagenet-esc/imagenetv2"


@torch.inference_mode()
def extract(device_name,fetch=False):
    device = resolve_device(device_name)
    path = DOWNLOADS/"imagenetv2"/FILENAME
    if fetch and not path.is_file():
        from huggingface_hub import hf_hub_download
        hf_hub_download(REPO,FILENAME,repo_type="dataset",revision=REV,local_dir=path.parent,token=False)
    if file_hash(path)!=SHA:
        raise ValueError("Unexpected ImageNetV2 release")
    weights,digest = CLIP_WEIGHTS["clip_rn50"]
    if file_hash(DOWNLOADS/weights)!=digest:
        raise ValueError("RN50 checkpoint differs from the original release")
    spec = dict(repository=REPO,revision=REV,archive_sha256=SHA,model_sha256=digest,runtime=environment(device),
                implementation_sha256=file_hash(Path(__file__)),transform_sha256=file_hash(VISION/"engine/transforms/default.py"),
                classes=sorted(class_maps()[27]))
    with run_lock(DEST/"inputs"):
        folder = DEST/"inputs"
        marker = folder/"summary.json"
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["spec"]==spec and all(file_hash(folder/p)==h for p,h in old["files"].items()):
                return
        counts, jpeg = Counter(),{}
        with tarfile.open(path,mode="r|*") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if not member.isfile() or name.suffix.lower() not in (".jpg",".jpeg") or name.name.startswith("."):
                    continue
                label = int(name.parent.name)
                counts[label]+=1
                if label in spec["classes"]:
                    key = f"{label}/{name.name}"
                    if key in jpeg:
                        raise ValueError("Repeated ImageNetV2 member")
                    jpeg[key] = (archive.extractfile(member).read(),label)
        if counts!=Counter({c:10 for c in range(1000)}) or len(jpeg)!=270:
            raise ValueError("Matched-frequency archive must have ten images per class")
        model,_=clip.load(str(DOWNLOADS/weights),device="cpu",jit=False)
        model.float().eval().requires_grad_(False).to(device)
        transform = build_transform("crop")
        names = sorted(jpeg)
        rows,xs = [],[]
        for offset in range(0,len(names),32):
            batch=[]
            for name in names[offset:offset+32]:
                data,label = jpeg[name]
                with Image.open(io.BytesIO(data)) as im:
                    batch.append(transform(im.convert("RGB")))
                rows.append(dict(path=name,imagenet_class=label,jpeg_sha256=hashlib.sha256(data).hexdigest()))
            xs.append(F.normalize(model.encode_image(torch.stack(batch).to(device)).float()).cpu())
        x=torch.cat(xs)
        if len({r["jpeg_sha256"] for r in rows})!=len(x) or x.shape!=(270,1024) or not torch.isfinite(x).all():
            raise ValueError("Invalid held-out features or duplicate JPEGs in the ESC image subset")
        save_tensor(folder/"features.pt",dict(x=x,y=torch.tensor([r["imagenet_class"] for r in rows]),paths=names))
        write_csv(folder/"images.csv",rows,list(rows[0]))
        save_json(marker,dict(spec=spec,archive_rows=sum(counts.values()),tested_images=len(x),
                              files={p:file_hash(folder/p) for p in ("features.pt","images.csv")}))
        status(f"Encoded {len(x)} ImageNetV2 photographs with the original RN50 checkpoint")


@torch.inference_mode()
def score(profiles):
    source=DEST/"inputs"
    meta=json.loads((source/"summary.json").read_text())
    if meta["spec"]["archive_sha256"]!=SHA or any(file_hash(source/p)!=h for p,h in meta["files"].items()):
        raise ValueError("External test features changed")
    data=torch.load(source/"features.pt",map_location="cpu",weights_only=True)
    maps=class_maps()
    for profile in profiles:
        for (target,n,k),(audit,original,_) in completed(OUT,profile).items():
            if target!="image":
                continue
            group=OUT/"imagenet-esc/three-modal"/profile/f"image-{n}-{k}shot"
            dest=DEST/profile/f"image-{n}-{k}shot"
            with run_lock(dest):
                model_id=file_hash(group/"summary.json")
                input_id=file_hash(source/"summary.json")
                if audit["source_sha256"]!=model_id:
                    raise ValueError("The selected head cohort differs from its replay")
                marker=dest/"summary.json"
                if marker.is_file():
                    old=json.loads(marker.read_text())
                    if (old["cohort_sha256"],old["input_sha256"],old["implementation_sha256"])==(model_id,input_id,file_hash(Path(__file__))) and all(file_hash(dest/p)==h for p,h in old["files"].items()):
                        continue
                ids=sorted(maps[n])
                lookup=torch.full((1000,),-1)
                lookup[ids]=torch.arange(n)
                y=lookup[data["y"]]
                keep=y>=0
                x,y=data["x"][keep],y[keep]
                names=[p for p,ok in zip(data["paths"],keep.tolist(),strict=True) if ok]
                if not torch.all(y.bincount()==10):
                    raise ValueError("External test subset is unbalanced")
                with (group/"per-run.csv").open(newline="") as stream:
                    selected=list(csv.DictReader(stream))
                perrun,decisions,by_method=[],{},defaultdict(list)
                for row in selected:
                    folder=OUT/row["candidate"]
                    if file_hash(folder/"model.pt")!=row["checkpoint_sha256"]:
                        raise ValueError("External evaluation used a different checkpoint")
                    w=torch.load(folder/"model.pt",weights_only=True,map_location="cpu")
                    p=(x@w.T).argmax(1)
                    m=row["method"]
                    decisions[f"{row['fold']}/{row['seed']}/{m}"]=p.to(torch.int16)
                    by_method[m].append([100*float((p[y==c]==c).double().mean()) for c in range(n)])
                    perrun.append(dict(seed=row["seed"],fold=row["fold"],method=m,candidate=row["candidate"],
                                       checkpoint_sha256=row["checkpoint_sha256"],correct=int((p==y).sum()),total=len(y),
                                       prediction_sha256=prediction_hash(p)))
                if len(decisions)!=60:
                    raise ValueError("External evaluation requires all sixty audited checkpoints")
                acc={m:np.mean(v,axis=0) for m,v in by_method.items()}
                scores={m:float(v.mean()) for m,v in acc.items()}
                pair=acc["image_audio_text"]-acc["image_text"]
                low,high=bootstrap_classes(pair)
                native={r["method"]:r["local_pct"] for r in original["comparison"]}
                per_class=[dict(imagenet_class=c,category=maps[n][c],**{m:float(v[i]) for m,v in acc.items()})
                           for i,c in enumerate(ids)]
                save_tensor(dest/"decisions.pt",dict(filenames=names,imagenet_classes=ids,y=y,predictions=decisions))
                write_csv(dest/"per-run.csv",perrun,list(perrun[0]))
                write_csv(dest/"per-class.csv",per_class,list(per_class[0]))
                files=("decisions.pt","per-run.csv","per-class.csv")
                result=dict(subset=n,shots=k,profile=profile,cohort_sha256=model_id,input_sha256=input_id,
                            implementation_sha256=file_hash(Path(__file__)),test_images=len(y),checkpoints=60,
                            native_test_pct=native,imagenetv2_pct=scores,third_modality_gain_pp=float(pair.mean()),
                            class_interval_pp=[low,high],files={p:file_hash(dest/p) for p in files})
                save_json(marker,result)
                status(f"ImageNetV2 ESC-{n} {k}-shot {profile}, text pair {scores['image_text']:.2f}%, all three {scores['image_audio_text']:.2f}%")
