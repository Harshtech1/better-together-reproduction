"""Compute the paper's OpenLLaMA embeddings for the released 1,000-class ImageNet CuPL text."""
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from . import llama_stream
from .assets import MODELS, model_path
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import text_examples
from .report import write_csv


DEST=OUT/"imagenet-shifts/dino/text"


def prepare(device_name):
    device=resolve_device(device_name)
    torch.set_num_threads(2)
    split=VISION/"indices/imagenet/shot_1-seed_1.json"
    labels={r["label"]:r["classname"] for r in json.loads(split.read_text())["train"]["data"]}
    prompts,targets,missing=text_examples(SimpleNamespace(lab2cname=labels),"imagenet")
    root=model_path("text")
    model_files=("pytorch_model.bin","config.json","tokenizer.model","tokenizer_config.json")
    spec=dict(model=MODELS["text"],checkpoint={p:file_hash(root/p) for p in model_files},
              implementation=file_hash(Path(llama_stream.__file__)),roster=fingerprint(list(zip(targets,prompts))),
              descriptions=file_hash(VISION/"descriptions/cupl/descriptors_imagenet.json"),original_split=file_hash(split),
              batch_size=16,group_size=384,environment=environment(device))
    if missing or Counter(targets)!=Counter({i:30 for i in range(1000)}):
        raise ValueError("Native ImageNet text requires thirty original captions in each of the 1,000 classes")
    with run_lock(DEST):
        marker=DEST/"summary.json"
        if marker.is_file():
            old=json.loads(marker.read_text())
            if old["identity"]==fingerprint(spec) and all(file_hash(DEST/p)==v for p,v in old["files"].items()):
                return
        chunks=[]
        for start in range(0,len(prompts),spec["group_size"]):
            end=min(start+spec["group_size"],len(prompts))
            folder=DEST/"chunks"/fingerprint(spec)
            pt=folder/f"{start:05d}.pt"
            meta=pt.with_suffix(".json")
            if meta.is_file() and pt.is_file() and json.loads(meta.read_text())["sha256"]==file_hash(pt):
                vector=torch.load(pt,weights_only=True,map_location="cpu")
            else:
                vector=llama_stream.pooled_embeddings(root,prompts[start:end],device,spec["batch_size"])
                if vector.shape!=(end-start,3200) or not torch.isfinite(vector).all():
                    raise ValueError("Unexpected native OpenLLaMA embedding dimensions or values")
                save_tensor(pt,vector)
                save_json(meta,dict(sha256=file_hash(pt),start=start,end=end))
            chunks.append(vector)
            save_json(DEST/"progress.json",dict(identity=fingerprint(spec),completed=end,total=len(prompts)))
            status(f"ImageNet OpenLLaMA: {end:,}/{len(prompts):,} original captions")
        save_tensor(DEST/"features.pt",dict(x=torch.cat(chunks),y=torch.tensor(targets)))
        rows=[dict(label=c,prompt=p) for c,p in zip(targets,prompts,strict=True)]
        write_csv(DEST/"prompts.csv",rows,["label","prompt"])
        save_json(marker,dict(identity=fingerprint(spec),spec=spec,classes=1000,captions=len(prompts),
                              files={p:file_hash(DEST/p) for p in ("prompts.csv","features.pt")}))
