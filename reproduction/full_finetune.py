"""Table 2 full-data vision fine-tuning with the frozen OpenLLaMA feature cache."""
import itertools
import json
import time
from pathlib import Path

import torch
from timm import create_model
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .assets import MODELS, model_path
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import benchmark, load_features, names_and_labels, verify_splits
from .vision import class_means
from engine.datasets.utils import DatasetWrapper, TextTensorDataset
from engine.models.head import UML
from engine.optimizer.optim import build_optimizer
from engine.optimizer.scheduler import build_lr_scheduler
from engine.tools.utils import set_random_seed
from engine.transforms.default import build_transform
from finetune import train, validate


ORIGINAL_GRID_RUNNER = "b0f57d505f285dc67602415b1b733b0749c812fade27a56c0efbb331bc42be99"


def candidate_directory(config):
    # The original runner used the README's 0.3 endpoint. Its individual fits use the same optimizer and data.
    root = OUT/"full_finetune"
    previous = dict(config,implementation=ORIGINAL_GRID_RUNNER)
    folder = root/fingerprint(previous)
    marker = folder/"validation.json"
    if marker.is_file() and (folder/"model.pt").is_file():
        if json.loads(marker.read_text())["config"]!=previous:
            raise ValueError(f"Original fine-tuning candidate settings changed at {marker}")
        return previous,folder
    return config,root/fingerprint(config)


def model_for(config, device):
    name=MODELS["image"][0].split("/")[1]
    backbone=create_model(name, pretrained=True, img_size=224,
                          pretrained_cfg_overlay={"file":str(model_path("image")/"model.safetensors")})
    return UML(name, config["text_dim"], config["classes"], vision_backbone=backbone).to(device)


def run(dataset,seeds,methods,profile,device_name,max_steps):
    from .clip_finetune import settings
    device=resolve_device(device_name)
    bench=benchmark(dataset)
    verify_splits(bench)
    splits={p:DatasetWrapper(getattr(bench,p),build_transform("crop")) for p in ("train","val","test")}
    data_id=fingerprint([names_and_labels(getattr(bench,p)) for p in splits])
    text,meta=(None,{})
    if any(m!="unimodal" for m in methods):
        text,meta=load_features(dataset,"text")
    val_loader=DataLoader(splits["val"],64,shuffle=False,num_workers=4)
    records=[]
    for seed,method in itertools.product(seeds,methods):
        aux=method!="unimodal"
        grid=settings(method,profile)
        candidates=[]
        for alpha,textshots in grid:
            config=dict(dataset=dataset,seed=seed,method=method,text_dim=text["x"].shape[1] if aux else 0,
                        classes=bench.num_classes,alpha=alpha,text_shots=textshots,max_steps=max_steps,
                        batch_size=64,lr=5e-5,wd=0.0,learn_scale=False,vision_revision=MODELS["image"][1],
                        split_id=data_id,text_sha256=meta.get("sha256") if aux else None,
                        implementation=file_hash(Path(__file__)),environment=environment(device))
            config,dest=candidate_directory(config)
            with run_lock(dest):
                vfile=dest/"validation.json"
                if not (vfile.exists() and (dest/"model.pt").exists()):
                    t=time.perf_counter()
                    set_random_seed(seed)
                    model=model_for(config,device)
                    images=DataLoader(splits["train"],64,shuffle=True,drop_last=True,num_workers=4,
                                      generator=torch.Generator().manual_seed(1000+2*seed))
                    texts=None
                    if aux:
                        ds=TextTensorDataset(text["x"],text["y"],torch.zeros_like(text["y"]),
                                             n_shots=15 if textshots=="15" else None)
                        if method=="uml_init":
                            with torch.no_grad():
                                mu=class_means(ds.input_tensor,ds.label_tensor,bench.num_classes)
                                model.head.weight.copy_(F.normalize(mu,dim=1))
                        if textshots=="average":
                            ds=TextTensorDataset(ds.input_tensor,ds.label_tensor,ds.eot_indices,n_shots="average")
                        texts=DataLoader(ds,64,shuffle=True,drop_last=len(ds)>=64,
                                         generator=torch.Generator().manual_seed(1001+2*seed))
                    opt=build_optimizer(model.parameters(),"adamw",5e-5,0.0)
                    sched=build_lr_scheduler(opt,"cosine",50,max_steps,"linear",1e-5)
                    selected=train(model,images,texts,val_loader,None,opt,sched,device=device,max_iters=max_steps,
                                   alpha=alpha,eval_freq=100,patience=10)
                    save_tensor(dest/"model.pt",{k:v.cpu() for k,v in selected["model"].items()})
                    save_json(vfile,dict(config=config,validation_pct=100*selected["val_acc"],
                                         selected_step=selected["iter"]+1,seconds=time.perf_counter()-t))
                    del model,selected,opt,sched
                candidates.append((json.loads(vfile.read_text()),dest))
        best,dest=max(candidates,key=lambda pair:pair[0]["validation_pct"])
        with run_lock(dest):
            tfile=dest/"test.json"
            if not tfile.exists():
                model=model_for(best["config"],device)
                model.load_state_dict(torch.load(dest/"model.pt",map_location="cpu",weights_only=True))
                test_loader=DataLoader(splits["test"],64,shuffle=False,num_workers=4)
                _,acc=validate(model,test_loader,device)
                n=len(splits["test"])
                save_json(tfile,dict(test_pct=100*acc,correct=round(n*acc),n_test=n))
                del model
            records.append(dict(**best,**json.loads(tfile.read_text()),method=method,seed=seed))
    run_id=f"{dataset}-finetune-{profile}-{max_steps}-{'_'.join(methods)}-{'_'.join(map(str,seeds))}"
    directory="reports" if max_steps==12800 else "checks"
    save_json(OUT/directory/f"{run_id}.json",dict(experiment=dataset,regime="full fine-tuning",profile=profile,
              records=records,target="image top-1 accuracy (%)",max_steps=max_steps))
    status(f"Saved {run_id}")
