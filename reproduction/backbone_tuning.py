"""Full raw-image fine-tuning for the three additional DINO backbones in Tables 6, 7 and 9."""
import csv
import json
import os
from pathlib import Path

import torch
from timm import create_model
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import backbone_features, finetune_ratio as training
from .audio_prototypes import prediction_hash
from .backbone_tune_reference import TABLES
from .clip_finetune import captions, settings
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import benchmark, load_features, names_and_labels, verify_splits
from .report import write_csv
from .vision import build_lr_scheduler, build_optimizer
from engine.datasets.utils import DatasetWrapper
from engine.models.head import UML
from engine.tools.utils import set_random_seed
from engine.transforms.default import build_transform


BACKBONES = ("dino_b16","dino_b8","dinov2_b14")
REFERENCE = Path(__file__).with_name("backbone_tune_reference.csv")


def model_for(config, device):
    repo = config["image_model"].split("/")[1]
    backbone = create_model(repo, pretrained=True, img_size=224,
                            pretrained_cfg_overlay={"file":str(backbone_features.weights(config["encoder"]))})
    backbone.set_grad_checkpointing(True)
    return UML(repo,config["text_dim"],config["classes"],vision_backbone=backbone).to(device)


def check_updates(config, dataset, text, device):
    set_random_seed(1)
    batch = next(iter(DataLoader(dataset,batch_size=4)))
    caption_data, means = captions(text,"average",1,config["classes"])
    tx,ty = next(iter(DataLoader(caption_data,batch_size=4)))
    x,y = batch["img"].to(device),batch["label"].to(device)
    tx,ty = tx.to(device),ty.to(device)
    model = model_for(config,device).train()
    with torch.no_grad():
        model.head.weight.copy_(F.normalize(means,dim=1))
    params = {"first_patch":model.vision_model.patch_embed.proj.weight, "last_attention":model.vision_model.blocks[-1].attn.proj.weight,
              "image_projection":model.img_proj.weight, "shared_head":model.head.weight}
    before = {k:p.detach().clone() for k,p in params.items()}
    opt = build_optimizer(model.parameters(),"adamw",config["lr"],config["wd"])
    sched = build_lr_scheduler(opt,"cosine",50,config["max_steps"],"linear",1e-5)
    def gradients(checkpointing):
        opt.zero_grad(set_to_none=True)
        model.vision_model.set_grad_checkpointing(checkpointing)
        image_logits,text_logits = model(x,tx)
        loss = F.cross_entropy(image_logits,y) + F.cross_entropy(text_logits,ty)
        loss.backward()
        return loss.detach(), {k:p.grad.detach().clone() for k,p in params.items()}
    first, direct = gradients(False)
    second, recomputed = gradients(True)
    torch.testing.assert_close(first,second,atol=1e-6,rtol=1e-6)
    errors, relative_errors = {}, {}
    for name,g in direct.items():
        torch.testing.assert_close(g,recomputed[name],atol=2e-6,rtol=1e-5)
        errors[name] = float((g-recomputed[name]).abs().max())
        relative_errors[name] = float((g-recomputed[name]).norm()/g.norm())
    opt.step()
    sched.step()
    movement = {k:float((p.detach()-before[k]).norm()) for k,p in params.items()}
    if not all(v>0 for v in movement.values()):
        raise ValueError("A full fine-tuning image or head parameter failed to update")
    dest = OUT/"checks/backbone-tuning"/config["encoder"]/config["dataset"]
    save_json(dest/"gradient.json",dict(config=config,loss=float(second),gradient_max_error=errors,
                                       gradient_relative_l2_error=relative_errors,parameter_l2_change=movement,
                                       deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),images=4,captions=4))
    status(f"{config['encoder']} {config['dataset']} matched native full gradients and updated all four measured parameter groups")


def score(folder, fit, images, entries, val, device):
    cfg = fit["config"]
    model = model_for(cfg,device)
    if file_hash(folder/"model.pt")!=fit["checkpoint_sha256"]:
        raise ValueError(f"Selected image encoder weights changed at {folder}")
    model.load_state_dict(torch.load(folder/"model.pt",map_location="cpu",weights_only=True))
    pv,yv = training.predictions(model,val,device)
    if yv.tolist()!=[y for _,y in entries["val"]] or int((pv==yv).sum())!=fit["selected"]["validation_correct"]:
        raise ValueError(f"Full-tuning validation predictions changed at {folder}")
    pred,labels = training.predictions(model,DataLoader(images["test"],batch_size=64,num_workers=2),device)
    if labels.tolist()!=[y for _,y in entries["test"]]:
        raise ValueError(f"Incorrect raw test image roster at {folder}")
    saved = folder/"test-predictions.pt"
    if saved.is_file() and not torch.equal(torch.load(saved,weights_only=True,map_location="cpu"),pred):
        raise ValueError(f"Original held-out predictions changed at {folder}")
    save_tensor(saved,pred)
    correct = int((pred==labels).sum())
    return dict(seed=cfg["seed"],method=cfg["method"],candidate=folder.name,alpha=cfg["alpha"],text_shots=cfg["text_shots"],
                **fit["selected"],correct=correct,n_test=len(pred),test_pct=100*correct/len(pred),
                checkpoint_sha256=fit["checkpoint_sha256"],trajectory_sha256=fit["trajectory_sha256"],
                predictions_sha256=prediction_hash(pred))


def run(dataset, backbones, methods, profile, device_name, check_only=False):
    if check_only:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        torch.use_deterministic_algorithms(True)
    device = resolve_device(device_name)
    bench = benchmark(dataset)
    verify_splits(bench)
    entries = {k:names_and_labels(getattr(bench,k)) for k in ("train","val","test")}
    images = {k:DatasetWrapper(getattr(bench,k),build_transform("crop")) for k in entries}
    text, meta = load_features(dataset,"text")
    if meta["config"]["classes"]!={str(k):v for k,v in bench.lab2cname.items()}:
        raise ValueError("Fine-tuning image classes and frozen caption classes differ")
    val = DataLoader(images["val"],batch_size=64,num_workers=2)
    for encoder in backbones:
        repo, revision, weight_hash = backbone_features.MODELS[encoder]
        table, = [n for n,e in TABLES.items() if e==encoder]
        base = dict(dataset=dataset,encoder=encoder,image_model=repo,image_revision=revision,image_sha256=weight_hash,
                    text_sha256=meta["sha256"],classes=bench.num_classes,splits_id=fingerprint(entries),training="joint",
                    batch_size=64,lr=5e-5,wd=0.,max_steps=12800,environment=environment(device),
                    trainer_sha256=file_hash(Path(training.__file__)),model_sha256=file_hash(VISION/"engine/models/head.py"),
                    driver_sha256=file_hash(Path(__file__)),reference_sha256=file_hash(REFERENCE))
        if check_only:
            check_updates(dict(base,text_dim=text["x"].shape[1]),images["train"],text,device)
            continue
        for method in methods:
            dest = OUT/"backbone-tuning"/profile/encoder/dataset/method
            with run_lock(dest):
                rows, grid = [], []
                for seed in (1,2,3):
                    candidates = []
                    for alpha,shots in settings(method,profile):
                        cfg = dict(base,method=method,seed=seed,alpha=alpha,text_shots=shots,
                                   text_dim=0 if method=="unimodal" else text["x"].shape[1])
                        folder = OUT/"backbone-tuning/candidates"/fingerprint(cfg)
                        data,means = captions(text,shots,seed,bench.num_classes)
                        with run_lock(folder):
                            fit = training.fit(cfg,images["train"],data,val,device,folder,model_factory=model_for,
                                               initial_head=means,description=f"Table {table} {encoder} {dataset}")
                        candidates.append((fit,folder))
                    winner,folder = max(candidates,key=lambda c:c[0]["selected"]["validation_correct"])
                    for fit,directory in candidates:
                        grid.append(dict(seed=seed,candidate=directory.name,alpha=fit["config"]["alpha"],text_shots=fit["config"]["text_shots"],
                                         correct=fit["selected"]["validation_correct"],n_val=fit["selected"]["n_val"],
                                         selected=folder==directory,checkpoint_sha256=fit["checkpoint_sha256"]))
                    with run_lock(folder):
                        rows.append(score(folder,winner,images,entries,val,device))
                    write_csv(dest/"per-seed.csv",rows,list(rows[0]))
                    write_csv(dest/"validation.csv",grid,list(grid[0]))
                with REFERENCE.open(newline="") as stream:
                    ref, = [r for r in csv.DictReader(stream) if (r["backbone"],r["method"])==(encoder,method)]
                save_json(dest/"summary.json",dict(protocol=base,method=method,profile=profile,seeds=[1,2,3],candidates=len(grid),
                          paper_table=int(ref["table"]),paper_pct=float(ref[dataset]),local_pct=sum(r["test_pct"] for r in rows)/3,
                          evidence_sha256={k:file_hash(dest/k) for k in ("per-seed.csv","validation.csv")}))
