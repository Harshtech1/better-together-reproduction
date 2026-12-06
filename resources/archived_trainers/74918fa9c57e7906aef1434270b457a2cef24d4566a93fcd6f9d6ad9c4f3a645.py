"""Reproduce SUN397 full vision fine-tuning with alternating image and text batches (Table 28)."""
import hashlib
import itertools
import json
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .assets import MODELS, model_path
from .batch_ratio import RATIOS, cycle
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import benchmark, load_features, names_and_labels, verify_splits
from .full_finetune import model_for
from .report import write_csv
from .vision import build_lr_scheduler, build_optimizer, class_means
from engine.datasets.utils import DatasetWrapper
from engine.tools.utils import set_random_seed
from engine.transforms.default import build_transform


PAPER = {"uml": (66.44,66.80,66.72,67.60,66.44), "uml_init": (66.58,65.41,66.03,65.86,64.25)}
SEEDS = (1,2,3)


def batches(size, batch_size, seed, start, limit):
    """Shuffle each epoch independently so resuming selects exactly the next minibatch."""
    width = min(size,batch_size)
    per_epoch = size // width
    epoch, offset = divmod(start, per_epoch)
    while start < limit:
        order = torch.randperm(size,generator=torch.Generator().manual_seed(seed + epoch*100003))
        for index in range(offset,per_epoch):
            if start == limit:
                return
            yield order[index*width:(index+1)*width].tolist()
            start += 1
        epoch, offset = epoch+1,0


def update(model, optimizer, scheduler, modality, batch, device):
    optimizer.zero_grad(set_to_none=True)
    if modality == "image":
        logits, _ = model(batch["img"].to(device))
        labels = batch["label"].to(device)
    else:
        _, logits = model(None,batch[0].to(device))
        labels = batch[1].to(device)
    loss = F.cross_entropy(logits,labels)
    loss.backward()
    optimizer.step()
    scheduler.step()
    return float(loss.detach())


def joint_update(model, optimizer, scheduler, images, texts, alpha, device):
    optimizer.zero_grad(set_to_none=True)
    image_logits, text_logits = model(images["img"].to(device), texts[0].to(device))
    loss = F.cross_entropy(image_logits, images["label"].to(device)) + alpha * F.cross_entropy(text_logits, texts[1].to(device))
    loss.backward()
    optimizer.step()
    scheduler.step()
    return float(loss.detach())


@torch.inference_mode()
def predictions(model, loader, device):
    pred, labels = [], []
    model.eval()
    for batch in loader:
        logits, _ = model(batch["img"].to(device))
        pred.append(logits.argmax(1).cpu())
        labels.append(batch["label"].cpu())
    return torch.cat(pred), torch.cat(labels)


def fit(config, images, texts, val, device, dest, *, model_factory=None, initial_head=None, description=None):
    joint = config.get("training") == "joint"
    if description is None:
        description = f"Table 20 {config['dataset']}" if joint else f"Table 28 r={config['ratio']:g}"
    marker, state_path = dest / "validation.json", dest / "progress.pt"
    if marker.is_file():
        result = json.loads(marker.read_text())
        if result["config"]!=config or result["checkpoint_sha256"]!=file_hash(dest / "model.pt"):
            raise ValueError(f"Saved fine-tuning checkpoint differs at {dest}")
        return result
    set_random_seed(config["seed"])
    model = (model_factory or model_for)(config,device)
    if config["method"]=="uml_init":
        with torch.no_grad():
            model.head.weight.copy_(F.normalize(texts.tensors[0] if initial_head is None else initial_head,dim=1))
    opt = build_optimizer(model.parameters(),"adamw",config["lr"],config["wd"])
    steps, batch_size = config["max_steps"],config["batch_size"]
    sched = build_lr_scheduler(opt,"cosine",50,steps,"linear",1e-5)
    counts = {"image":0,"text":0}
    history, best_state = [], None
    best, stale, start, best_step = -1,0,0,0
    if state_path.is_file():
        state = torch.load(state_path,map_location="cpu",weights_only=True)
        if state["config"]!=config:
            raise ValueError(f"Fine-tuning progress settings differ in {dest}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        sched.successor.load_state_dict(state["successor"])
        counts,history,best_state,best,stale,start,best_step = (state[k] for k in
            ("counts","history","best_state","best","stale","completed","best_step"))
        torch.set_rng_state(state["cpu_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state(state["cuda_rng"],device)
        del state
    streams = {}
    for offset,(name,data) in enumerate((("image",images),("text",texts))):
        if data is None:
            continue
        seed = 1000+2*config["seed"]+offset
        sampler = batches(len(data),batch_size,seed,counts[name],steps)
        streams[name] = iter(DataLoader(data,batch_sampler=sampler,num_workers=2 if name=="image" else 0,
                                        generator=torch.Generator().manual_seed(seed)))
    order = (("joint",) if texts is not None else ("image",)) if joint else cycle(config["ratio"])
    for step in range(start,steps):
        if stale >= 10:
            break
        model.train()
        modality = order[step % len(order)]
        if modality == "joint":
            joint_update(model,opt,sched,next(streams["image"]),next(streams["text"]),config["alpha"],device)
            counts["image"] += 1
            counts["text"] += 1
        else:
            update(model,opt,sched,modality,next(streams[modality]),device)
            counts[modality] += 1
        if step%100==0 or (not joint and step==steps-1):
            pred, labels = predictions(model,val,device)
            correct = int((pred==labels).sum())
            if correct>best:
                best,best_step,stale = correct,step+1,0
                best_state = {k:v.detach().to("cpu",copy=True) for k,v in model.state_dict().items()}
            else:
                stale += 1
            history.append(dict(step=step+1,image_updates=counts["image"],text_updates=counts["text"],
                                validation_correct=correct,n_val=len(labels)))
            save_tensor(state_path,dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),
                        scheduler={k:v for k,v in sched.state_dict().items() if k!="successor"},successor=sched.successor.state_dict(),
                        best_state=best_state,best=best,best_step=best_step,stale=stale,completed=step+1,counts=counts,history=history,
                        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None))
            status(f"{description} {config['method']} seed {config['seed']} step {step+1}, "
                   f"validation {100*correct/len(labels):.2f}%")
    save_tensor(dest / "model.pt",best_state)
    write_csv(dest / "validation-trajectory.csv",history,list(history[0]))
    result = dict(config=config,selected=next(h for h in history if h["step"]==best_step),
                  checkpoint_sha256=file_hash(dest / "model.pt"),trajectory_sha256=file_hash(dest / "validation-trajectory.csv"))
    save_json(marker,result)
    state_path.unlink(missing_ok=True)
    return result


def check_updates(inputs, images, texts, device):
    config = dict(inputs,seed=SEEDS[0],method="uml_init")
    set_random_seed(config["seed"])
    model = model_for(config,device).train()
    with torch.no_grad():
        model.head.weight.copy_(F.normalize(texts.tensors[0],dim=1))
    opt = build_optimizer(model.parameters(),"adamw",config["lr"],config["wd"])
    sched = build_lr_scheduler(opt,"cosine",50,config["max_steps"],"linear",1e-5)
    backbone = model.vision_model.patch_embed.proj.weight
    rows = []
    for name,data in (("image",images),("text",texts)):
        before = [p.detach().clone() for p in (backbone,model.head.weight)]
        loss = update(model,opt,sched,name,next(iter(DataLoader(data,batch_size=4))),device)
        movement = [float((w-p.detach()).norm()) for w,p in zip(before,(backbone,model.head.weight))]
        if (movement[0]>0)!=(name=="image") or movement[1]<=0:
            raise ValueError(f"Unexpected Table 28 backbone or shared-head update for {name}: {movement}")
        rows.append(dict(modality=name,loss=loss,patch_weight_change_l2=movement[0],head_weight_change_l2=movement[1]))
    save_json(OUT / "checks/table28-gradient.json",dict(config=config,updates=rows))
    status(f"Table 28 real image and text updates verified on {device}")


def run(ratios,methods,device_name,check_only=False):
    device = resolve_device(device_name)
    bench = benchmark("sun397")
    verify_splits(bench)
    paths = {name:names_and_labels(getattr(bench,name)) for name in ("train","val","test")}
    images = {name:DatasetWrapper(getattr(bench,name),build_transform("crop")) for name in paths}
    caption, meta = load_features("sun397","text")
    if meta["config"]["classes"] != {str(i):v for i,v in bench.lab2cname.items()}:
        raise ValueError("The Table 28 image and caption class IDs differ")
    means = class_means(caption["x"],caption["y"],bench.num_classes)
    text = TensorDataset(means,torch.arange(bench.num_classes))
    base = dict(dataset="sun397",classes=bench.num_classes,text_dim=means.shape[1],text_sha256=meta["sha256"],
                splits_sha256=hashlib.sha256(json.dumps(paths,sort_keys=True).encode()).hexdigest(),
                image_model=MODELS["image"][0],revision=MODELS["image"][1],weights_sha256=file_hash(model_path("image")/"model.safetensors"),
                implementation_sha256=file_hash(Path(__file__)),model_sha256=file_hash(VISION / "engine/models/head.py"),
                batch_size=64,lr=5e-5,wd=0.,max_steps=12800,environment=environment(device))
    if check_only:
        return check_updates(base,images["train"],text,device)
    root = OUT / "finetune-ratio"
    for ratio,method in itertools.product(ratios,methods):
        directory = root / method / f"ratio-{ratio:g}"
        with run_lock(directory):
            rows = []
            for seed in SEEDS:
                config = dict(base,ratio=ratio,method=method,seed=seed)
                candidate = root / "candidates" / fingerprint(config)
                with run_lock(candidate):
                    val = DataLoader(images["val"],batch_size=64,num_workers=2,shuffle=False)
                    fit_result = fit(config,images["train"],text,val,device,candidate)
                    model = model_for(config,device)
                    model.load_state_dict(torch.load(candidate / "model.pt",map_location="cpu",weights_only=True))
                    val_pred, val_y = predictions(model,val,device)
                    if int((val_pred==val_y).sum())!=fit_result["selected"]["validation_correct"]:
                        raise ValueError(f"Table 28 validation replay differs at {candidate}")
                    pred, labels = predictions(model,DataLoader(images["test"],batch_size=64,num_workers=2),device)
                    if labels.tolist()!=[y for _,y in paths["test"]]:
                        raise ValueError("Table 28 test image order differs")
                    correct = int((pred==labels).sum())
                    save_tensor(candidate / "test-predictions.pt",pred)
                    rows.append(dict(seed=seed,method=method,ratio=ratio,candidate=candidate.name,**fit_result["selected"],
                                     correct=correct,n_test=len(pred),test_pct=100*correct/len(pred),
                                     checkpoint_sha256=fit_result["checkpoint_sha256"],trajectory_sha256=fit_result["trajectory_sha256"],
                                     predictions_sha256=hashlib.sha256(pred.numpy().astype("<i8",copy=False).tobytes()).hexdigest()))
                    save_json(candidate / "test.json", rows[-1])
                    write_csv(directory / "per-seed.csv",rows,list(rows[0]))
                    del model
            save_json(directory / "summary.json",dict(method=method,ratio=ratio,seeds=list(SEEDS),protocol=base,
                      local_pct=statistics.mean(r["test_pct"] for r in rows),paper_pct=PAPER[method][RATIOS.index(ratio)],
                      per_seed_sha256=file_hash(directory / "per-seed.csv")))
