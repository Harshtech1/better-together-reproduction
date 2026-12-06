"""Paired Figure 7 fits with a shared 2,000-update prefix for the two freezing schedules."""
import csv
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import bert_vision, bert_vision_data
from .common import environment, file_hash, resolve_device, run_lock, save_json, save_tensor, status
from .features import build_transform
from .finetune_ratio import batches
from .report import write_csv


WARM_STEPS = 2000
STEPS = 3000
BATCH = 64
LR = 5e-5
REGIMES = ("frozen","unfreeze_after_2000")


def datasets(source):
    folder = bert_vision_data.BASE/source/"inputs"
    marker = folder/"summary.json"
    info = json.loads(marker.read_text())
    if (info["source"]!=source or info["roster_sha256"]!=file_hash(folder/"images.csv")
            or (source=="supplemental" and info["inputs"]["archive_sha256"]!=file_hash(folder/"images.bin"))):
        raise ValueError("Figure 7 source images or their roster changed")
    with (folder/"images.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    transform = build_transform("crop")
    data = {part:bert_vision_data.Images(folder,info,[r for r in rows if r["split"]==part],transform)
            for part in ("train","val","test")}
    if {p:len(v) for p,v in data.items()}!=info["counts"]:
        raise ValueError("Unexpected Figure 7 split size")
    return data,file_hash(marker)


def update(model,optimizer,samples,device,microbatch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for offset in range(0,len(samples),microbatch):
        x,y = zip(*samples[offset:offset+microbatch],strict=True)
        logits = model(torch.stack(x).to(device))
        loss = F.cross_entropy(logits,torch.tensor(y,device=device),reduction="sum")/len(samples)
        loss.backward()
        total += float(loss.detach())
    optimizer.step()
    return total


@torch.inference_mode()
def readout(model,dataset,device,microbatch):
    model.eval()
    rows = []
    for images,labels in DataLoader(dataset,batch_size=microbatch,shuffle=False,num_workers=0):
        preds = model(images.to(device)).argmax(1).cpu()
        for y,p in zip(labels.tolist(),preds.tolist(),strict=True):
            item = dataset.rows[len(rows)]
            if y!=int(item["label"]):
                raise ValueError("Figure 7 evaluation order changed")
            rows.append(dict(id=item["id"],label=y,prediction=p))
    return rows


def check(source,initializations,device_name,microbatch=2):
    """Check the real 24-layer encoder and image optimizer before a long fit, using training images only."""
    device = resolve_device(device_name)
    data,source_sha = datasets(source)
    train = data["train"]
    indices = next(batches(len(train),2,1003,0,1))
    samples = [train[i] for i in indices]
    evidence = []
    for initialization in initializations:
        model,hashes = bert_vision.make(initialization,1,device)
        with torch.inference_mode():
            parity = bert_vision.verify_forward(model,torch.stack([s[0] for s in samples]).to(device))
        image_sha = bert_vision.tensor_digest(model.image_state())
        probe_parameters = {n:p.detach().view(-1)[:8].clone() for n,p in model.encoder.named_parameters()}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.,foreach=False)
        torch.manual_seed(1003)
        loss = update(model,optimizer,samples,device,microbatch)
        if (image_sha==bert_vision.tensor_digest(model.image_state()) or
                any(p.requires_grad or p.grad is not None or not torch.equal(p.detach().view(-1)[:8],probe_parameters[n])
                    for n,p in model.encoder.named_parameters())):
            raise ValueError("The image adapter or BERT freezing control did not behave as specified")
        example = model.patch.weight.grad
        if not bool(torch.isfinite(example).all()) or float(example.norm())<=0:
            raise ValueError("No finite image-patch gradient through the frozen language stack")
        result = dict(source=source_sha,initialization=initialization,model_files=hashes,paired_image_start=image_sha,
                      encoder_tensors=len(probe_parameters),encoder_parameters=sum(p.numel() for p in model.encoder.parameters()),
                      image_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),initial_loss=loss,
                      patch_gradient_norm=float(example.norm()),samples=[train.rows[i]["id"] for i in indices],
                      inputs=[train.rows[i]["sha256"] for i in indices],implementation=file_hash(Path(bert_vision.__file__)),
                      diagnostic_sha256=file_hash(Path(__file__)),runtime=environment(device),**parity)
        folder = bert_vision_data.BASE/source/"checks"/initialization
        save_json(folder/"summary.json",result)
        evidence.append(result)
        status(f"Figure 7 {initialization}: {len(probe_parameters)} frozen tensors, patch gradient {result['patch_gradient_norm']:.5g}")
        del model,optimizer,probe_parameters,example
    if len({r["paired_image_start"] for r in evidence})!=1:
        raise ValueError("Scratch and pretrained BERT must begin with identical image-side weights")


def state_dict(model,train_encoder):
    state = {"image":model.image_state()}
    if train_encoder:
        state["encoder"] = model.encoder.state_dict()
    return state


def train(initialization,seed,regime,limit,source,source_sha,train_data,device,microbatch):
    base = bert_vision_data.BASE/source/"runs"/initialization/f"seed-{seed}"
    folder = base/regime
    prefix = base/"step-2000.pt"
    marker = folder/"fit.json"
    with run_lock(folder):
        model, hashes = bert_vision.make(initialization,seed,device)
        identity = dict(source=source,source_sha256=source_sha,initialization=initialization,seed=seed,
                        model_files=hashes,implementation=file_hash(Path(bert_vision.__file__)),
                        trainer=file_hash(Path(__file__)),data_loader=file_hash(Path(bert_vision_data.__file__)),
                        runtime=environment(device),batch=BATCH,microbatch=microbatch,steps=STEPS,
                        unfreeze_step=WARM_STEPS,peak_lr=LR,weight_decay=0.,image_start=bert_vision.tensor_digest(model.image_state()))
        if marker.is_file():
            fit = json.loads(marker.read_text())
            if fit["identity"]!=identity or file_hash(folder/"model.pt")!=fit["checkpoint_sha256"]:
                raise ValueError("Figure 7 finished model identity changed")
            if limit==STEPS or prefix.is_file():
                return
        progress = folder/"progress.pt"
        resumed = progress if progress.is_file() else prefix if prefix.is_file() else None
        if regime!="frozen" and resumed is None:
            raise ValueError("Staged training requires the matching frozen 2,000-step prefix")
        state = torch.load(resumed,map_location="cpu",mmap=True,weights_only=True) if resumed else {}
        if state and (state["identity"]!=identity or (resumed==progress and state["regime"]!=regime)
                      or (resumed==prefix and (state["regime"]!="frozen" or state["step"]!=WARM_STEPS))):
            raise ValueError("Incompatible Figure 7 training state")
        start = state.get("step",0)
        if limit<=start and limit==WARM_STEPS and prefix.is_file():
            return
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.,foreach=False)
        entered = "encoder" in state.get("model",{})
        if entered:
            model.encoder.requires_grad_(True)
            optimizer.add_param_group({"params":list(model.encoder.parameters())})
        torch.manual_seed(1000+seed)
        if state:
            model.restore(state["model"])
            optimizer.load_state_dict(state["opt"])
            torch.set_rng_state(state["cpu_rng"])
            if device.type=="cuda":
                torch.cuda.set_rng_state(state["cuda_rng"],device)
        losses = list(state.get("losses",[]))
        del state
        stream = batches(len(train_data),BATCH,1000+2*seed,start,limit)
        for step in range(start+1,limit+1):
            if regime!="frozen" and step==WARM_STEPS+1:
                model.encoder.requires_grad_(True)
                optimizer.add_param_group({"params":list(model.encoder.parameters())})
                entered = True
            rate = LR*min(step/50,1.)*(1+math.cos(math.pi*max(step-50,0)/(STEPS-50)))/2
            for group in optimizer.param_groups:
                group["lr"] = rate
            samples = [train_data[i] for i in next(stream)]
            loss = update(model,optimizer,samples,device,microbatch)
            if not math.isfinite(loss):
                raise ValueError("Non-finite Figure 7 training loss")
            if step==1 or step%100==0:
                losses.append(dict(step=step,loss=loss,lr=rate,encoder_trainable=entered))
                status(f"Figure 7 {initialization} {regime} seed {seed}, step {step}, loss {loss:.4f}")
            if step==1 or step%250==0 or step==limit:
                saved = dict(identity=identity,regime=regime,step=step,model=state_dict(model,entered),
                             opt=optimizer.state_dict(),losses=losses,cpu_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None)
                if step==WARM_STEPS and regime=="frozen":
                    save_tensor(prefix,saved)
                if step<STEPS:
                    save_tensor(progress,saved)
                del saved
        if limit==STEPS:
            if (regime!="frozen")!=entered:
                raise ValueError("The two Figure 7 schedules must have different trainable transformer states")
            save_tensor(folder/"model.pt",state_dict(model,entered))
            write_csv(folder/"training.csv",losses,list(losses[0]))
            save_json(marker,dict(identity=identity,regime=regime,step=limit,checkpoint_sha256=file_hash(folder/"model.pt"),
                                  prefix_sha256=file_hash(prefix),training_sha256=file_hash(folder/"training.csv")))
            progress.unlink(missing_ok=True)


def run(source,initializations,regimes,seeds,device_name,microbatch):
    device = resolve_device(device_name)
    data,source_sha = datasets(source)
    for seed in seeds:
        for initialization in initializations:
            for regime in regimes:
                folder = bert_vision_data.BASE/source/"runs"/initialization/f"seed-{seed}"/regime
                if regime!="frozen" and not (folder.parent/"step-2000.pt").is_file():
                    train(initialization,seed,"frozen",WARM_STEPS,source,source_sha,data["train"],device,microbatch)
                train(initialization,seed,regime,STEPS,source,source_sha,data["train"],device,microbatch)
                with run_lock(folder):
                    fit = json.loads((folder/"fit.json").read_text())
                    summary = folder/"summary.json"
                    if summary.is_file():
                        old=json.loads(summary.read_text())
                        if old["fit_sha256"]==file_hash(folder/"fit.json") and all(file_hash(folder/p)==h for p,h in old["files"].items()):
                            continue
                    model, _ = bert_vision.make(initialization,seed,device)
                    model.restore(torch.load(folder/"model.pt",weights_only=True,mmap=True,map_location="cpu"))
                    result,files = {},{}
                    for part in ("val","test"):
                        rows = readout(model,data[part],device,microbatch)
                        write_csv(folder/f"{part}.csv",rows,list(rows[0]))
                        score=sum(r["label"]==r["prediction"] for r in rows)
                        result[part]=dict(images=len(rows),correct=score,pct=100*score/len(rows))
                        files[f"{part}.csv"]=file_hash(folder/f"{part}.csv")
                    save_json(summary,dict(fit_sha256=file_hash(folder/"fit.json"),identity=fit["identity"],regime=regime,
                                           files=files,results=result))
                    status(f"Figure 7 {source} {initialization} {regime} seed {seed}, held-out {result['test']['pct']:.2f}%")
                    del model
