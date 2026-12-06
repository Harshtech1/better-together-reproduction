"""Fit DINOv2-S/14 and OpenLLaMA-3B probes on source validation and transfer the saved heads."""
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import imagenet_llama, shift_features, shift_support, vision
from .audio_prototypes import prediction_hash
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .report import write_csv
from .shift_evaluation import paired_gain


METHODS=("unimodal","uml","uml_init")
DOMAINS=("imagenetv2","imagenet_a","imagenet_r","imagenet_sketch")


def fit(source, shots, profile, methods, device_name):
    source=Path(source)
    device=resolve_device(device_name)
    torch.set_num_threads(2)
    inp=json.loads((source/"summary.json").read_text())
    if any(file_hash(source/p)!=h for p,h in inp["files"].items()):
        raise ValueError("The source photo manifest differs from its verified support")
    images=torch.load(source/"features.pt",map_location="cpu",mmap=True,weights_only=True)
    splits=json.loads((source/"splits.json").read_text())
    indices={key:i for i,key in enumerate(images["keys"])}
    text,text_sha=None,None
    if any(m!="unimodal" for m in methods):
        folder=imagenet_llama.DEST
        tx=json.loads((folder/"summary.json").read_text())
        if tx["captions"]!=30000 or tx["classes"]!=1000 or any(file_hash(folder/p)!=h for p,h in tx["files"].items()):
            raise ValueError("The original CuPL and OpenLLaMA inputs changed")
        text=torch.load(folder/"features.pt",map_location="cpu",mmap=True,weights_only=True)
        text_sha=tx["files"]["features.pt"]
    for k,method in itertools.product(shots,methods):
        out=source/"fits"/profile/f"{k}shot"/method
        identity=dict(support=file_hash(source/"summary.json"),text=text_sha if method!="unimodal" else None,
                      implementation=file_hash(Path(__file__)),trainer=file_hash(Path(vision.__file__)),
                      shots=k,method=method,profile=profile,environment=environment(device))
        with run_lock(out):
            marker=out/"summary.json"
            if marker.is_file():
                old=json.loads(marker.read_text())
                if (old["identity"]==identity and all(file_hash(out/p)==h for p,h in old["files"].items())
                        and all(file_hash(OUT/r["candidate"]/"model.pt")==r["checkpoint_sha256"] for r in old["winners"])):
                    continue
            winners,all_settings=[],[]
            for seed in (1,2,3):
                parts={}
                for part in ("train","val"):
                    ids=[indices[n] for n in splits[f"{k}/{seed}/{part}"]]
                    parts[part]={"x":images["x"][ids],"y":images["y"][ids]}
                base=dict(dataset="imagenet",shots=k,seed=seed,method=method,max_steps=12800,classes=1000,
                          image_dim=384,text_dim=0 if method=="unimodal" else 3200,source=inp["spec"]["source"],
                          image_sha256=inp["files"]["features.pt"],text_sha256=identity["text"],
                          split_sha256=fingerprint([splits[f"{k}/{seed}/{part}"] for part in ("train","val")]),
                          implementation=identity["trainer"],environment=identity["environment"])
                options=[]
                for lr,wd,batch,scale,alpha,text_shots in vision.hyperparams(profile,method!="unimodal"):
                    cfg=dict(base,lr=lr,wd=wd,batch_size=batch,learn_scale=scale,alpha=alpha,text_shots=text_shots)
                    folder=source/"candidates"/fingerprint(cfg)
                    result=vision.fit(cfg,parts["train"],parts["val"],text if method!="unimodal" else None,device,folder)
                    if cfg!=result["config"]:
                        raise ValueError("Cached DINO training configuration changed")
                    options.append((result,folder))
                winner,folder=max(options,key=lambda item:item[0]["validation_pct"])
                model=vision.make_probe(winner["config"],device)
                model.load_state_dict(torch.load(folder/"model.pt",map_location=device,weights_only=True))
                pred,val=vision.classify(model,parts["val"],device)
                if abs(val-winner["validation_pct"])>1e-9:
                    raise ValueError("A selected DINOv2 probe failed source-validation replay")
                winners.append(dict(seed=seed,method=method,validation_pct=val,validation_images=len(pred),
                                    train_images=len(parts["train"]["y"]),validation_predictions_sha256=prediction_hash(pred),
                                    checkpoint_sha256=file_hash(folder/"model.pt"),selected_step=winner["selected_step"],
                                    candidate=folder.relative_to(OUT).as_posix()))
                all_settings.extend(dict(seed=seed,method=method,candidate=path.name,validation_pct=v["validation_pct"],
                                         selected=path==folder,validation_sha256=file_hash(path/"validation.json")) for v,path in options)
                status(f"DINOv2 {source.name} {k}-shot {method}, seed {seed} source validation {val:.2f}%")
            write_csv(out/"per-run.csv",winners,list(winners[0]))
            write_csv(out/"candidates.csv",all_settings,list(all_settings[0]))
            save_json(marker,dict(identity=identity,winners=winners,candidates=len(all_settings),
                                  files={p:file_hash(out/p) for p in ("per-run.csv","candidates.csv")}))


@torch.inference_mode()
def classify(model, data, classes, device):
    # The deployed probe uses two float32 layers for UML. The independent float64
    # implementation composes their matrices before touching the test vectors.
    w=model.head.weight.cpu().double().numpy()
    if isinstance(model.project,torch.nn.Linear):
        w=w @ model.project.weight.cpu().double().numpy()
    w=w*model.img_scale.item()
    model.to(device)
    outputs={"domain":[],"all1000":[]}
    ties=dict.fromkeys(outputs,0)
    for batch in data.split(256):
        deployed=model(batch.to(device)).cpu().numpy()
        exact=batch.numpy().astype(np.float64) @ w.T
        for mode,allowed in (("domain",classes),("all1000",np.arange(1000))):
            scores=exact[:,allowed]
            p,base=scores.argmax(1),deployed[:,allowed].argmax(1)
            gap=scores.max(1)-scores[np.arange(len(scores)),base]
            tolerance=3e-5*np.maximum(1,np.max(np.abs(scores),axis=1))
            if np.any(gap>tolerance):
                raise ValueError("Independent DINOv2 classifier replay changed a substantive test decision")
            ties[mode]+=int(np.sum(p!=base))
            outputs[mode].append(allowed[p])
    return {mode:torch.from_numpy(np.concatenate(parts)).short() for mode,parts in outputs.items()},ties


def evaluate(source, domain, shots, profile, device_name):
    device=resolve_device(device_name)
    source=Path(source)
    images=shift_features.DEST/"features"/domain/"dinov2_small"
    meta=json.loads((images/"summary.json").read_text())
    if meta["spec"]["encoder"]!="dinov2_small" or any(file_hash(images/p)!=h for p,h in meta["files"].items()):
        raise ValueError("The held-out DINOv2 features differ from their image archive")
    data=torch.load(images/"features.pt",map_location="cpu",weights_only=True,mmap=True)
    y=data["y"].numpy()
    classes=np.unique(y)
    for k in shots:
        loc=source/"fits"/profile/f"{k}shot"
        training={arm:loc/arm/"summary.json" for arm in METHODS if (loc/arm/"summary.json").is_file()}
        if "unimodal" not in training:
            continue
        out=source/"transfer"/domain/profile/f"{k}shot"
        identity=dict(features=file_hash(images/"summary.json"),fits={m:file_hash(p) for m,p in training.items()},
                      runner=file_hash(Path(__file__)),device=str(device))
        with run_lock(out):
            marker=out/"summary.json"
            if marker.is_file():
                old=json.loads(marker.read_text())
                if old["identity"]==identity and all(file_hash(out/p)==h for p,h in old["files"].items()):
                    continue
            pred,decisions,runs={}, {}, []
            for arm,fit_file in training.items():
                train_meta=json.loads(fit_file.read_text())
                if train_meta["identity"]["support"]!=file_hash(source/"summary.json"):
                    raise ValueError("A classifier was selected using a different source roster")
                for r in train_meta["winners"]:
                    folder=OUT/r["candidate"]
                    if file_hash(folder/"model.pt")!=r["checkpoint_sha256"]:
                        raise ValueError("The frozen classifier differs from the validation winner")
                    cfg=json.loads((folder/"validation.json").read_text())["config"]
                    model=vision.make_probe(cfg,device)
                    model.load_state_dict(torch.load(folder/"model.pt",weights_only=True,map_location=device))
                    outputs,ties=classify(model,data["x"],classes,device)
                    for mode,p in outputs.items():
                        decisions[f"{r['seed']}/{arm}/{mode}"]=p
                        pred.setdefault((arm,mode),[]).append(p.numpy())
                        hits=p.numpy()==y
                        runs.append(dict(**r,domain=domain,label_space=mode,correct=int(hits.sum()),images=len(y),
                                         accuracy_pct=float(100*hits.mean()),prediction_sha256=prediction_hash(p),float32_ties=ties[mode]))
            comparison=[]
            for (arm,mode),v in pred.items():
                scores=100*(np.stack(v)==y).mean(1)
                comparison.append(dict(method=arm,label_space=mode,mean_pct=float(scores.mean()),seed_min_pct=float(scores.min()),
                                       seed_max_pct=float(scores.max()),**paired_gain(y,np.stack(pred["unimodal",mode]),np.stack(v))))
            save_tensor(out/"decisions.pt",dict(y=data["y"],classes=classes.tolist(),predictions=decisions))
            write_csv(out/"per-run.csv",runs,list(runs[0]))
            write_csv(out/"comparison.csv",comparison,list(comparison[0]))
            save_json(marker,dict(identity=identity,domain=domain,shots=k,profile=profile,source=source.relative_to(OUT).as_posix(),
                                  images=len(y),comparison=comparison,files={p:file_hash(out/p) for p in ("per-run.csv","comparison.csv","decisions.pt")}))
            status(f"DINOv2 {domain} {k}-shot " + ", ".join(f"{r['method']} {r['mean_pct']:.2f}%" for r in comparison if r["label_space"]=="domain"))


def study():
    from .report import report
    torch.set_num_threads(2)
    support=shift_support.DEST/"supplemental"
    done=set()

    def score_ready():
        if not (support/"summary.json").is_file():
            return
        methods=METHODS if (imagenet_llama.DEST/"summary.json").is_file() else ("unimodal",)
        fit(support,[1],"pilot",methods,"cuda")
        for domain in DOMAINS:
            key=(domain,methods)
            if key not in done and (shift_features.DEST/"features"/domain/"dinov2_small"/"summary.json").is_file():
                evaluate(support,domain,[1],"pilot","cpu")
                report()
                done.add(key)

    for domain in DOMAINS:
        shift_features.extract(domain,"dinov2_small","cuda")
        score_ready()
    while len([key for key in done if key[1]==METHODS])<len(DOMAINS):
        score_ready()
        if len([key for key in done if key[1]==METHODS])<len(DOMAINS):
            time.sleep(45)
