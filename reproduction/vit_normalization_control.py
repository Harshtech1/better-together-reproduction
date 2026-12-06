"""Quantify the public feature archive's unit-norm convention on the native Oxford Pets data."""
import csv
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F

from . import aligned, vision
from .audio_prototypes import prediction_hash
from .clip_fewshot_audit import feature_inputs, output_folder
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .report import write_csv
from .table1_pairs import paired_interval


DEST = OUT / "imagenet-vitb16/oxford-normalization"
SOURCE = OUT / "aligned/clip_vit_b16/oxford_pets/1shot-pilot-1_2_3"


def run(device_name):
    device = resolve_device(device_name)
    audit = output_folder("oxford_pets", "clip_vit_b16", 1, "pilot", "original")
    source = json.loads((SOURCE / "summary.json").read_text())
    check = json.loads((audit / "summary.json").read_text())
    if check["source_sha256"] != file_hash(SOURCE / "summary.json") or check["checkpoints"] != 9:
        raise ValueError("The raw-feature Oxford control requires nine independently replayed original heads")
    data, _ = feature_inputs("oxford_pets", "clip_vit_b16", source)
    with (audit / "per-checkpoint.csv").open(newline="") as stream:
        original = {(int(r["seed"]), r["method"]):r for r in csv.DictReader(stream)}
    with run_lock(DEST):
        design = dict(source_sha256=file_hash(audit / "summary.json"), raw_results_known=True,
                      methods=list(aligned.METHODS), seeds=[1,2,3], profile="pilot", shots=1, dataset="oxford_pets",
                      change="Unit-normalize each original visual and caption embedding before training, validation and test.",
                      comparison="Train raw and normalized heads with all other settings identical. Replay the original raw weights.",
                      uncertainty="Paired bootstrap of the 3,669 test photographs with all three seed decisions together.")
        register = DEST / "design.json"
        if register.is_file():
            saved = json.loads(register.read_text())
            if any(saved[key] != value for key,value in design.items()):
                raise ValueError("The Oxford normalization design changed")
        else:
            save_json(register,dict(design,utc=datetime.now(timezone.utc).isoformat()))
        normalized = {p:dict(v,x=F.normalize(v["x"].float())) for p,v in data.items()}
        runs, decisions = [], {}
        for seed, method in itertools.product((1,2,3), aligned.METHODS):
            ref = original[seed,method]
            orig = OUT / "aligned/candidates" / ref["candidate"]
            config = json.loads((orig / "validation.json").read_text())["config"]
            weights = torch.load(orig / "model.pt", map_location="cpu", weights_only=True)
            if (config["environment"] != environment(device) or config["trainer"]!=file_hash(Path(vision.__file__)) or
                    file_hash(orig/"model.pt")!=ref["checkpoint_sha256"] or fingerprint(config)!=orig.name):
                raise ValueError("The normalization comparison requires the original runtime, trainer and raw checkpoint")
            for name, values in (("raw",data),("unit",normalized)):
                tr, va, split = vision.split_for_seed(values, "oxford_pets", 1, seed)
                if split != config["split_sha256"]:
                    raise ValueError("Oxford support changed")
                cfg = dict(config,feature_norm=name,study=file_hash(register))
                path = DEST / "candidates" / fingerprint(cfg)
                fit = vision.fit(cfg,tr,va,values["text"] if method!="unimodal" else None,device,path)
                fitted = torch.load(path/"model.pt",weights_only=True,map_location="cpu")
                if name=="raw" and any(not torch.equal(fitted[k],v) for k,v in weights.items()):
                    raise ValueError(f"Raw refit does not reproduce the archived weights for seed {seed} {method}")
                model = vision.make_probe(cfg,device)
                model.load_state_dict(fitted)
                pred, score = vision.classify(model, values["test"], device)
                digest = prediction_hash(pred)
                if name=="raw" and digest!=ref["predictions_sha256"]:
                    raise ValueError("Raw Oxford predictions differ from the independent original audit")
                decisions[f"{seed}/{method}/{name}"] = pred.to(torch.int16)
                runs.append(dict(seed=seed,method=method,normalization=name,test_pct=score,validation_pct=fit["validation_pct"],
                                 selected_step=fit["selected_step"],correct=int((pred==values["test"]["y"]).sum()),total=len(pred),
                                 predictions_sha256=digest,checkpoint_sha256=file_hash(path/"model.pt"),candidate=path.name))
            status(f"Oxford normalization replayed seed {seed} {method}")
        truth = data["test"]["y"]
        effects = []
        for arm in aligned.METHODS:
            hits = {name:torch.stack([decisions[f"{s}/{arm}/{name}"]==truth for s in (1,2,3)]) for name in ("raw","unit")}
            delta = hits["unit"].double()-hits["raw"].double()
            lo, hi = paired_interval(delta.numpy())
            effects.append(dict(method=arm,raw_pct=100*float(hits["raw"].double().mean()),unit_pct=100*float(hits["unit"].double().mean()),
                                gain_pp=100*float(delta.mean()),lower_pp=lo,upper_pp=hi,
                                paper_pct=aligned.reference("clip_vit_b16","oxford_pets",1,arm)))
        write_csv(DEST/"comparison.csv",effects,list(effects[0]))
        write_csv(DEST/"per-run.csv",runs,list(runs[0]))
        save_tensor(DEST/"decisions.pt",dict(images=data["test"]["paths"],y=truth,predictions=decisions))
        files = ("design.json","comparison.csv","per-run.csv","decisions.pt")
        save_json(DEST/"summary.json",dict(original_matching_fits=9, comparisons=effects, source_sha256=design["source_sha256"],
                  implementation_sha256=file_hash(Path(__file__)),files={p:file_hash(DEST/p) for p in files}))
