"""Registered single-variable change to the initial weights of the three-modality image head."""
import csv
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F

from . import esc_three_modal, imagenet_embeddings
from .audio import class_maps, split_fold
from .audio_prototypes import load_inputs
from .common import OUT, environment, file_hash, fingerprint, run_lock, save_json, status
from .report import write_csv


PROTOCOL = Path(__file__).with_name("esc_initialization_trial.json")
LOCKED = "c553d3bda6da01afdc07ec766e51fea087433bb1d38c637b0218b6eec50e8b78"
DEST = imagenet_embeddings.DEST/"initialization-trial"
BASE = imagenet_embeddings.DEST/"three-modal/pilot/image-27-1shot"


def register():
    if file_hash(PROTOCOL)!=LOCKED:
        raise ValueError("Registered experimental contrast has changed")
    inputs_id=file_hash(imagenet_embeddings.DEST/"inputs/summary.json")
    required=dict(protocol_sha256=LOCKED,baseline_sha256=file_hash(BASE/"summary.json"),inputs_sha256=inputs_id,
                  trainer_sha256=file_hash(Path(esc_three_modal.__file__)),sketch_evaluations=0)
    marker=DEST/"registration.json"
    if marker.is_file():
        saved=json.loads(marker.read_text())
        if any(saved.get(k)!=v for k,v in required.items()):
            raise ValueError("The local trial registration differs from its prerequisites")
    else:
        if (DEST/"summary.json").exists() or (DEST/"training.json").exists():
            raise ValueError("Training or held-out results already exist without a prior registration")
        save_json(marker,dict(required,utc=datetime.now(timezone.utc).isoformat()))
    return file_hash(marker)


def train():
    with run_lock(DEST):
        registration=register()
        torch.set_num_threads(1)
        images,manifest=imagenet_embeddings.load()
        pool=esc_three_modal.support_pool(images)
        ids=sorted(class_maps()[27])
        audio,_,_,_=load_inputs(27,1,"pilot")
        audit=imagenet_embeddings.DEST/"checks/pilot/image-27-1shot/summary.json"
        if json.loads(audit.read_text())["source_sha256"]!=file_hash(BASE/"summary.json"):
            raise ValueError("The baseline requires the original independently audited cohort")
        with (BASE/"per-run.csv").open(newline="") as stream:
            original={(int(r["fold"]),int(r["seed"]),r["method"]):r for r in csv.DictReader(stream)}
        results=[]
        for fold,seed in itertools.product(range(1,6),range(3)):
            parts,paths,_=esc_three_modal.image_split(*pool,ids,1,fold)
            sounds,text,names=split_fold(audio,class_maps()[27],seed+1,1)
            text=F.normalize(text)
            other,prior=esc_three_modal.auxiliary("image_audio_text",sounds[0],text,27)
            source=original[fold,seed,"image_audio_text"]
            folder=OUT/source["candidate"]
            original_fit=json.loads((folder/"validation.json").read_text())
            config=original_fit["config"]
            if (fingerprint(config)!=folder.name or config["inputs"]!=manifest or config["runtime"]!=environment(torch.device("cpu"))
                    or config["split"]!=fingerprint([*paths,names[0]]) or (config["lr"],config["wd"])!=(.001,0.)
                    or file_hash(folder/"model.pt")!=source["checkpoint_sha256"]):
                raise ValueError("The treatment needs the exact original optimizer and support rows")
            baseline=torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
            replay_config=dict(config,trial=LOCKED,initialization="replay published auxiliary-mean initialization")
            ref,replay=esc_three_modal.candidate(replay_config,*parts,other,prior)
            if (not torch.equal(torch.load(replay/"model.pt",weights_only=True,map_location="cpu"),baseline)
                    or any(ref[k]!=original_fit[k] for k in ("selected_step","validation_correct","executed_updates"))):
                raise ValueError(f"Independent fit did not reproduce the original three-modality head for {fold}/{seed}")
            changed=dict(config,trial=LOCKED,initialization="class-name text only")
            newfit,new=esc_three_modal.candidate(changed,*parts,other,text)
            if {k:v for k,v in changed.items() if k not in ("trial","initialization")}!=config:
                raise ValueError("An uncontrolled training setting changed")
            pair=original[fold,seed,"image_text"]
            results.append(dict(fold=fold,seed=seed,baseline=source["candidate"],baseline_sha256=source["checkpoint_sha256"],
                       replay=str(replay.relative_to(OUT)),replay_sha256=ref["checkpoint_sha256"],
                       treatment=str(new.relative_to(OUT)),treatment_sha256=newfit["checkpoint_sha256"],
                       text_pair=pair["candidate"],text_pair_sha256=pair["checkpoint_sha256"],
                       baseline_step=original_fit["selected_step"],treatment_step=newfit["selected_step"],
                       baseline_validation_correct=ref["validation_correct"],treatment_validation_correct=newfit["validation_correct"],
                       validation_total=ref["validation_total"],split_sha256=config["split"]))
            status(f"Initialization control {fold}/5, seed {seed}: original weights reproduced")
        write_csv(DEST/"models.csv",results,list(results[0]))
        save_json(DEST/"training.json",dict(registration_sha256=registration,protocol_sha256=LOCKED,models_sha256=file_hash(DEST/"models.csv"),
                  audited_original_sha256=file_hash(audit),implementation_sha256=file_hash(Path(__file__)),matching_fits=len(results)))
