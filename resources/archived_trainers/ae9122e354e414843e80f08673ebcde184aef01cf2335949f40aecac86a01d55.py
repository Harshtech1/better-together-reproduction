"""Compare fitted text-initialized CLIP to its unchanged caption prior on external targets."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import shift_evaluation, vision
from .audio_prototypes import prediction_hash
from .common import OUT, file_hash, run_lock, save_json, save_tensor, status
from .native_clip_normalization import read_rows
from .report import write_csv
from .shift_features import DEST


@torch.inference_mode()
def audit(domain,encoder):
    base,table=shift_evaluation.COHORTS[encoder]
    feature_dir=DEST/"features"/domain/encoder
    root=DEST/"transfer"/domain/encoder/"pilot"
    cells=sorted(root.glob("*shot/summary.json"))
    if not cells:
        return
    text_dir=OUT/base/"text"
    text=json.loads((text_dir/"summary.json").read_text())
    sha=text["files"]["features.pt"] if "files" in text else text["features"]
    if sha!=file_hash(text_dir/"features.pt"):
        raise ValueError("The caption-only baseline requires the same native text vectors")
    folder=DEST/"caption-prior"/domain/encoder
    with run_lock(folder):
        identity=dict(cells={p.parent.name:file_hash(p) for p in cells},text_sha256=sha,
                      target=file_hash(feature_dir/"summary.json"),implementation=file_hash(Path(__file__)))
        marker=folder/"summary.json"
        if marker.is_file():
            old=json.loads(marker.read_text())
            if old["identity"]==identity and all(file_hash(folder/p)==v for p,v in old["files"].items()):
                return
        tx=torch.load(text_dir/"features.pt",map_location="cpu",weights_only=True,mmap=True)
        if not torch.equal(tx["y"].bincount(),torch.full((1000,),30)):
            raise ValueError("Expected the original 30 CuPL descriptions per class")
        weights=F.normalize(vision.class_means(tx["x"],tx["y"],1000),dim=1)
        im=json.loads((feature_dir/"summary.json").read_text())
        if any(file_hash(feature_dir/p)!=h for p,h in im["files"].items()):
            raise ValueError("The full target image manifest differs from the transfer study")
        images=torch.load(feature_dir/"features.pt",map_location="cpu",weights_only=True,mmap=True)
        truth=images["y"].numpy()
        classes=np.unique(truth)
        scores={"domain":[],"all1000":[]}
        w=weights.numpy().astype(np.float64)
        for batch in images["x"].split(512):
            z=batch.numpy().astype(np.float64) @ w.T
            scores["domain"].append(classes[z[:,classes].argmax(1)])
            scores["all1000"].append(z.argmax(1))
        priors={mode:np.concatenate(chunks) for mode,chunks in scores.items()}
        comparisons,per_seed=[],[]
        for cell in cells:
            meta=json.loads(cell.read_text())
            source=OUT/base/table/"pilot"/cell.parent.name/"summary.json"
            if (meta["identity"]["source_cohort"]!=file_hash(source)
                    or any(file_hash(cell.parent/p)!=h for p,h in meta["files"].items())):
                raise ValueError("Caption comparison requires the original frozen transfer decisions")
            records=read_rows(cell.parent/"per-run.csv")
            dec=torch.load(cell.parent/"decisions.pt",map_location="cpu",weights_only=True)
            if not torch.equal(dec["labels"],images["y"]):
                raise ValueError("The caption and fitted heads use different targets")
            for mode,prior in priors.items():
                fitted=[]
                for seed in (1,2,3):
                    r=next(r for r in records if int(r["seed"])==seed and r["method"]=="uml_init" and r["label_space"]==mode)
                    cfg=json.loads((OUT/r["candidate"]/"validation.json").read_text())["config"]
                    if cfg["text_shots"]!="average" or cfg["features"]["text"]!=file_hash(text_dir/"summary.json"):
                        raise ValueError("The selected head did not use this exact class-mean initialization")
                    pred=dec["predictions"][f"{seed}/uml_init/{mode}"]
                    if prediction_hash(pred)!=r["prediction_sha256"]:
                        raise ValueError("The archived fitted predictions differ from their transfer record")
                    p=pred.numpy()
                    fitted.append(p)
                    per_seed.append(dict(domain=domain,encoder=encoder,shots=meta["shots"],label_space=mode,seed=seed,
                                         changed=int(np.sum(p!=prior)),images=len(truth),zero_correct=int((prior==truth).sum()),
                                         fitted_correct=int((p==truth).sum()),checkpoint_sha256=r["checkpoint_sha256"]))
                initial=np.repeat(prior[None,:],3,axis=0)
                final=np.stack(fitted)
                comparisons.append(dict(domain=domain,encoder=encoder,shots=meta["shots"],label_space=mode,images=len(truth),
                                        initial_pct=float(100*(prior==truth).mean()),fitted_pct=float(100*(final==truth).mean()),
                                        changed_across_seeds=int((final!=initial).sum()),decisions=int(final.size),
                                        **shift_evaluation.paired_gain(truth,initial,final)))
        write_csv(folder/"comparison.csv",comparisons,list(comparisons[0]))
        write_csv(folder/"per-seed.csv",per_seed,list(per_seed[0]))
        save_tensor(folder/"prior.pt",dict(weights=weights,labels=images["y"],predictions={m:torch.from_numpy(p).short() for m,p in priors.items()}))
        save_json(marker,dict(identity=identity,comparisons=comparisons,
                              files={p:file_hash(folder/p) for p in ("comparison.csv","per-seed.csv","prior.pt")}))
        status(f"{domain} {encoder}: unchanged caption prior {100*(priors['domain']==truth).mean():.2f}%")


def run():
    torch.set_num_threads(2)
    for domain in ("imagenetv2","imagenet_a","imagenet_r","imagenet_sketch"):
        for encoder in shift_evaluation.COHORTS:
            audit(domain,encoder)
