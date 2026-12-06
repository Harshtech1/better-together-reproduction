"""Retest the fixed and validation-selected initialization intervention on ImageNet-A and R."""
import hashlib
import io
import itertools
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import esc_initialization as trial, esc_initialization_grid as grid, shift_assets, shift_features
from .audio import class_maps
from .audio_prototypes import prediction_hash
from .common import OUT, VISION, file_hash, resolve_device, run_lock, save_json, save_tensor, status
from .features import build_transform
from .report import write_csv


DEST = trial.DEST / "additional-domains"
ARMS = ("baseline","treatment","text_pair")
DOMAINS = ("imagenet_a","imagenet_r")


def rosters():
    models, identities={},{}
    for profile,folder,key in (("fixed",trial.DEST,"evidence_sha256"),("validation_grid",grid.DEST,"files")):
        meta=json.loads((folder/"summary.json").read_text())
        manifest=folder/"models.csv"
        if meta[key]["models.csv"]!=file_hash(manifest):
            raise ValueError("The initialization trial model roster differs from its original result")
        rows=grid.read_rows(manifest)
        if profile=="fixed":
            rows=[dict(fold=r["fold"],seed=r["seed"],arm=arm,candidate=r[arm],checkpoint_sha256=r[arm+"_sha256"])
                  for r in rows for arm in ARMS]
        if (len(rows)!=45 or {(int(r["fold"]),int(r["seed"]),r["arm"]) for r in rows}
                != set(itertools.product(range(1,6),range(3),ARMS))):
            raise ValueError("Incomplete five-fold, three-seed initialization cohort")
        models[profile]=rows
        identities[profile]=dict(models_sha256=file_hash(manifest), original_result_sha256=file_hash(folder/"summary.json"))
    return models,identities


@torch.inference_mode()
def extract(domain, device):
    archive=shift_assets.archive(domain)
    _,expected_count,expected_classes,digest,_=shift_assets.SOURCES[domain]
    synsets,roster=shift_features.synset_labels()
    weights,weight_digest=shift_features.weight_artifact("clip_rn50")
    config=dict(domain=domain,archive_sha256=digest,encoder_sha256=weight_digest,roster_sha256=roster,
                transform_sha256=file_hash(VISION/"engine/transforms/default.py"),
                encoder_implementation=file_hash(Path(shift_features.__file__)),runner=file_hash(Path(__file__)),
                device=str(device))
    folder=DEST/domain/"inputs"
    with run_lock(folder):
        marker=folder/"summary.json"
        if marker.is_file():
            old=json.loads(marker.read_text())
            if old["config"]==config and all(file_hash(folder/p)==h for p,h in old["files"].items()):
                return folder
        classes=sorted(class_maps()[27])
        selected,counts=[],Counter()
        for name,label,content in shift_features.images(archive,domain,synsets):
            counts[label]+=1
            if label in classes:
                selected.append((name,label,content))
        if sum(counts.values())!=expected_count or len(counts)!=expected_classes:
            raise ValueError("Incomplete author distribution-shift archive")
        selected.sort(key=lambda e:e[0])
        names=[name for name,_,_ in selected]
        if len(names)!=len(set(names)) or not selected:
            raise ValueError("Invalid ESC subset member names")
        transform=build_transform("crop")
        model=shift_features.image_encoder("clip_rn50",weights,device)
        features,rows=[],[]
        for offset in range(0,len(selected),32):
            batch=[]
            for name,label,content in selected[offset:offset+32]:
                with Image.open(io.BytesIO(content)) as im:
                    batch.append(transform(im.convert("RGB")))
                rows.append(dict(path=name,imagenet_class=label,esc_index=classes.index(label),
                                 image_sha256=hashlib.sha256(content).hexdigest()))
            features.append(model(torch.stack(batch).to(device)).cpu())
        x=torch.cat(features)
        if x.shape!=(len(rows),1024) or not torch.isfinite(x).all():
            raise ValueError("Invalid independent shift features")
        save_tensor(folder/"features.pt",dict(x=x,y=torch.tensor([r["esc_index"] for r in rows])))
        write_csv(folder/"images.csv",rows,list(rows[0]))
        save_json(marker,dict(config=config,archive_images=expected_count,images=len(rows),classes=sorted(set(counts)&set(classes)),
                              distinct_payloads=len({r["image_sha256"] for r in rows}),
                              files={p:file_hash(folder/p) for p in ("features.pt","images.csv")}))
        return folder


def run(device_name):
    torch.set_num_threads(2)
    device=resolve_device(device_name)
    models,identities=rosters()
    with run_lock(DEST):
        design=dict(datasets=list(DOMAINS),inputs={d:shift_assets.SOURCES[d][3] for d in DOMAINS},models=identities,
                    status="Exploratory evaluation specified after the registered Sketch outcome.",
                    primary="All original 27 logits, macro accuracy on every represented class, same 15 fits per arm.",
                    sensitivity="Restrict logits to the classes represented in the new target. Report micro accuracy as well.",
                    interval="Enumerate the equally weighted bootstrap over the represented target classes; condition on fitted models.")
        registration=DEST/"design.json"
        if registration.is_file():
            old=json.loads(registration.read_text())
            if old["design"]!=design:
                raise ValueError("Additional domain analysis differs from its recorded design")
        else:
            save_json(registration,dict(design=design,recorded_utc=datetime.now(timezone.utc).isoformat()))
        comparisons,runs,per_class=[],[],[]
        evidence={}
        for domain in DOMAINS:
            inp=extract(domain,device)
            evidence[domain]=file_hash(inp/"summary.json")
            data=torch.load(inp/"features.pt",weights_only=True,map_location="cpu")
            x,y=data["x"],data["y"].numpy()
            represented=np.unique(y)
            if len(represented)!=4:
                raise ValueError("The released ESC-27 mapping and the target must intersect in four classes")
            samples=np.array(list(itertools.product(range(4),repeat=4)))
            records=grid.read_rows(inp/"images.csv")
            if len({r["image_sha256"] for r in records})!=len(y):
                raise ValueError("Repeated image bytes in the new target require a deduplication analysis")
            predictions={}
            for profile,roster in models.items():
                values={}
                for r in roster:
                    arm,fold,seed=r["arm"],int(r["fold"]),int(r["seed"])
                    path=OUT/r["candidate"]/"model.pt"
                    if file_hash(path)!=r["checkpoint_sha256"]:
                        raise ValueError("An additional-domain classifier differs from its original checkpoint")
                    w=torch.load(path,map_location="cpu",weights_only=True)
                    if w.shape!=(27,1024):
                        raise ValueError("Unexpected dimensions for the selected RN50 classifier")
                    double=x.numpy().astype(np.float64) @ w.numpy().astype(np.float64).T
                    single=(x@w.T).numpy()
                    for space,classes in (("esc27",np.arange(27)),("represented",represented)):
                        scores=double[:,classes]
                        winner=scores.argmax(1)
                        observed=single[:,classes].argmax(1)
                        if (scores.max(1)-scores[np.arange(len(y)),observed]).max()>2e-6:
                            raise ValueError("The PyTorch and NumPy external decisions disagree")
                        p=torch.from_numpy(classes[winner]).short()
                        predictions[f"{profile}/{fold}/{seed}/{arm}/{space}"]=p
                        hits=p.numpy()==y
                        values.setdefault((space,arm),[]).append([100*hits[y==c].mean() for c in represented])
                        runs.append(dict(domain=domain,profile=profile,fold=fold,seed=seed,arm=arm,label_space=space,
                                         images=len(y),correct=int(hits.sum()),macro_pct=float(np.mean(values[space,arm][-1])),
                                         candidate=r["candidate"],checkpoint_sha256=r["checkpoint_sha256"],
                                         predictions_sha256=prediction_hash(p),float32_ties=int(np.sum(winner!=observed))))
                for space in ("esc27","represented"):
                    means={arm:np.mean(values[space,arm],axis=0) for arm in ARMS}
                    for i,c in enumerate(represented):
                        label=sorted(class_maps()[27])[c]
                        per_class.append(dict(domain=domain,profile=profile,label_space=space,imagenet_class=label,
                                              category=class_maps()[27][label],images=int((y==c).sum()),
                                              **{arm:v[i] for arm,v in means.items()}))
                    for control in ("baseline","text_pair"):
                        delta=means["treatment"]-means[control]
                        lo,hi=np.quantile(delta[samples].mean(1),[.025,.975])
                        comparisons.append(dict(domain=domain,profile=profile,label_space=space,control=control,classes=len(represented),
                                                images=len(y),control_pct=float(means[control].mean()),treatment_pct=float(means["treatment"].mean()),
                                                gain_pp=float(delta.mean()),low_pp=float(lo),high_pp=float(hi),
                                                improved_classes=int((delta>0).sum()),micro_gain_pp=float(np.average(delta,weights=[(y==c).sum() for c in represented]))))
            dest=DEST/domain/"decisions.pt"
            save_tensor(dest,dict(paths=[r["path"] for r in records],labels=data["y"],predictions=predictions))
            evidence[domain+"_decisions"]=file_hash(dest)
        for name,rows in (("comparison.csv",comparisons),("per-run.csv",runs),("per-class.csv",per_class)):
            write_csv(DEST/name,rows,list(rows[0]))
        save_json(DEST/"summary.json",dict(design_sha256=file_hash(registration),implementation_sha256=file_hash(Path(__file__)),
                  evidence=evidence,comparisons=comparisons,files={p:file_hash(DEST/p) for p in ("comparison.csv","per-run.csv","per-class.csv")}))
        for r in comparisons:
            if r["label_space"]=="esc27" and r["control"]=="baseline":
                status(f"{r['domain']} {r['profile']} {r['control_pct']:.2f}% to {r['treatment_pct']:.2f}%, {r['gain_pp']:+.2f} pp")
