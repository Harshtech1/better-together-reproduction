"""Replay held-out Table 25/26 comparisons and the fixed target-support readout."""
import csv
import itertools
import json
import re
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import imagenet_embeddings, prototypes
from .appendix_inputs import PDF, page
from .audio import class_maps, split_fold
from .audio_prototypes import bootstrap_classes, independent_predictions, load_inputs, prediction_hash
from .audio_table import PUBLISHED
from .common import OUT, file_hash, fingerprint, run_lock, save_json, save_tensor, status
from .esc_image_transfer import test_images
from .esc_three_modal import IMAGE_PAPER, image_split, support_pool
from .report import write_csv


PROTOCOL = Path(__file__).with_name("esc_image_readout_protocol.json")
PROTOCOL_HASH = "95098d86541c5524a1ebe271d0b95f6bdeba6bcd1efc956e64265a6667faa831"


def paper_reference():
    body = page(PDF,55)
    reference = {}
    for target,number,source in (("audio",25,PUBLISHED),("image",26,IMAGE_PAPER)):
        table = body.split(f"Table {number}:",1)[1].split("Table 26:" if number==25 else "E.11",1)[0]
        for line in table.splitlines():
            row = re.match(r"\s*(?:ESC-(19|27)\s+)?((?:Audio|Image)(?:-Only|(?: \+ (?:Image|Audio|Text))+))\s+([\d.].*)$",line)
            if row:
                if row[1]:
                    subset = int(row[1])
                method = row[2].lower().replace("-","_").replace(" + ","_")
                values = tuple(map(float,re.findall(r"\d+\.\d+",re.sub(r"\([^)]*\)","",row[3]))))
                if values!=source[subset][method]:
                    raise ValueError(f"Printed reference differs for Table {number}, {subset}, {method}")
                reference[target,subset,method] = values
    if len(reference)!=16:
        raise ValueError("Incomplete transcription of the two published tables")
    return reference


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def locations(target,n,k,profile):
    name = f"{target}-{n}-{k}shot"
    return (imagenet_embeddings.DEST/"three-modal"/profile/name, imagenet_embeddings.DEST/"checks"/profile/name)


def check_trials(rows,candidate,config_base,score):
    lr_wd = config_base.pop("settings")
    if [(float(r["lr"]),float(r["wd"])) for r in rows]!=lr_wd:
        raise ValueError("Candidate validation grid is incomplete or reordered")
    for r in rows:
        folder = OUT/r["candidate"]
        fit = json.loads((folder/"validation.json").read_text())
        c = fit["config"]
        if (fingerprint(c)!=folder.name or any(c[k]!=v for k,v in config_base.items()) or
                (c["lr"],c["wd"])!=(float(r["lr"]),float(r["wd"])) or
                (fit["validation_correct"],fit["validation_total"],fit["selected_step"])!=
                tuple(int(r[k]) for k in ("validation_correct","validation_total","selected_step"))):
            raise ValueError(f"Candidate metrics disagree with validation manifest at {folder}")
    winner = max(rows,key=lambda r:int(r["validation_correct"]))
    if ([r for r in rows if r["selected"]=="True"]!=[winner] or winner["candidate"]!=candidate
            or abs(100*int(winner["validation_correct"])/int(winner["validation_total"])-score)>1e-9):
        raise ValueError("Held-out predictions used a different validation winner")


@torch.inference_mode()
def audit(images, input_id, pool, reference, target, n, k, profile):
    source,dest = locations(target,n,k,profile)
    with run_lock(dest):
        summary = json.loads((source/"summary.json").read_text())
        digest = file_hash(source/"summary.json")
        current = dest/"summary.json"
        if current.is_file():
            old = json.loads(current.read_text())
            if (old["source_sha256"]==digest and old["audit_sha256"]==file_hash(Path(__file__))
                    and all(file_hash(dest/p)==h for p,h in old["files"].items())):
                return
        if (summary["input_manifest_sha256"]!=input_id or summary["selected_heads"]!=60 or
                any(file_hash(source/p)!=h for p,h in summary["evidence_sha256"].items())):
            raise ValueError("Training inputs, checkpoints or decisions changed")
        trial = json.loads(PROTOCOL.read_text())
        if file_hash(PROTOCOL)!=PROTOCOL_HASH or file_hash(Path(prototypes.__file__))!=trial["readout_source_sha256"]:
            raise ValueError("The registered prototype comparison changed")
        methods = list((PUBLISHED if target=="audio" else IMAGE_PAPER)[n])
        tri = methods[-1]
        ids = sorted(class_maps()[n])
        data, original, _, _ = load_inputs(n,k,profile)
        image_x,repeat, image_y,image_paths = test_images(images,ids)
        samples = json.loads((source/"splits.json").read_text())
        trained = csv_rows(source/"per-run.csv")
        selections = {(int(r["fold"]),int(r["seed"]),r["method"]):r for r in trained}
        if len(trained)!=60 or set(selections)!=set(itertools.product(range(1,6),range(3),methods)):
            raise ValueError("Missing or repeated fold, seed or method")
        grid = defaultdict(list)
        for row in csv_rows(source/"validation.csv"):
            grid[int(row["fold"]),int(row["seed"]),row["method"]].append(row)
        saved = torch.load(source/"decisions.pt",map_location="cpu",weights_only=True)
        if saved["imagenet_class_ids"]!=ids or len(saved["predictions"])!=60:
            raise ValueError("Held-out decision labels differ")
        settings = [(.001,0.)] if profile=="pilot" else list(itertools.product((.1,.01,.001,.0001),(0.,.01,.0001)))
        mult = {} 
        readouts, perrun = {}, []
        for fold in range(1,6):
            audio,_,audio_files = split_fold(data,class_maps()[n],fold,k)
            im,im_paths,im_exact = image_split(*pool,ids,k,fold)
            if target=="image":
                (sx,sy),(vx,vy) = im
                tx,ty = image_x,image_y
                files = [*im_paths,image_paths]
                if samples[str(fold)]["official_image_matches"]!=dict(train=im_exact[0],val=im_exact[1]):
                    raise ValueError("Reported official image overlap differs")
            else:
                (sx,sy),(vx,vy),(tx,ty) = [(F.normalize(x),y) for x,y in audio]
                files = audio_files
            if ([samples[str(fold)][p] for p in ("train","val","test")]!=files or
                    set(files[0]) & set(files[1]) or set(files[2]) & (set(files[0])|set(files[1])) or
                    not torch.equal(saved["truth_by_fold"][str(fold)],ty)):
                raise ValueError("Training, validation or held-out item roster is inconsistent")
            center,centroids = prototypes.fit_centroids(dict(x=sx,y=sy),n)
            for seed in range(3):
                if target=="image":
                    expected_aux = split_fold(data,class_maps()[n],seed+1,1)[2][0]
                else:
                    _,other_paths,other_exact = image_split(*pool,ids,1,seed+1)
                    expected_aux = other_paths[0]
                    if samples[str(fold)]["auxiliary"][str(seed)]["official_image_matches"]!=other_exact[0]:
                        raise ValueError("Auxiliary image identity changed")
                if samples[str(fold)]["auxiliary"][str(seed)]["one_per_class"]!=expected_aux:
                    raise ValueError("Auxiliary support roster changed")
                for method in methods:
                    r = selections[fold,seed,method]
                    folder = OUT/r["candidate"]
                    if file_hash(folder/"model.pt")!=r["checkpoint_sha256"]:
                        raise ValueError("Selected checkpoint changed")
                    if target=="audio" and method in ("audio_only","audio_text"):
                        prev = original[fold,seed,method]
                        if (prev["checkpoint_sha256"]!=r["checkpoint_sha256"] or prev["predictions_sha256"]!=r["predictions_sha256"]
                                or (fold,seed,method) in grid):
                            raise ValueError("Original Table 25 controls differ")
                    else:
                        config = dict(target=target,subset=n,shots=k,method=method,fold=fold,seed=seed,inputs=input_id,
                                      split=fingerprint([files[0],files[1],expected_aux if method.split("_")[1] not in ("only","text") else []]),
                                      settings=settings)
                        check_trials(grid.pop((fold,seed,method)),r["candidate"],config,float(r["validation_pct"]))
                    w = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
                    pred = (tx@w.T).argmax(1)
                    expected = saved["predictions"][f"{fold}/{seed}/{method}"].long()
                    if (not torch.equal(pred,expected) or prediction_hash(pred)!=r["predictions_sha256"] or
                            int((pred==ty).sum())!=int(r["correct"]) or int(r["total"])!=len(ty) or
                            abs(100*int(((vx@w.T).argmax(1)==vy).sum())/len(vy)-float(r["validation_pct"]))>1e-9):
                        raise ValueError("Checkpoint replay failed")
                    if target=="image" and int(((repeat@w.T).argmax(1)==pred).sum())!=int(r["independent_image_agreement"]):
                        raise ValueError("Second feature release disagrees with the recorded cross-check")
                    decisions = {method:pred}
                    if method==tri:
                        predictions = prototypes.predict(tx,center,centroids,{tri:partial(F.linear,weight=w)},"cpu")
                        independent = independent_predictions(sx,sy,tx,{tri:w})
                        if any(not torch.equal(d,independent[m]) for m,d in predictions.items()) or not torch.equal(pred,predictions[tri]):
                            raise ValueError("Independent prototype and baseline readouts disagree")
                        decisions = predictions
                        readouts[f"{fold}/{seed}"] = {m:d.to(torch.int16) for m,d in predictions.items()}
                    for m,d in decisions.items():
                        mult.setdefault(m,[]).append([100*float((d[ty==c]==c).double().mean()) for c in range(n)])
                        perrun.append(dict(fold=fold,seed=seed,method=m,correct=int((d==ty).sum()),total=len(ty),
                                           prediction_sha256=prediction_hash(d),parent_checkpoint_sha256=r["checkpoint_sha256"]))
        if grid:
            raise ValueError("Unmatched validation candidates")
        means = {m:np.mean(v,axis=0) for m,v in mult.items()}
        for r in summary["comparison"]:
            if (abs(r["local_pct"]-means[r["method"]].mean())>1e-9 or
                    reference[target,n,r["method"]][(1,2,4).index(k)]!=r["paper_pct"]):
                raise ValueError("Published or reproduced table entry differs")
        pairs = []
        for before,after in [(m,tri) for m in methods[:-1]]+[(tri,tri+"_prototype")]:
            delta = means[after]-means[before]
            low,high = bootstrap_classes(delta)
            pairs.append(dict(before=before,after=after,before_pct=float(means[before].mean()),after_pct=float(means[after].mean()),
                              gain_pp=float(delta.mean()),lower_pp=low,upper_pp=high))
        classes = [dict(imagenet_class=c,category=class_maps()[n][c],**{m:float(v[i]) for m,v in means.items()})
                   for i,c in enumerate(ids)]
        write_csv(dest/"per-class.csv",classes,list(classes[0]))
        write_csv(dest/"per-run.csv",perrun,list(perrun[0]))
        write_csv(dest/"paired.csv",pairs,list(pairs[0]))
        save_tensor(dest/"readout-predictions.pt",readouts)
        files = ("per-class.csv","per-run.csv","paired.csv","readout-predictions.pt")
        primary = trial["primary"]==dict(target=target,subset=n,shots=k,profile=profile)
        result = dict(source_sha256=digest,audit_sha256=file_hash(Path(__file__)),protocol_sha256=PROTOCOL_HASH,
                      target=target,subset=n,shots=k,profile=profile,primary=primary,
                      selected_heads=60,heldout_decisions=sum(int(r["total"]) for r in trained),
                      validation_candidates=60*len(settings),paired=pairs,prototype_only_pct=float(means["prototype"].mean()),
                      files={p:file_hash(dest/p) for p in files})
        if primary:
            reg = imagenet_embeddings.DEST/"readout-registration.json"
            if reg.is_file():
                record=json.loads(reg.read_text())
                if (record["protocol_sha256"]!=PROTOCOL_HASH or record["primary_summary_exists"] or
                        record["inputs_sha256"]!=input_id or record["baseline_runner_sha256"]!=summary["runner_sha256"]):
                    raise ValueError("Local primary registration does not match the audited experiment")
                result["prospective_registration_sha256"]=file_hash(reg)
            result["criterion_met"] = pairs[-1]["gain_pp"]>=1.0 and pairs[-1]["lower_pp"]>0
        save_json(current,result)
        status(f"Replayed {target} ESC-{n} {k}-shot {profile}, all 60 checkpoints")


def run(profiles,wait):
    images,input_id = imagenet_embeddings.load()
    pool, reference = support_pool(images),paper_reference()
    todo = list(itertools.product(("image","audio"),(19,27),(1,2,4),profiles))
    while todo:
        ready = [cell for cell in todo if (locations(*cell)[0]/"summary.json").is_file()]
        for cell in ready:
            audit(images,input_id,pool,reference,*cell)
            todo.remove(cell)
        if not wait or not todo:
            break
        time.sleep(30)
