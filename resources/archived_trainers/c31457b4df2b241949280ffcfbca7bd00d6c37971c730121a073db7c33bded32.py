"""Reconstruct the caption subsets and replay the SUN397 prompt experiments in Figures 33–35."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .audio_prototypes import prediction_hash
from .audit import predictions
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .coverage import prompt_runs
from .features import benchmark, load_features, names_and_labels, text_examples, verify_splits
from .prompts import comparisons, prompt_order, settings
from .report import write_csv
from .vision import split_for_seed


PARAMETERS = ("lr","wd","batch_size","learn_scale","alpha","text_shots")


def key(r):
    n = r["text_shots_per_class"]
    return int(r["seed"]),r["method"],r["prompt"],int(n) if n!="" else None


def accuracy(pred,labels,expected):
    correct = int((pred==labels).sum())
    if pred.shape!=labels.shape or not np.isclose(100*correct/len(pred),float(expected),rtol=0,atol=1e-9):
        raise ValueError("Prompt experiment predictions differ from the recorded accuracy")
    return correct


def audit(study, shots, profile, source, run, image, imeta, text, tmeta, orders):
    p = run["protocol"]
    dest = OUT/"checks/prompts"/profile/study/f"{shots}shot"
    rootfiles = ["protocol.json","per-seed.csv","validation.csv","comparison.csv","summary.json"]
    if study=="counts":
        rootfiles.append("prompt-indices.json")
    identity = {name:file_hash(source/name) for name in rootfiles}
    with run_lock(dest):
        saved = dest/"summary.json"
        version = file_hash(Path(__file__))
        if saved.is_file():
            ready = json.loads(saved.read_text())
            if (ready["sources"]==identity and ready["implementation_sha256"]==version
                    and all(file_hash(dest/k)==h for k,h in ready["evidence_sha256"].items())):
                return
        if (p["trainer"]["image_sha256"]!=imeta["sha256"] or p["cupl_sha256"]!=tmeta["sha256"]
                or p["paper_reference_sha256"]!=file_hash(Path(__file__).with_name("prompt_reference.csv"))):
            raise ValueError("The prompt image, caption or published reference changed")
        if study=="counts" and json.loads((source/"prompt-indices.json").read_text())!={str(s):v for s,v in orders.items()}:
            raise ValueError("Nested CuPL caption subsets do not replay")
        if study=="granularity":
            from engine.templates import get_templates
            manifest = OUT/p["vanilla_manifest"]
            vanilla = json.loads(manifest.read_text())
            template, = get_templates("sun397","vanilla")
            expected = [template.format(imeta["config"]["classes"][str(k)].replace("_"," ")) for k in range(397)]
            if (p["vanilla_sha256"]!=vanilla["sha256"] or vanilla["sha256"]!=file_hash(manifest.parent/"features.pt")
                    or vanilla["config"]["labels"]!=list(range(397)) or expected!=vanilla["config"]["prompts"]):
                raise ValueError("The class-name embeddings or class list changed")
        device = resolve_device("cpu" if p["trainer"]["environment"]["device"]=="cpu" else "cuda")
        if p["trainer"]["environment"]!=environment(device):
            raise ValueError("The prompt replay requires the original probe device")
        with (source/"per-seed.csv").open(newline="") as f:
            selected = {key(r):r for r in csv.DictReader(f)}
        with (source/"validation.csv").open(newline="") as f:
            validation = list(csv.DictReader(f))
        splits = {seed:split_for_seed(image,"sun397",shots,seed) for seed in (1,2,3)}
        rows, all_grid, vectors = [], [], {}
        for (seed,method,prompt,count),orig in selected.items():
            _,val,split = splits[seed]
            grid = [a for a in validation if key(a)==(seed,method,prompt,count)]
            params = list(settings(profile,prompt))
            expected_text = {"none":None,"cupl":p["cupl_sha256"],"count":p["cupl_sha256"],"vanilla":p["vanilla_sha256"]}[prompt]
            if split!=p["splits"][str(seed)] or len(grid)!=len(params):
                raise ValueError("Published prompt split identity or grid size differs")
            for opt,param in zip(grid,params,strict=True):
                directory = OUT/opt["candidate"]
                record = json.loads((directory/"validation.json").read_text())
                c = record["config"]
                if (fingerprint(c)!=directory.name or any(c[k]!=v for k,v in p["trainer"].items())
                        or (c["seed"],c["method"],c["shots"],c["split_sha256"],c["text_sha256"])!=(seed,method,shots,split,expected_text)
                        or tuple(c[k] for k in PARAMETERS)!=param or float(opt["validation_pct"])!=record["validation_pct"]):
                    raise ValueError(f"Invalid prompt training or validation configuration at {directory}")
                if prompt=="count":
                    idx = torch.tensor([i for group in orders[seed] for i in group[:count]])
                    if (prediction_hash(idx)!=c["text_indices_sha256"]
                            or text["y"][idx].tolist()!=[label for label in range(397) for _ in range(count)]):
                        raise ValueError("The sampled caption identities or classes changed")
                weights = torch.load(directory/"model.pt",map_location="cpu",weights_only=True)
                pred = predictions(val["x"],weights,device)
                correct = accuracy(pred,val["y"],opt["validation_pct"])
                all_grid.append(dict(seed=seed,method=method,prompt=prompt,text_count=count,candidate=directory.name,
                                     n_val=len(pred),correct=correct,predictions_sha256=prediction_hash(pred),
                                     checkpoint_sha256=file_hash(directory/"model.pt")))
            winner = max(grid,key=lambda a:float(a["validation_pct"]))
            if [a["candidate"] for a in grid if a["selected"]=="True"]!=[orig["candidate"]] or winner["candidate"]!=orig["candidate"]:
                raise ValueError("Prompt winner differs from the highest validation accuracy")
            checkpoint = OUT/winner["candidate"]/"model.pt"
            if file_hash(checkpoint)!=orig["checkpoint_sha256"]:
                raise ValueError("The winning prompt checkpoint changed")
            weights = torch.load(checkpoint,map_location="cpu",weights_only=True)
            pred = predictions(image["test"]["x"],weights,device)
            correct = accuracy(pred,image["test"]["y"],orig["test_pct"])
            sha = prediction_hash(pred)
            if sha!=orig["prediction_sha256"] or (correct,len(pred))!=(int(orig["correct"]),int(orig["n_test"])):
                raise ValueError(f"Prompt held-out prediction mismatch at {checkpoint}")
            name = f"{seed}-{method}-{prompt}-{count}"
            vectors[name] = pred
            rows.append(dict(seed=seed,method=method,prompt=prompt,text_shots_per_class=count,candidate=winner["candidate"],
                             n_test=len(pred),correct=correct,test_pct=100*correct/len(pred),tensor_key=name,
                             predictions_sha256=sha,checkpoint_sha256=file_hash(checkpoint)))
        actual = comparisons(study,shots,[1,2,3],rows)
        for a,b in zip(actual,run["comparison"],strict=True):
            if (a["figure"],a["prompt"],a["method"],a["text_shots"],a["paper_plot_pct"])!=(b["figure"],b["prompt"],b["method"],b["text_shots"],b["paper_plot_pct"]) or abs(a["local_pct"]-b["local_pct"])>1e-9:
                raise ValueError("A published prompt point differs from the three held-out runs")
        write_csv(dest/"per-checkpoint.csv",rows,list(rows[0]))
        write_csv(dest/"validation.csv",all_grid,list(all_grid[0]))
        save_tensor(dest/"predictions.pt",dict(paths=image["test"]["paths"],labels=image["test"]["y"],predictions=vectors))
        checks={k:file_hash(dest/k) for k in ("per-checkpoint.csv","validation.csv","predictions.pt")}
        save_json(saved,dict(study=study,shots=shots,profile=profile,checkpoints=len(rows),validation_candidates=len(all_grid),
                            plot_points=len(actual),test_predictions=sum(r["n_test"] for r in rows),
                            sources=identity,implementation_sha256=version,evidence_sha256=checks))
        status(f"Figures 33–35 {study}, {shots} image shots, replayed {len(rows)} original SUN397 heads")


def run(studies, shot_counts, profile):
    bench = benchmark("sun397")
    verify_splits(bench)
    im,imeta = load_features("sun397","image")
    text,tmeta = load_features("sun397","text")
    labels = {str(k):v for k,v in bench.lab2cname.items()}
    if imeta["config"]["classes"]!=labels or tmeta["config"]["classes"]!=labels:
        raise ValueError("SUN397 image and text class identities differ")
    for part in ("train","val","test"):
        if list(zip(im[part]["paths"],im[part]["y"].tolist(),strict=True))!=names_and_labels(getattr(bench,part)):
            raise ValueError("SUN397 frozen images differ from the released split")
    _,classes,missing = text_examples(bench,"sun397")
    if missing or text["y"].tolist()!=classes:
        raise ValueError("SUN397 released captions differ from the frozen text features")
    orders = {s:prompt_order(text["y"],s,len(labels)) for s in (1,2,3)}
    for study in studies:
        finished = prompt_runs(OUT,study,profile)
        for shot in shot_counts:
            if shot not in finished:
                raise ValueError(f"The {study} / {shot}-shot prompt study has not produced all seeds")
            audit(study,shot,profile,*finished[shot],im,imeta,text,tmeta,orders)
