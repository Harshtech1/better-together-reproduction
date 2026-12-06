"""Replay Figure 6 acoustic classifications using the unaligned OpenLLaMA auxiliaries."""
import csv
import itertools
import json
import math
import statistics
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from .assets import MODELS, esc_metadata
from .audio import class_maps
from .audio_audit import fold_members
from .audio_prototypes import bootstrap_classes, prediction_hash, write_predictions
from .audit import predictions
from .common import DOWNLOADS, OUT, VISION, file_hash, fingerprint, run_lock, save_json, status
from .features import text_examples
from .report import write_csv
from .vision import hyperparams


METHODS = ("unimodal", "uml", "uml_init")
REFERENCE = Path(__file__).with_name("audio_figure_reference.csv")


def caches(audio_hash, text_hash):
    with zipfile.ZipFile(DOWNLOADS/"ESC-50.zip") as source:
        metadata = sorted(esc_metadata(source),key=lambda r:int(r["fold"]))
    features = None
    evidence = {}
    for path in (OUT/"audio/features").glob("*/source.json"):
        info = json.loads(path.read_text())
        if info["sha256"]!=audio_hash:
            continue
        if (file_hash(path.parent/"features.pt")!=audio_hash or info["spec"]["data_sha256"]!=file_hash(DOWNLOADS/"ESC-50.zip")
                or info["spec"]["model_sha256"]!=file_hash(DOWNLOADS/"AudioCLIP-Partial-Training.pt")):
            raise ValueError("Figure 6 AudioCLIP waveform or embedding identity differs")
        data = torch.load(path.parent/"features.pt",map_location="cpu",weights_only=True)
        if (data["files"]!=[r["filename"] for r in metadata] or data["categories"]!=[r["category"] for r in metadata]
                or data["folds"].tolist()!=[int(r["fold"]) for r in metadata]):
            raise ValueError("The audio features have a different ESC-50 recording roster")
        features = data["x"]
        evidence["acoustic_manifest"] = file_hash(path)
        break
    indices = VISION/"indices/imagenet/shot_1-seed_1.json"
    ids = set(class_maps()[27])
    names = {r["label"]:r["classname"] for r in json.loads(indices.read_text())["train"]["data"] if r["label"] in ids}
    prompts, labels, missing = text_examples(SimpleNamespace(lab2cname=names), "imagenet")
    for path in (OUT/"audio-unaligned/text").glob("*/source.json"):
        info = json.loads(path.read_text())
        if info["sha256"]!=text_hash:
            continue
        if (file_hash(path.parent/"features.pt")!=text_hash or info["config"]["model"]!=list(MODELS["text"])
                or info["config"]["prompts"]!=fingerprint(list(zip(prompts,labels))) or info["config"]["missing"]!=missing):
            raise ValueError("Figure 6 unaligned captions differ from the pinned source")
        captions = torch.load(path.parent/"features.pt",map_location="cpu",weights_only=True)
        if captions["y"].tolist()!=labels or captions["x"].shape!=(len(labels),3200):
            raise ValueError("OpenLLaMA caption embeddings have a different class roster")
        evidence["text_manifest"] = file_hash(path)
        break
    if features is None or "text_manifest" not in evidence:
        raise ValueError("Figure 6 needs both pinned feature caches")
    return features, metadata, evidence


def selected_checkpoint(record, parts, identity, experiment, profile):
    pool = OUT/"audio-unaligned/candidates"
    folder = pool/record["candidate"]
    config = json.loads((folder/"validation.json").read_text())["config"]
    subset, shots, fold, seed, method = experiment
    acoustic, text, split = identity
    use_text = method != "unimodal"
    if ((config["dataset"],config["classes"],config["shots"],config["fold"],config["seed"],config["method"]) != (f"imagenet_esc_{subset}",*experiment)
            or (config["audio_sha256"],config["text_sha256"],config["split"])!=(acoustic,text if use_text else None,split)):
        raise ValueError(f"Figure 6 model and source split identities disagree at {folder}")
    grid = ([(.001,0.,8,True,1. if use_text else 0.,"average" if use_text else "none")] if profile=="pilot" else hyperparams("paper",use_text))
    val_x, val_y, test_x, test_y = parts
    choices = []
    for lr,wd,batch,scale,alpha,text_shots in grid:
        candidate = dict(config,lr=lr,wd=wd,batch_size=batch,learn_scale=scale,alpha=alpha,text_shots=text_shots)
        path = pool/fingerprint(candidate)
        fit = json.loads((path/"validation.json").read_text())
        state = torch.load(path/"model.pt",map_location="cpu",weights_only=True)
        pred = predictions(val_x,state,torch.device("cpu"))
        correct = int((pred==val_y).sum())
        if candidate!=fit["config"] or not math.isclose(100*correct/len(pred),fit["validation_pct"],abs_tol=1e-9):
            raise ValueError(f"Figure 6 validation replay differs for {path}")
        choices.append(dict(fold=fold,seed=seed,method=method,candidate=path.name,validation_correct=correct,n_validation=len(pred),
                            selected_step=fit["selected_step"],selected=path==folder))
    winner = max(choices,key=lambda r:r["validation_correct"])
    if (winner["candidate"]!=folder.name or winner["selected_step"]!=int(record["selected_step"])
            or not math.isclose(100*winner["validation_correct"]/winner["n_validation"],float(record["validation_pct"]),abs_tol=1e-9)):
        raise ValueError(f"Figure 6 chose a different validation winner at {folder}")
    pred = predictions(test_x,torch.load(folder/"model.pt",map_location="cpu",weights_only=True),torch.device("cpu"))
    correct = int((pred==test_y).sum())
    if (int(record["correct"])!=correct or int(record["n_test"])!=len(pred)
            or not math.isclose(float(record["test_pct"]),100*correct/len(pred),abs_tol=1e-9)):
        raise ValueError(f"Figure 6 test predictions disagree at {folder}")
    return pred, choices, {**record,"checkpoint_sha256":file_hash(folder/"model.pt"),"predictions_sha256":prediction_hash(pred)}


@torch.inference_mode()
def run(subsets, shot_counts, profile):
    maps = class_maps()
    with REFERENCE.open(newline="") as stream:
        refs = {(int(r["subset"]),int(r["shots"])):r for r in csv.DictReader(stream)}
    cache = {}
    for subset,shots in itertools.product(subsets,shot_counts):
        name = f"esc-{subset}-{shots}shot"
        source = OUT/"audio-unaligned"/f"{name}-{profile}-0_1_2"
        dest = OUT/"checks/figure6"/profile/name
        with run_lock(dest):
            summary = json.loads((source/"summary.json").read_text())
            if (summary["subset"],summary["shots"],summary["seeds"],summary["profile"])!=(subset,shots,[0,1,2],profile):
                raise ValueError(f"Figure 6 run identities differ at {source}")
            with (source/"per-fold-seed.csv").open(newline="") as stream:
                records = {(int(r["fold"]),int(r["seed"]),r["method"]):r for r in csv.DictReader(stream)}
            if set(records)!=set(itertools.product(range(1,6),range(3),METHODS)):
                raise ValueError(f"Incomplete unaligned audio experiment at {source}")
            first = OUT/"audio-unaligned/candidates"/records[1,0,"uml"]["candidate"]/"validation.json"
            config = json.loads(first.read_text())["config"]
            key = (config["audio_sha256"],config["text_sha256"])
            if key not in cache:
                cache[key] = caches(*key)
            features, metadata, evidence = cache[key]
            lookup = {r["filename"]:i for i,r in enumerate(metadata)}
            category = {maps[subset][raw]:i for i,raw in enumerate(sorted(maps[subset]))}
            per_clip, replay, options = [], [], []
            for fold in range(1,6):
                split = fold_members(metadata,maps[subset],fold,shots)
                if split!=json.loads((source/f"split-{fold}.json").read_text()):
                    raise ValueError("Figure 6 held-out recordings differ from original ESC metadata")
                parts = []
                for field in ("validation","test"):
                    indices = [lookup[f] for f in split[field]]
                    parts.extend((features[indices],torch.tensor([category[metadata[i]["category"]] for i in indices])))
                for seed in range(3):
                    columns = {}
                    for method in METHODS:
                        pred,grid,row = selected_checkpoint(records[fold,seed,method],parts,(*key,fingerprint(list(split.values()))),
                                                            (subset,shots,fold,seed,method),profile)
                        columns[method] = pred.tolist()
                        replay.append(row)
                        options.extend(grid)
                    for i,f in enumerate(split["test"]):
                        original = metadata[lookup[f]]
                        per_clip.append(dict(file=f,file_fold=int(original["fold"]),train_fold=fold,seed=seed,
                                             category=original["category"],label=category[original["category"]],**{m:a[i] for m,a in columns.items()}))
            totals = Counter()
            for r in per_clip:
                for method in METHODS:
                    totals[r["category"],method] += r[method]==r["label"]
            class_rows = [dict(category=c,**{m:100*totals[c,m]/480 for m in METHODS}) for c in category]
            means = {m:statistics.mean(c[m] for c in class_rows) for m in METHODS}
            for m in METHODS:
                for seed in range(3):
                    value = statistics.mean(float(r["test_pct"]) for r in replay if int(r["seed"])==seed and r["method"]==m)
                    original = next(r[m] for r in summary["five_fold_means"] if r["seed"]==seed)
                    if not math.isclose(value,original,abs_tol=1e-9):
                        raise ValueError("Figure 6 five-fold seed means differ")
            if len(per_clip)!=480*subset or len({r["file"] for r in per_clip})!=40*subset:
                raise ValueError("Figure 6 evaluation has the wrong unique recording count")
            target = refs[subset,shots]
            if float(target["text_gain_relative_pct"])!=summary["paper_gain_pct"]:
                raise ValueError("Figure 6 absolute bar values and printed relative gains disagree")
            gains = {m:dict(change_pp=means[m]-means["unimodal"],relative_pct=100*(means[m]/means["unimodal"]-1),
                       class_bootstrap_95_pp=bootstrap_classes([c[m]-c["unimodal"] for c in class_rows])) for m in METHODS[1:]}
            write_csv(dest/"per-checkpoint.csv",replay,list(replay[0]))
            write_csv(dest/"validation.csv",options,list(options[0]))
            write_csv(dest/"per-class.csv",class_rows,list(class_rows[0]))
            write_predictions(dest/"predictions.csv.gz",per_clip)
            save_json(dest/"summary.json",dict(subset=subset,shots=shots,profile=profile,checkpoints=len(replay),candidates=len(options),
                      predictions=3*len(per_clip),unique_recordings=40*subset,mean_test_pct=means,gains=gains,published=target,
                      source_sha256=file_hash(source/"summary.json"),folds_sha256=file_hash(source/"per-fold-seed.csv"),
                      reference_sha256=file_hash(REFERENCE),implementation_sha256=file_hash(Path(__file__)),original_inputs=evidence,
                      evidence_sha256={f:file_hash(dest/f) for f in ("per-checkpoint.csv","validation.csv","per-class.csv","predictions.csv.gz")}))
            status(f"Figure 6 ESC-{subset} {shots}-shot {profile}: 45 selected acoustic classifiers matched; three arm means {means}")
