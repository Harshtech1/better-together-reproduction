"""Replay the two frozen CLIP few-shot tables from official image indices and saved heads."""
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

import torch

from .aligned import METHODS, reference
from .assets import CLIP_WEIGHTS
from .audio_prototypes import prediction_hash, write_predictions
from .audit import predictions
from .clip_audit import validation_options
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .features import benchmark, names_and_labels, text_examples, verify_splits
from .report import write_csv
from .vision import split_for_seed


SEEDS = (1,2,3)


def output_folder(ds,encoder,shots,profile,device_name):
    group = "clip-fewshot" if device_name=="original" else f"clip-fewshot-{device_name}"
    return OUT/"checks"/group/profile/encoder/ds/f"{shots}shot"


def feature_inputs(ds, encoder, source):
    cache = OUT/source["feature_manifest"]
    meta = json.loads((cache/"manifest.json").read_text())
    config = meta["config"]
    bench = benchmark(ds)
    verify_splits(bench)
    official = {part:names_and_labels(getattr(bench,part)) for part in ("train","val","test")}
    filename, expected = CLIP_WEIGHTS[encoder]
    if (config["dataset"]!=ds or config["encoder"]!=encoder or config["checkpoint"]!=expected
            or file_hash(DOWNLOADS/filename)!=expected or config["splits"]!=fingerprint(official)
            or config["classes"]!={str(i):name for i,name in bench.lab2cname.items()}
            or config["descriptors"]!=file_hash(VISION/"descriptions/cupl"/f"descriptors_{ds}.json")):
        raise ValueError(f"Original CLIP weights, splits or descriptions differ at {cache}")
    tensors = {}
    for part in (*official,"text"):
        path = cache/(part+".pt")
        if file_hash(path)!=meta["sha256"][part]:
            raise ValueError(f"CLIP feature checksum differs at {path}")
        tensors[part] = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    for part,rows in official.items():
        data = tensors[part]
        if list(zip(data["paths"],data["y"].tolist(),strict=True))!=rows or len(data["x"])!=len(rows):
            raise ValueError(f"Official image path or class mismatch at {cache}/{part}")
    _, labels, missing = text_examples(bench,ds)
    if tensors["text"]["y"].tolist()!=labels or tensors["text"]["missing_classes"]!=missing:
        raise ValueError(f"Caption labels differ at {cache}")
    return tensors, meta


def checked_count(pred, truth, reported, path):
    correct = int((pred==truth).sum())
    if pred.shape!=truth.shape or not math.isclose(100*correct/len(truth), float(reported), abs_tol=1e-9):
        raise ValueError(f"CLIP replay scored {correct}/{len(truth)} versus {reported}% at {path}")
    return correct


def audit_cell(ds, encoder, shots, profile, source, summary, tensors, meta, device_name):
    dest = output_folder(ds,encoder,shots,profile,device_name)
    collection = OUT/"aligned/candidates"
    with run_lock(dest):
        if (summary["dataset"],summary["encoder"],summary["shots"],summary["profile"],summary["seeds"])!=(ds,encoder,shots,profile,list(SEEDS)):
            raise ValueError(f"Wrong few-shot CLIP summary at {source}")
        with (source/"per-seed.csv").open(newline="") as stream:
            original = list(csv.DictReader(stream))
        selected = {(int(r["seed"]),r["method"]):r for r in original}
        if len(original)!=9 or set(selected)!=set(itertools.product(SEEDS,METHODS)):
            raise ValueError(f"Expected all nine selected CLIP checkpoints at {source}")
        tests = tensors["test"]
        seed_rows, validation, image_rows, cpu_differences = [], [], [], []
        cpu_compared = 0
        replay_devices = {}
        split_hashes = {}
        for seed in SEEDS:
            train, val, split_id = split_for_seed(tensors,ds,shots,seed)
            if set(train["y"].bincount().tolist())!={shots} or len(val["y"])!=min(shots,4)*len(meta["config"]["classes"]):
                raise ValueError(f"Incomplete official few-shot support or validation roster for {ds} seed {seed}")
            split_hashes[seed] = split_id
            columns = {}
            for method in METHODS:
                row = selected[seed,method]
                folder = collection/row["candidate"]
                saved = json.loads((folder/"validation.json").read_text())
                c = saved["config"]
                native = "cpu" if c["environment"]["device"]=="cpu" else "cuda"
                device = resolve_device(native if device_name=="original" else device_name)
                runtime = replay_devices.setdefault(str(device),environment(device))
                if device_name=="original" and runtime["device"]!=c["environment"]["device"]:
                    raise ValueError(f"The original CLIP device is unavailable for {folder}")
                if ((c["dataset"],c["aligned_encoder"],c["shots"],c["method"],c["seed"],c["split_sha256"])!=(ds,encoder,shots,method,seed,split_id)
                        or c["features"]!=meta["sha256"] or fingerprint(c)!=folder.name or int(row["selected_step"])!=saved["selected_step"]
                        or float(row["validation_pct"])!=saved["validation_pct"]):
                    raise ValueError(f"Wrong CLIP few-shot selection at {folder}")
                for option in validation_options(c,folder.name,profile,collection):
                    opt_path = collection/option["candidate"]/"model.pt"
                    weights = torch.load(opt_path,map_location="cpu",weights_only=True)
                    pred = predictions(val["x"],weights,device)
                    correct = checked_count(pred,val["y"],option["validation_pct"],opt_path)
                    validation.append(dict(**option,n_val=len(pred),correct=correct,predictions_sha256=prediction_hash(pred)))
                model_path = folder/"model.pt"
                weights = torch.load(model_path,map_location="cpu",weights_only=True)
                pred = predictions(tests["x"],weights,device)
                correct = checked_count(pred,tests["y"],row["test_pct"],model_path)
                if len(pred)!=int(row["n_test"]):
                    raise ValueError(f"The test length differs at {folder}")
                if device.type=="cuda":
                    cpu_pred = predictions(tests["x"],weights,torch.device("cpu"))
                    cpu_compared += len(pred)
                    for i in (pred!=cpu_pred).nonzero().flatten().tolist():
                        a,b = int(pred[i]),int(cpu_pred[i])
                        diff = (weights["head.weight"][a].double()-weights["head.weight"][b].double())@tests["x"][i].double()
                        cpu_differences.append(dict(seed=seed,method=method,image=tests["paths"][i],label=int(tests["y"][i]),
                                                    gb10=a,cpu=b,unscaled_score_difference_float64=float(diff)))
                columns[method] = pred.tolist()
                seed_rows.append(dict(seed=seed,method=method,candidate=folder.name,selected_step=saved["selected_step"],
                                      n_test=len(pred),correct=correct,test_pct=100*correct/len(pred),validation_pct=saved["validation_pct"],
                                      trained_device=c["environment"]["device"],replay_device=runtime["device"],
                                      checkpoint_sha256=file_hash(model_path),predictions_sha256=prediction_hash(pred)))
            for i,(path,label) in enumerate(zip(tests["paths"],tests["y"].tolist(),strict=True)):
                image_rows.append(dict(image=path,label=label,seed=seed,**{m:columns[m][i] for m in METHODS}))
        means = {m:statistics.mean(r["test_pct"] for r in seed_rows if r["method"]==m) for m in METHODS}
        paper = {m:reference(encoder,ds,shots,m) for m in METHODS}
        for r in summary["comparison"]:
            method = r["method"]
            if not math.isclose(means[method],r["local_pct"],abs_tol=1e-9) or paper[method]!=r["paper_pct"]:
                raise ValueError(f"The local or published CLIP comparison differs at {source}")
        write_csv(dest/"per-checkpoint.csv",seed_rows,list(seed_rows[0]))
        write_csv(dest/"validation.csv",validation,list(validation[0]))
        write_csv(dest/"cpu-differences.csv",cpu_differences,["seed","method","image","label","gb10","cpu","unscaled_score_difference_float64"])
        write_predictions(dest/"predictions.csv.gz",image_rows)
        save_json(dest/"summary.json",dict(dataset=ds,encoder=encoder,shots=shots,profile=profile,seeds=list(SEEDS),
                  source_sha256=file_hash(source/"summary.json"),seeds_sha256=file_hash(source/"per-seed.csv"),
                  feature_manifest=summary["feature_manifest"],features=meta["sha256"],split_sha256=split_hashes,
                  predictions=len(seed_rows)*len(tests["y"]),unique_test=len(tests["y"]),validation_candidates=len(validation),
                  validation_predictions=sum(r["n_val"] for r in validation),checkpoints=len(seed_rows),local_pct=means,paper_pct=paper,
                  replay_devices=replay_devices,cpu_compared=cpu_compared,cpu_differences=len(cpu_differences),
                  implementation_sha256=file_hash(Path(__file__)),table_reference_sha256=file_hash(Path(__file__).with_name("clip_reference.csv")),
                  evidence_sha256={p:file_hash(dest/p) for p in ("per-checkpoint.csv","validation.csv","cpu-differences.csv","predictions.csv.gz")}))
        status(f"{ds} {encoder} {shots}-shot {profile}: replayed {len(validation)} validation fits and {len(image_rows)*3:,} target decisions")


def run(datasets, encoders, shots, profile, device_name, resume=False):
    for ds,encoder in itertools.product(datasets,encoders):
        meta, tensors = None, None
        for shot in shots:
            source = OUT/"aligned"/encoder/ds/f"{shot}shot-{profile}-1_2_3"
            summary = json.loads((source/"summary.json").read_text())
            audited = output_folder(ds,encoder,shot,profile,device_name)
            if resume and (audited/"summary.json").is_file():
                prior = json.loads((audited/"summary.json").read_text())
                original = prior.get("replay_devices") and all(r["trained_device"]==r["replay_device"]
                            for r in csv.DictReader((audited/"per-checkpoint.csv").read_text().splitlines()))
                if (original and device_name=="original" and prior["source_sha256"]==file_hash(source/"summary.json")
                        and prior["seeds_sha256"]==file_hash(source/"per-seed.csv")
                        and all(file_hash(audited/f)==h for f,h in prior["evidence_sha256"].items())):
                    continue
            if meta is None or summary["feature_manifest"]!=meta["directory"]:
                tensors,meta = feature_inputs(ds,encoder,summary)
            audit_cell(ds,encoder,shot,profile,source,summary,tensors,meta,device_name)
