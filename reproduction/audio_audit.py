"""Rebuild ESC fold memberships and replay the validation search and audio-target classifiers."""
import csv
import hashlib
import itertools
import json
import math
import statistics
import zipfile
from pathlib import Path

import torch
from torch.nn import functional as F

from .assets import ESC_REV, SPLITS_REV, esc_metadata
from .audio import class_maps
from .audio_table import METHODS
from .common import DOWNLOADS, OUT, VISION, file_hash, fingerprint, run_lock, save_json, status
from .report import write_csv


def fold_members(metadata, mapping, fold, shots):
    rows = sorted(metadata, key=lambda r:int(r["fold"]))
    labels = {mapping[raw]:i for i,raw in enumerate(sorted(mapping))}
    train, validation = [], []
    for name in labels:
        files = [r["filename"] for r in rows if int(r["fold"]) == fold and r["category"] == name]
        if len(files) != 8:
            raise ValueError(f"ESC class {name} does not have eight recordings in fold {fold}")
        train.extend(files[:shots])
        validation.extend(files[shots:2*shots])
    test = [r["filename"] for r in rows if int(r["fold"]) != fold and r["category"] in labels]
    if len(test) != 32*len(labels):
        raise ValueError("ESC evaluation does not cover four complete folds")
    return {"train":train, "validation":validation, "test":test}


@torch.inference_mode()
def run(subsets, shot_counts, profile):
    archive = DOWNLOADS / "ESC-50.zip"
    with zipfile.ZipFile(archive) as source:
        metadata = esc_metadata(source)
    native = sorted(metadata, key=lambda r:int(r["fold"]))
    by_file = {r["filename"]:i for i,r in enumerate(native)}
    inputs = {"data_sha256":file_hash(archive), "model_sha256":file_hash(DOWNLOADS / "AudioCLIP-Partial-Training.pt"),
              "class_name_source":file_hash(VISION / "indices/imagenet/shot_1-seed_1.json"),
              "benchmark_revision":SPLITS_REV, "esc_revision":ESC_REV}
    maps = class_maps()
    caches = {}
    for manifest in (OUT / "audio/features").glob("*/source.json"):
        meta = json.loads(manifest.read_text())
        if all(meta["spec"].get(k)==v for k,v in inputs.items()):
            caches[meta["sha256"]] = manifest.parent / "features.pt"
    grids = ((.001,0.),) if profile=="pilot" else tuple(itertools.product((.1,.01,.001,.0001),(0.,.01,.0001)))
    for subset,shots in itertools.product(subsets, shot_counts):
        folder = OUT / "audio" / f"esc-{subset}-{shots}shot-{profile}-0_1_2"
        dest = OUT / "checks/audio" / profile / f"esc-{subset}-{shots}shot"
        with run_lock(dest):
            summary = json.loads((folder / "summary.json").read_text())
            if (summary["subset"],summary["shots"],summary["seeds"],summary["profile"]) != (subset,shots,[0,1,2],profile):
                raise ValueError(f"Unexpected ESC experiment at {folder}")
            with (folder / "per-fold-seed.csv").open(newline="") as stream:
                reported = list(csv.DictReader(stream))
            records = {(r["fold"],r["seed"],r["method"]):r for r in summary["records"]}
            expected = set(itertools.product(range(1,6),range(3),METHODS))
            if (len(reported)!=30 or len(summary["records"])!=30 or set(records)!=expected
                    or {(int(r["fold"]),int(r["seed"]),r["method"]) for r in reported} != expected):
                raise ValueError(f"Incomplete five-fold ESC experiment at {folder}")
            for row in reported:
                record = records[int(row["fold"]),int(row["seed"]),row["method"]]
                if any(str(v)!=row[k] for k,v in record.items()):
                    raise ValueError(f"ESC fold / seed CSV differs from summary at {folder}")
            pool = OUT / "audio/candidates"
            ident = json.loads((pool / reported[0]["candidate"] / "validation.json").read_text())["config"]["data"]
            cache = caches[ident]
            if file_hash(cache) != ident:
                raise ValueError(f"Audio feature checksum changed at {cache}")
            features = torch.load(cache, map_location="cpu", weights_only=True)
            if (features["files"] != list(by_file) or features["categories"] != [r["category"] for r in native]
                    or features["folds"].tolist() != [int(r["fold"]) for r in native]):
                raise ValueError("Cached AudioCLIP identities disagree with the original ESC-50 metadata")
            labels = {maps[subset][k]:i for i,k in enumerate(sorted(maps[subset]))}
            replay, all_options = [], []
            for fold in range(1,6):
                split = fold_members(native, maps[subset], fold, shots)
                if split != json.loads((folder / f"split-{fold}.json").read_text()):
                    raise ValueError(f"ESC waveform membership or order differs at {folder} fold {fold}")
                vectors = {}
                for part in ("validation","test"):
                    ix = [by_file[name] for name in split[part]]
                    vectors[part] = F.normalize(features["x"][ix]), torch.tensor([labels[native[i]["category"]] for i in ix])
                vx, vy = vectors["validation"]
                tx, ty = vectors["test"]
                for seed,method in itertools.product(range(3),METHODS):
                    row = records[fold,seed,method]
                    selected = pool / row["candidate"]
                    base = json.loads((selected / "validation.json").read_text())["config"]
                    if ((base["subset"],base["shots"],base["fold"],base["seed"],base["method"]) != (subset,shots,fold,seed,method)
                            or base["data"]!=ident or base["split"]!=fingerprint(list(split.values()))):
                        raise ValueError(f"ESC checkpoint identities differ in {selected}")
                    options = []
                    for lr,wd in grids:
                        config = dict(base, lr=lr, wd=wd)
                        candidate = pool / fingerprint(config)
                        fit = json.loads((candidate / "validation.json").read_text())
                        weight = torch.load(candidate / "model.pt",map_location="cpu",weights_only=True)
                        val = 100*int(((vx @ weight.T).argmax(1)==vy).sum()) / len(vy)
                        if fit["config"]!=config or not math.isclose(val,fit["validation_pct"],abs_tol=1e-9):
                            raise ValueError(f"ESC validation replay differs at {candidate}")
                        options.append(dict(fold=fold,seed=seed,method=method,candidate=candidate.name,lr=lr,wd=wd,
                                            validation_pct=val,selected_step=fit["selected_step"],selected=candidate==selected))
                    winner = max(options, key=lambda c:c["validation_pct"])
                    if (winner["candidate"]!=selected.name or winner["selected_step"]!=row["selected_step"]
                            or not math.isclose(winner["validation_pct"],row["validation_pct"],abs_tol=1e-9)):
                        raise ValueError(f"ESC validation selection differs at {selected}")
                    weight = torch.load(selected / "model.pt",map_location="cpu",weights_only=True)
                    pred = (tx @ weight.T).argmax(1)
                    correct = int((pred==ty).sum())
                    if (correct!=row["correct"] or len(ty)!=row["n_test"]
                            or not math.isclose(100*correct/len(ty),row["test_pct"],abs_tol=1e-9)):
                        raise ValueError(f"ESC held-out predictions disagree at {selected}")
                    replay.append(dict(**row, checkpoint_sha256=file_hash(selected / "model.pt"),
                                       predictions_sha256=hashlib.sha256(pred.numpy().astype("<i8",copy=False).tobytes()).hexdigest()))
                    all_options.extend(options)
            seed_means = summary["five_fold_means"]
            if (len(seed_means)!=3 or {r["seed"] for r in seed_means}!=set(range(3))
                    or any(not math.isclose(r[m],statistics.mean(v["test_pct"] for v in replay if v["seed"]==r["seed"] and v["method"]==m),
                                            abs_tol=1e-9) for r in seed_means for m in METHODS)):
                raise ValueError(f"ESC fold averages differ at {folder}")
            write_csv(dest / "validation.csv",all_options,list(all_options[0]))
            write_csv(dest / "per-checkpoint.csv",replay,list(replay[0]))
            save_json(dest / "summary.json",dict(subset=subset, shots=shots, profile=profile, feature_sha256=ident,
                      source_sha256=file_hash(folder / "summary.json"), seed_sha256=file_hash(folder / "per-fold-seed.csv"),
                      replay_sha256=file_hash(dest / "per-checkpoint.csv"), grid_sha256=file_hash(dest / "validation.csv"),
                      implementation_sha256=file_hash(Path(__file__)), original_assets=inputs, candidates=len(all_options),
                      checkpoints=len(replay), predictions=sum(r["n_test"] for r in replay)))
            status(f"ESC-{subset} {shots}-shot {profile} replay matched {len(replay)} selections from {len(all_options)} fits")
