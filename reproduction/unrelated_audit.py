"""Verify Table 24 row assignment, three-seed validation selection and held-out prediction vectors."""
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from .audit import predictions
from .common import OUT, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .features import load_features
from .prompts import settings
from .report import write_csv
from .unrelated import completed
from .vision import split_for_seed


def run(shots_list, profile, device_name):
    data, image_info = load_features("sun397","image")
    scene, scene_info = load_features("sun397","text")
    cars, car_info = load_features("stanford_cars","text")
    device = resolve_device(device_name)
    reports = completed(OUT, profile)
    ids = sorted(set(cars["y"].tolist()))
    scene_labels = set(scene["y"].tolist())
    mapping = [dict(class_id=i,car=car_info["config"]["classes"][str(i)],scene=scene_info["config"]["classes"][str(i)]) for i in ids]
    for shots in shots_list:
        folder, summary = reports[shots]
        dest = OUT/"checks/unrelated"/profile/f"{shots}shot"
        with run_lock(dest):
            protocol = summary["protocol"]
            with (folder/"class-assignment.csv").open(newline="") as stream:
                recorded = [dict(class_id=int(r["class_id"]),car=r["car"],scene=r["scene"]) for r in csv.DictReader(stream)]
            if (recorded!=mapping or not set(ids)<=scene_labels or protocol["mapping_fingerprint"]!=fingerprint(mapping)
                    or protocol["car_text_sha256"]!=car_info["sha256"] or protocol["scene_text_sha256"]!=scene_info["sha256"]
                    or protocol["trainer"]["image_sha256"]!=image_info["sha256"]):
                raise ValueError(f"Incorrect Table 24 caption coverage or source in {folder}")
            with (folder/"per-seed.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            with (folder/"validation.csv").open(newline="") as stream:
                grid = list(csv.DictReader(stream))
            if summary.get("validation_sha256",file_hash(folder/"validation.csv"))!=file_hash(folder/"validation.csv"):
                raise ValueError(f"Table 24 validation grid checksum differs at {folder}")
            checks, total = [], 0
            for row in rows:
                arm,seed,prompt = row["arm"],int(row["seed"]),row["prompt"]
                _, val, split_hash = split_for_seed(data,"sun397",shots,seed)
                digest = {"image_only":None,"cars":car_info["sha256"],"scenes":scene_info["sha256"],"scenes_matched":scene_info["sha256"]}[arm]
                options = [v for v in grid if v["arm"]==arm and int(v["seed"])==seed]
                expected = list(settings(profile,prompt))
                if len(options)!=len(expected) or sum(v["selected"]=="True" for v in options)!=1:
                    raise ValueError(f"Incorrect Table 24 search size at {folder} {arm} {seed}")
                for option,values in zip(options,expected):
                    path = OUT/option["candidate"]/"validation.json"
                    saved = json.loads(path.read_text())
                    config = saved["config"]
                    if (fingerprint(config)!=path.parent.name or config["split_sha256"]!=split_hash
                            or protocol["split_sha256"][str(seed)]!=split_hash or config["seed"]!=seed
                            or (arm in ("cars","scenes_matched") and (config.get("text_source")!=arm
                                or config.get("class_assignment")!=fingerprint(mapping)
                                or config.get("experiment_source")!=protocol["implementation"]))
                            or config["image_sha256"]!=image_info["sha256"] or config["text_sha256"]!=digest
                            or tuple(config[k] for k in ("lr","wd","batch_size","learn_scale","alpha","text_shots"))!=values
                            or not math.isclose(saved["validation_pct"],float(option["validation_pct"]),abs_tol=1e-9)):
                        raise ValueError(f"Inconsistent Table 24 candidate at {path}")
                winner = max(options,key=lambda v:float(v["validation_pct"]))
                model = OUT/row["candidate"]/"model.pt"
                selected = json.loads(model.with_name("validation.json").read_text())
                if (winner["candidate"]!=row["candidate"] or winner["selected"]!="True" or file_hash(model)!=row["checkpoint_sha256"]
                        or selected["selected_step"]!=int(row["selected_step"])):
                    raise ValueError(f"Table 24 validation winner differs at {model}")
                weights = torch.load(model,weights_only=True,map_location="cpu")
                vp = predictions(val["x"],weights,device)
                pred = predictions(data["test"]["x"],weights,device)
                correct = int((pred==data["test"]["y"]).sum())
                sha = hashlib.sha256(pred.numpy().astype("<i8",copy=False).tobytes()).hexdigest()
                if (not math.isclose(float(row["validation_pct"]),100*int((vp==val["y"]).sum())/len(vp),abs_tol=1e-9)
                        or sha!=row["prediction_sha256"] or correct!=int(row["correct"]) or len(pred)!=int(row["n_test"])):
                    raise ValueError(f"Table 24 validation or test replay disagrees at {model}")
                checks.append(dict(arm=arm,seed=seed,candidate=row["candidate"],checkpoint_sha256=row["checkpoint_sha256"],
                                   correct=correct,n_test=len(pred),prediction_sha256=sha,validation_options=len(options)))
                total+=len(options)
            if total!=len(grid):
                raise ValueError(f"Unassigned Table 24 validation candidates in {folder}")
            write_csv(dest/"per-checkpoint.csv",checks,list(checks[0]))
            save_json(dest/"summary.json",dict(shots=shots,profile=profile,source_sha256=file_hash(folder/"summary.json"),
                      grid_sha256=file_hash(folder/"validation.csv"),replay_sha256=file_hash(dest/"per-checkpoint.csv"),
                      implementation_sha256=file_hash(Path(__file__)),checkpoints=len(checks),validation_options=total,
                      predictions=sum(r["n_test"] for r in checks)))
            status(f"Table 24 {shots}-shot {profile} matched all four arms, {len(checks)} checkpoints")
