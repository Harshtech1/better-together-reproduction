"""Pair raw and unit-normalized native CLIP heads across the released validation search."""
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
from .native_clip_normalization import read_rows
from .report import write_csv
from .table1_pairs import paired_interval


DEST = OUT / "native-clip-normalization" / "validation-grid"


def run_cell(dataset, encoder, shots):
    folder = DEST / encoder / dataset / f"{shots}shot"
    audit = output_folder(dataset, encoder, shots, "paper", "original")
    original = OUT / "aligned" / encoder / dataset / f"{shots}shot-paper-1_2_3"
    checked = json.loads((audit/"summary.json").read_text())
    source = json.loads((original/"summary.json").read_text())
    if (checked["validation_candidates"] != 378 or checked["source_sha256"] != file_hash(original/"summary.json")
            or any(file_hash(audit/p)!=h for p,h in checked["evidence_sha256"].items())):
        raise ValueError("The paired normalization search requires all original validation candidates")
    identity = dict(audit=file_hash(audit/"summary.json"), implementation=file_hash(Path(__file__)))
    with run_lock(folder):
        design = dict(raw_grid=identity["audit"],seed_roster=[1,2,3],settings=378,
                      prior_results="The original raw grid and the fixed-settings normalization study informed this sensitivity analysis.",
                      intervention="Unit-normalize the original image and caption features. Keep each candidate's original training runtime, minibatches and optimizer.",
                      selection="Within each method and seed, independently select the first maximum validation count in the original grid order.",
                      known_normalization_study=file_hash(OUT/"native-clip-normalization/design.json"))
        registration = folder/"design.json"
        if registration.is_file():
            recorded = json.loads(registration.read_text())
            if any(recorded.get(k)!=v for k,v in design.items()):
                raise ValueError("The native normalization grid or reference cohort changed")
        else:
            save_json(registration,dict(design,utc=datetime.now(timezone.utc).isoformat()))
        identity["registration"] = file_hash(registration)
        marker = folder / "summary.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved["identity"]==identity and all(file_hash(folder/p)==h for p,h in saved["files"].items()):
                return
        data,_ = feature_inputs(dataset,encoder,source)
        normalized = {p:dict(v,x=F.normalize(v["x"].float())) for p,v in data.items()}
        truth = data["test"]["y"]
        archived = read_rows(audit/"validation.csv")
        references = {(int(r["seed"]),r["method"]):r for r in read_rows(audit/"per-checkpoint.csv")}
        validation, runs, predictions = [], [], {}
        for seed in (1,2,3):
            tr, va, split = vision.split_for_seed(normalized,dataset,shots,seed)
            for arm in aligned.METHODS:
                candidates = [r for r in archived if int(r["seed"])==seed and r["method"]==arm]
                grid = list(aligned.settings("paper",arm!="unimodal"))
                listed = [(float(r["lr"]),float(r["wd"]),float(r["alpha"]),r["text_shots"]) for r in candidates]
                if listed!=grid:
                    raise ValueError("The original and normalized searches require the same ordered optimizer grid")
                fitted = []
                for row in candidates:
                    raw = OUT / "aligned/candidates" / row["candidate"]
                    reference = json.loads((raw/"validation.json").read_text())
                    cfg = reference["config"]
                    device = resolve_device("cpu" if cfg["environment"]["device"]=="cpu" else "cuda")
                    if (fingerprint(cfg)!=raw.name or cfg["environment"]!=environment(device) or cfg["split_sha256"]!=split
                            or cfg["trainer"]!=file_hash(Path(vision.__file__)) or cfg["features"]!=checked["features"]
                            or cfg["seed"]!=seed or cfg["method"]!=arm or abs(reference["validation_pct"]-float(row["validation_pct"]))>1e-9):
                        raise ValueError("A native raw search candidate differs from the audited cohort")
                    cfg = dict(cfg,feature_norm="unit",normalization_grid=identity["audit"])
                    path = DEST / "candidates" / fingerprint(cfg)
                    fit = vision.fit(cfg,tr,va,normalized["text"] if arm!="unimodal" else None,device,path)
                    model = vision.make_probe(cfg,device)
                    model.load_state_dict(torch.load(path/"model.pt",weights_only=True,map_location=device))
                    pred, score = vision.classify(model,va,device)
                    if fit["config"]!=cfg or abs(score-fit["validation_pct"])>1e-9:
                        raise ValueError("A normalized validation candidate failed independent replay")
                    fitted.append((int((pred==va["y"]).sum()),path,fit,device))
                    validation.append(dict(seed=seed,method=arm,raw_candidate=raw.name,unit_candidate=path.name,lr=cfg["lr"],
                                           wd=cfg["wd"],alpha=cfg["alpha"],text_shots=cfg["text_shots"],
                                           raw_validation_pct=float(row["validation_pct"]),unit_validation_pct=score,
                                           unit_validation_sha256=prediction_hash(pred)))
                _, unit_path, unit_fit, unit_device = max(fitted,key=lambda choice:choice[0])
                raw_record = references[seed,arm]
                raw_path = OUT / "aligned/candidates" / raw_record["candidate"]
                raw_fit = json.loads((raw_path/"validation.json").read_text())
                raw_device = resolve_device("cpu" if raw_record["trained_device"]=="cpu" else "cuda")
                for mode,path,fit,device,test in (("raw",raw_path,raw_fit,raw_device,data["test"]),
                                                  ("unit",unit_path,unit_fit,unit_device,normalized["test"])):
                    model = vision.make_probe(fit["config"],device)
                    model.load_state_dict(torch.load(path/"model.pt",weights_only=True,map_location=device))
                    pred, pct = vision.classify(model,test,device)
                    digest = prediction_hash(pred)
                    if mode=="raw" and (digest!=raw_record["predictions_sha256"] or file_hash(path/"model.pt")!=raw_record["checkpoint_sha256"]):
                        raise ValueError("Raw held-out predictions differ from the original independently selected classifier")
                    predictions[f"{seed}/{arm}/{mode}"] = pred.to(torch.int16)
                    runs.append(dict(seed=seed,method=arm,normalization=mode,validation_pct=fit["validation_pct"],
                                     test_pct=pct,correct=int((pred==truth).sum()),total=len(pred),
                                     selected_step=fit["selected_step"],candidate=path.relative_to(OUT).as_posix(),
                                     checkpoint_sha256=file_hash(path/"model.pt"),predictions_sha256=digest))
                save_json(folder/"progress.json",dict(seed=seed,method=arm,normalized_candidates=len(validation),total=378))
                status(f"Normalized {dataset} {encoder} {shots}-shot validation grid: {len(validation)}/378 candidates")
        contrasts = []
        for arm in aligned.METHODS:
            raw, unit = [torch.stack([predictions[f"{s}/{arm}/{m}"]==truth for s in (1,2,3)]).double() for m in ("raw","unit")]
            difference = unit-raw
            lo,hi = paired_interval(difference.numpy())
            contrasts.append(dict(method=arm,raw_pct=float(raw.mean())*100,unit_pct=float(unit.mean())*100,
                                  paper_pct=aligned.reference(encoder,dataset,shots,arm),gain_pp=float(difference.mean())*100,
                                  lower_pp=lo,upper_pp=hi))
        write_csv(folder/"validation.csv",validation,list(validation[0]))
        write_csv(folder/"per-run.csv",runs,list(runs[0]))
        write_csv(folder/"comparison.csv",contrasts,list(contrasts[0]))
        save_tensor(folder/"decisions.pt",dict(paths=data["test"]["paths"],y=truth,predictions=predictions))
        files=("validation.csv","per-run.csv","comparison.csv","decisions.pt")
        save_json(marker,dict(identity=identity,shots=shots,dataset=dataset,encoder=encoder,validation_candidates=378,
                              seed_pairs=9,comparisons=contrasts,files={p:file_hash(folder/p) for p in files}))


def run(datasets, encoders, shots):
    torch.set_num_threads(1)
    for k,ds,enc in itertools.product(shots,datasets,encoders):
        run_cell(ds,enc,k)
        from .report import report
        report()
