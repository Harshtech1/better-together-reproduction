"""Separate image and caption normalization on the original three one-shot Oxford Pets splits."""
import csv
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F

from . import vision, vit_normalization_control as source
from .audio_prototypes import prediction_hash
from .clip_fewshot_audit import feature_inputs
from .common import environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor
from .report import write_csv
from .table1_pairs import paired_interval


DEST = source.DEST / "components"
ARMS = ("uml", "uml_init")
MODES = ("raw", "image", "caption", "unit")


def run():
    device = resolve_device("cuda")
    torch.set_num_threads(2)
    parent = source.DEST / "summary.json"
    original = json.loads(parent.read_text())
    if original["original_matching_fits"] != 9 or any(file_hash(source.DEST/p)!=h for p,h in original["files"].items()):
        raise ValueError("The native Oxford endpoints differ from the verified isolation experiment")
    with run_lock(DEST):
        design = dict(source_sha256=file_hash(parent), methods=list(ARMS), seeds=[1,2,3], dataset="oxford_pets", shots=1,
                      observations_known="Raw and jointly normalized Oxford outcomes were known before fitting either partial condition.",
                      treatments="Independently set image and caption vectors to unit length or retain their raw values.",
                      primary="Ordinary UML. Estimate the separate effects at both levels of the other input, plus the paired interaction.",
                      control="Replay both previously measured endpoints, then repeat test scoring with the other image scale for each fixed head.",
                      uncertainty="Paired bootstrap of 3,669 held-out images, averaging the three seeds within image.")
        design_path = DEST / "design.json"
        if design_path.is_file():
            old = json.loads(design_path.read_text())
            if any(old.get(key)!=value for key,value in design.items()):
                raise ValueError("The Oxford normalization component study changed")
        else:
            save_json(design_path,dict(design,utc=datetime.now(timezone.utc).isoformat()))
        identity = dict(registration=file_hash(design_path), implementation=file_hash(Path(__file__)))
        marker = DEST / "summary.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved["identity"] == identity and all(file_hash(DEST/p) == h for p,h in saved["files"].items()):
                return
        metadata = json.loads((source.SOURCE / "summary.json").read_text())
        raw, _ = feature_inputs("oxford_pets", "clip_vit_b16", metadata)
        unit = {p:dict(v, x=F.normalize(v["x"].float())) for p,v in raw.items()}
        with (source.DEST / "per-run.csv").open(newline="") as stream:
            references = {(int(r["seed"]),r["method"],r["normalization"]):r for r in csv.DictReader(stream)}
        rows, predictions = [], {}
        truth = raw["test"]["y"]
        for seed,arm,mode in itertools.product((1,2,3), ARMS, MODES):
            image_values = unit if mode in ("image", "unit") else raw
            text_values = unit if mode in ("caption", "unit") else raw
            tr,va,split = vision.split_for_seed(image_values,"oxford_pets",1,seed)
            baseline = references[seed,arm,"raw"]
            directory = source.DEST / "candidates" / baseline["candidate"]
            cfg = json.loads((directory / "validation.json").read_text())["config"]
            if cfg["split_sha256"]!=split or cfg["trainer"]!=file_hash(Path(vision.__file__)) or cfg["environment"]!=environment(device):
                raise ValueError("Component arms require the original runtime, support and trainer")
            if mode in ("raw","unit"):
                ref = references[seed,arm,mode]
                path = source.DEST / "candidates" / ref["candidate"]
                fit = json.loads((path / "validation.json").read_text())
                if file_hash(path/"model.pt")!=ref["checkpoint_sha256"]:
                    raise ValueError("The reference normalization endpoint changed")
            else:
                cfg = dict(cfg, feature_norm=mode, study=identity["registration"])
                path = DEST / "candidates" / fingerprint(cfg)
                fit = vision.fit(cfg,tr,va,text_values["text"],device,path)
            model = vision.make_probe(fit["config"],device)
            model.load_state_dict(torch.load(path/"model.pt",weights_only=True,map_location=device))
            if abs(vision.classify(model, va, device)[1]-fit["validation_pct"])>1e-10:
                raise ValueError("The validation accuracy differs from the selected component checkpoint")
            pred,acc = vision.classify(model,image_values["test"],device)
            digest = prediction_hash(pred)
            if mode in ("raw","unit") and digest!=ref["predictions_sha256"]:
                raise ValueError("A previously measured endpoint disagrees on held-out predictions")
            other = raw if image_values is unit else unit
            alternate, _ = vision.classify(model,other["test"],device)
            predictions[f"{seed}/{arm}/{mode}"] = pred.to(torch.int16)
            rows.append(dict(seed=seed,method=arm,normalization=mode,validation_pct=fit["validation_pct"],selected_step=fit["selected_step"],
                             test_pct=acc,correct=int((pred==truth).sum()),images=len(truth),other_test_scale_changes=int((pred!=alternate).sum()),
                             predictions_sha256=digest,checkpoint_sha256=file_hash(path/"model.pt"),candidate=path.relative_to(source.DEST).as_posix()))
        comparisons, events = [], []
        for arm in ARMS:
            hits = {m:torch.stack([predictions[f"{s}/{arm}/{m}"]==truth for s in (1,2,3)]).double() for m in MODES}
            for mode in MODES:
                comparisons.append(dict(method=arm, normalization=mode, test_pct=100*float(hits[mode].mean())))
            effects = {"image_with_raw_captions":hits["image"]-hits["raw"], "caption_with_raw_images":hits["caption"]-hits["raw"],
                       "image_with_unit_captions":hits["unit"]-hits["caption"], "caption_with_unit_images":hits["unit"]-hits["image"],
                       "interaction":hits["unit"]-hits["image"]-hits["caption"]+hits["raw"]}
            for label, delta in effects.items():
                lo,hi = paired_interval(delta.numpy())
                events.append(dict(method=arm,effect=label,gain_pp=100*float(delta.mean()),lower_pp=lo,upper_pp=hi))
        write_csv(DEST/"per-run.csv",rows,list(rows[0]))
        write_csv(DEST/"accuracy.csv",comparisons,list(comparisons[0]))
        write_csv(DEST/"contrasts.csv",events,list(events[0]))
        save_tensor(DEST/"decisions.pt",dict(images=raw["test"]["paths"],y=truth,predictions=predictions))
        files=("per-run.csv","accuracy.csv","contrasts.csv","decisions.pt")
        save_json(marker,dict(identity=identity,source_sha256=file_hash(parent),comparisons=comparisons,effects=events,
                              test_scale_changes=sum(r["other_test_scale_changes"] for r in rows),test_scale_decisions=len(rows)*len(truth),
                              files={p:file_hash(DEST/p) for p in files}))
