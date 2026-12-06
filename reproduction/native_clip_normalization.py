"""Test the Oxford feature-normalization finding across the native Tables 22 and 23 cohorts."""
import csv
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
from .coverage import PUBLIC_VISION, CLIP_ENCODERS, CLIP_SHOTS
from .report import write_csv
from .table1_pairs import paired_interval
from . import vit_normalization_control as oxford


DEST = OUT / "native-clip-normalization"


def register():
    marker = DEST / "design.json"
    lock = dict(development_sha256=file_hash(oxford.DEST/"summary.json"),
                datasets=[d for d in PUBLIC_VISION if d!="oxford_pets"], encoders=list(CLIP_ENCODERS),
                primary="One shot, ordinary UML. Compare the mean absolute accuracy gap to the published figure before and after normalizing, separately per encoder. Give each of the other eight datasets equal weight.",
                uncertainty="Paired differences across the eight datasets. Three original training seeds per dataset.",
                other="All three heads and all five original shot counts are reported, including negative changes.",
                settings="Use the original fixed optimizer, original device and matched seed batches. Normalize each image and caption vector to unit length. Raw checkpoints and predictions come from the independent native replay.")
    with run_lock(DEST):
        if marker.is_file():
            old = json.loads(marker.read_text())
            if any(old.get(k)!=v for k,v in lock.items()):
                raise ValueError("The cross-dataset normalization comparison changed")
        else:
            save_json(marker,dict(lock,utc=datetime.now(timezone.utc).isoformat()))
    return file_hash(marker)


def result_folder(root, dataset, encoder, shots):
    if (dataset,encoder,shots)==("oxford_pets","clip_vit_b16",1):
        return root / "imagenet-vitb16/oxford-normalization"
    return root / "native-clip-normalization" / encoder / dataset / f"{shots}shot"


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def run_cell(dataset, encoder, k, registration):
    if (dataset,encoder,k)==("oxford_pets","clip_vit_b16",1):
        return
    dest = result_folder(OUT,dataset,encoder,k)
    source = OUT / "aligned" / encoder / dataset / f"{k}shot-pilot-1_2_3"
    audit = output_folder(dataset,encoder,k,"pilot","original")
    with run_lock(dest):
        summary = json.loads((source/"summary.json").read_text())
        checked = json.loads((audit/"summary.json").read_text())
        identity = dict(registration=registration, native=file_hash(audit/"summary.json"), code=file_hash(Path(__file__)))
        marker = dest/"summary.json"
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["identity"] == identity and all(file_hash(dest/p)==h for p,h in old["files"].items()):
                return
        if (checked["source_sha256"]!=file_hash(source/"summary.json") or checked["checkpoints"]!=9 or
                any(file_hash(audit/p)!=h for p,h in checked["evidence_sha256"].items())):
            raise ValueError("The native comparison requires the original three-seed checkpoint replay")
        tensors, _ = feature_inputs(dataset,encoder,summary)
        original = {(int(r["seed"]),r["method"]):r for r in read_rows(audit/"per-checkpoint.csv")}
        if len(original)!=9:
            raise ValueError("Missing native checkpoint")
        norm = {part:dict(v,x=F.normalize(v["x"].float())) for part,v in tensors.items()}
        truth = tensors["test"]["y"]
        rows, decisions = [], {}
        for seed in (1,2,3):
            tr,va,split = vision.split_for_seed(norm,dataset,k,seed)
            for arm in aligned.METHODS:
                ref = original[seed,arm]
                folder = OUT / "aligned/candidates" / ref["candidate"]
                cfg = json.loads((folder/"validation.json").read_text())["config"]
                device = resolve_device("cpu" if ref["trained_device"]=="cpu" else "cuda")
                if (cfg["environment"]!=environment(device) or cfg["trainer"]!=file_hash(Path(vision.__file__)) or
                        cfg["split_sha256"]!=split or file_hash(folder/"model.pt")!=ref["checkpoint_sha256"]):
                    raise ValueError("The native and normalized heads require identical settings and support")
                updated = dict(cfg,feature_norm="unit",study=registration)
                candidate = DEST / "candidates" / fingerprint(updated)
                fit = vision.fit(updated,tr,va,norm["text"] if arm!="unimodal" else None,device,candidate)
                model = vision.make_probe(cfg,device)
                for label, path, data in (("raw",folder,tensors),("unit",candidate,norm)):
                    weight_path = path/"model.pt"
                    model.load_state_dict(torch.load(weight_path,weights_only=True,map_location=device))
                    pred, pct = vision.classify(model,data["test"],device)
                    digest = prediction_hash(pred)
                    if label=="raw" and digest!=ref["predictions_sha256"]:
                        raise ValueError("Native predictions differ from the independent replay")
                    if label=="unit" and abs(vision.classify(model,va,device)[1]-fit["validation_pct"])>1e-9:
                        raise ValueError("The normalized validation winner failed replay")
                    decisions[f"{seed}/{arm}/{label}"] = pred.to(torch.int16)
                    rows.append(dict(seed=seed,method=arm,normalization=label,test_pct=pct,
                                     correct=int((pred==truth).sum()),total=len(pred),predictions_sha256=digest,
                                     checkpoint_sha256=file_hash(weight_path),candidate=path.relative_to(OUT).as_posix()))
        arms = []
        for arm in aligned.METHODS:
            hits = {label:torch.stack([decisions[f"{s}/{arm}/{label}"]==truth for s in (1,2,3)]) for label in ("raw","unit")}
            delta = hits["unit"].double()-hits["raw"].double()
            lo,hi = paired_interval(delta.numpy())
            arms.append(dict(method=arm,raw_pct=100*float(hits["raw"].double().mean()),unit_pct=100*float(hits["unit"].double().mean()),
                             gain_pp=100*float(delta.mean()),lower_pp=lo,upper_pp=hi,paper_pct=aligned.reference(encoder,dataset,k,arm)))
        write_csv(dest/"comparison.csv",arms,list(arms[0]))
        write_csv(dest/"per-run.csv",rows,list(rows[0]))
        save_tensor(dest/"decisions.pt",dict(images=tensors["test"]["paths"],y=truth,predictions=decisions))
        files = ("comparison.csv","per-run.csv","decisions.pt")
        save_json(marker,dict(identity=identity,profile="pilot",dataset=dataset,encoder=encoder,shots=k,seeds=[1,2,3],
                              comparisons=arms,files={p:file_hash(dest/p) for p in files}))
        status(f"Normalized {dataset} {encoder} {k}-shot: ordinary UML {arms[1]['raw_pct']:.2f}% to {arms[1]['unit_pct']:.2f}%")


def run(datasets, encoders, shots):
    from .native_clip_normalization_report import report_lines
    torch.set_num_threads(2)
    registration = register()
    for k, dataset, encoder in itertools.product(shots,datasets,encoders):
        run_cell(dataset,encoder,k,registration)
        report_lines(OUT)
    from .report import report
    report()
