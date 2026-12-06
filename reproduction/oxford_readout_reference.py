"""Compare the Oxford Pets Table 1 readouts to the supervised full-data DINOv2-B/14 heads in Table 13."""
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from .audit import predictions
from .backbones import REFERENCE, published
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .coverage import PROBE_METHODS
from .prompts import settings
from .report import write_csv
from .table1_pairs import digest, paired_interval, read_csv


def run():
    ds, encoder = "oxford_pets","dinov2_b14"
    source = OUT/"backbones"/encoder/ds/"-1shot-pilot-1_2_3"
    a = OUT/"table1-readout"/ds
    dest = a/"table13"
    with run_lock(dest):
        study = json.loads((a/"summary.json").read_text())
        if any(file_hash(a/p)!=study["files"][p] for p in ("items.json","raw.npz","predictions.csv")):
            raise ValueError("The Table 1 readout evidence has changed")
        ref = json.loads((source/"summary.json").read_text())
        manifest = OUT/ref["feature_manifest"]
        if ref["feature_sha256"]!=file_hash(manifest) or ref["reference_sha256"]!=file_hash(REFERENCE):
            raise ValueError("Table 13 feature or paper identity differs")
        metadata = json.loads(manifest.read_text())
        roster = json.loads((a/"items.json").read_text())
        tensors = {}
        with np.load(a/"raw.npz") as raw:
            for part in ("train","val","test"):
                path = manifest.parent/(part+".pt")
                if file_hash(path)!=metadata["split_sha256"][part]:
                    raise ValueError(f"Changed supervised image features at {path}")
                tensors[part] = torch.load(path,weights_only=True,map_location="cpu",mmap=True)
                if (tensors[part]["paths"] != roster[part]["items"] or tensors[part]["y"].tolist()!=roster[part]["labels"]):
                    raise ValueError("Table 1 and 13 Oxford Pets image rosters differ")
                np.testing.assert_array_equal(tensors[part]["x"].numpy(),raw["x_"+part])
        runs = read_csv(source/"per-seed.csv")
        trials = read_csv(source/"validation.csv")
        keys = {(r["method"],int(r["seed"])) for r in runs}
        if keys != set(itertools.product(PROBE_METHODS,(1,2,3))) or len(runs)!=len(trials) or len(runs)!=9:
            raise ValueError("Expected nine fixed-settings Table 13 heads on the full dataset")
        results = {}
        by_seed = []
        for row in runs:
            folder = OUT/row["candidate"]
            fit = json.loads((folder/"validation.json").read_text())
            c,method,seed = fit["config"],row["method"],int(row["seed"])
            grid = [r for r in trials if (r["method"],int(r["seed"]))==(method,seed)]
            hp = tuple(c[k] for k in ("lr","wd","batch_size","learn_scale","alpha","text_shots"))
            if (fingerprint(c)!=folder.name or (c["dataset"],c["image_backbone"],c["method"],c["seed"],c["shots"],c["split_sha256"])!=
                    (ds,encoder,method,seed,-1,"full") or c["image_sha256"]!=ref["feature_sha256"] or
                    c["text_sha256"] != (ref["text_sha256"] if method!="unimodal" else None) or len(grid)!=1 or
                    grid[0]["candidate"]!=row["candidate"] or grid[0]["selected"]!="True" or list(settings("pilot",row["prompt"]))!=[hp]
                    or file_hash(folder/"model.pt")!=row["checkpoint_sha256"]):
                raise ValueError(f"Supervised full-data checkpoint differs at {folder}")
            device = resolve_device("cpu" if c["environment"]["device"]=="cpu" else "cuda")
            if c["environment"]!=environment(device):
                raise ValueError("The Table 13 replay requires the original device")
            weights = torch.load(folder/"model.pt",weights_only=True,map_location="cpu")
            for part,score_key in (("val","validation_pct"),("test","test_pct")):
                pred = predictions(tensors[part]["x"],weights,device)
                pct = 100*float((pred==tensors[part]["y"]).double().mean())
                if (abs(pct-float(row[score_key]))>1e-9 or (part=="test" and digest(pred.numpy())!=row["prediction_sha256"])
                        or (part=="val" and abs(pct-fit["validation_pct"])>1e-9)):
                    raise ValueError(f"Historical supervised {part} results differ at {folder}")
                results[part,method,seed] = pred
            by_seed.append(dict(method=method,seed=seed,validation_pct=row["validation_pct"],test_pct=row["test_pct"],
                                correct=row["correct"],checkpoint_sha256=row["checkpoint_sha256"],prediction_sha256=row["prediction_sha256"]))
        original = [r for r in read_csv(a/"predictions.csv") if r["split"]=="test"]
        by_arm = {}
        testy = tensors["test"]["y"].numpy()
        for arm in ("uml","raw","uml_raw"):
            correct = []
            for seed in (0,1,2):
                ordered = [r for r in original if int(r["seed"])==seed]
                if [r["item"] for r in ordered]!=tensors["test"]["paths"]:
                    raise ValueError("Table 1 test predictions have a different image order")
                correct.append(np.array([int(r[arm]) for r in ordered])==testy)
            by_arm[arm]=np.mean(correct,axis=0)
        comparison = []
        refs = published(encoder,ds)
        for m in PROBE_METHODS:
            correct = np.mean([results["test",m,s].numpy()==testy for s in (1,2,3)],axis=0)
            table, paper = refs[-1,m]
            if table!=13:
                raise ValueError("Unexpected comparison table")
            for arm,by_image in by_arm.items():
                diff = by_image-correct
                lo,hi = paired_interval(diff[None,:])
                comparison.append(dict(table1_arm=arm,table13_arm=m,paper_table13_pct=paper,local_table13_pct=100*float(correct.mean()),
                                  local_table1_pct=100*float(by_image.mean()),gain_pp=100*float(diff.mean()),lower_pp=lo,upper_pp=hi))
        write_csv(dest/"per-seed.csv",by_seed,list(by_seed[0]))
        write_csv(dest/"comparison.csv",comparison,list(comparison[0]))
        save_tensor(dest/"decisions.pt",dict(val_paths=tensors["val"]["paths"],test_paths=tensors["test"]["paths"],
                    val_labels=tensors["val"]["y"],test_labels=tensors["test"]["y"],vectors={"-".join(map(str,k)):v for k,v in results.items()}))
        save_json(dest/"summary.json",dict(source_sha256=file_hash(source/"summary.json"),readout_sha256=file_hash(a/"summary.json"),
                  manifest_sha256=file_hash(manifest),identical_class_token_vectors=sum(len(v["x"]) for v in tensors.values()),
                  dimensions=tensors["train"]["x"].shape[1],checked_table13_test_decisions=9*len(testy),
                  table1_seeds=[0,1,2],table13_seeds=[1,2,3],profile="fixed settings",implementation_sha256=file_hash(Path(__file__)),
                  interval="Average each protocol over its own training seeds before the paired resampling of images.",
                  files={p:file_hash(dest/p) for p in ("per-seed.csv","comparison.csv","decisions.pt")},comparisons=comparison))
        status(f"Replayed all nine supervised Table 13 classifiers on the same {len(testy)} Oxford Pets images")
