"""Apply the prespecified support-prototype readout to both aligned one-shot CLIP encoders."""
import csv
import json
from pathlib import Path

import torch

from . import prototypes, vision
from .aligned import METHODS
from .audio_prototypes import prediction_hash, write_predictions
from .clip_fewshot_audit import feature_inputs
from .clip_fewshot_report import completed as baseline_cells
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .report import write_csv


PROTOCOL = Path(__file__).with_name("clip_prototype_trial.json")


def fit_cell(dataset, encoder, audit, baseline_folder, plan):
    root = OUT/"clip-prototypes"/encoder/dataset
    audit_hash = file_hash(baseline_folder/"summary.json")
    inputs = dict(dataset=dataset, encoder=encoder, baseline_sha256=audit_hash, protocol_sha256=file_hash(PROTOCOL),
                  implementation_sha256=file_hash(Path(__file__)), seeds=plan["seeds"], profile=plan["profile"], shots=plan["shots"])
    with run_lock(root):
        prior = root/"summary.json"
        if prior.is_file():
            old = json.loads(prior.read_text())
            if old["inputs"] == inputs and all(file_hash(root/k)==v for k,v in old["evidence_sha256"].items()):
                return
        obs = json.loads((OUT/"aligned"/encoder/dataset/"1shot-pilot-1_2_3/summary.json").read_text())
        data, features = feature_inputs(dataset, encoder, obs)
        classes = len(features["config"]["classes"])
        query = data["test"]
        with (baseline_folder/"per-checkpoint.csv").open(newline="") as f:
            checkpoints = {(int(r["seed"]),r["method"]):r for r in csv.DictReader(f)}
        if len(checkpoints)!=9 or features["sha256"]!=audit["features"]:
            raise ValueError("The CLIP checkpoint or feature roster differs from the baseline audit")
        seed_rows, item_rows = [], []
        for seed in plan["seeds"]:
            support, _, split_id = vision.split_for_seed(data, dataset, 1, seed)
            if split_id!=audit["split_sha256"][str(seed)] or not torch.equal(support["y"].bincount(),torch.ones(classes,dtype=torch.long)):
                raise ValueError("CLIP prototype support differs from the official one-shot split")
            center, centroids = prototypes.fit_centroids(support, classes)
            models = {}
            for arm in METHODS:
                base = checkpoints[seed,arm]
                checkpoint = OUT/"aligned/candidates"/base["candidate"]
                cfg = json.loads((checkpoint/"validation.json").read_text())["config"]
                device = resolve_device("cpu" if base["trained_device"]=="cpu" else "cuda")
                if (cfg["environment"]!=environment(device) or base["trained_device"]!=base["replay_device"]
                        or fingerprint(cfg)!=checkpoint.name or cfg["split_sha256"]!=split_id
                        or (cfg["aligned_encoder"],cfg["method"],cfg["seed"])!=(encoder,arm,seed)
                        or file_hash(checkpoint/"model.pt")!=base["checkpoint_sha256"]):
                    raise ValueError(f"Missing original CLIP classifier or runtime at {checkpoint}")
                model = vision.make_probe(cfg, device).eval()
                model.load_state_dict(torch.load(checkpoint/"model.pt", map_location=device, weights_only=True))
                models[arm] = model
            results = prototypes.predict(query["x"], center, centroids, models, device)
            for arm, pred in results.items():
                parent = checkpoints.get((seed,arm.removesuffix("_prototype")), {})
                sha = prediction_hash(pred)
                correct = int((pred==query["y"]).sum())
                if arm in METHODS and (sha!=parent["predictions_sha256"] or correct!=int(parent["correct"])):
                    raise ValueError(f"Original CLIP predictions changed for {dataset}, {encoder}, seed {seed}, {arm}")
                seed_rows.append(dict(seed=seed, arm=arm, correct=correct, n_test=len(pred), accuracy=100*correct/len(pred),
                                      candidate=parent.get("candidate",""), checkpoint_sha256=parent.get("checkpoint_sha256",""),
                                      predictions_sha256=sha, support_sha256=split_id))
            lists = {k:p.tolist() for k,p in results.items()}
            item_rows.extend(dict(image=path, label=label, seed=seed, **{k:p[i] for k,p in lists.items()})
                             for i,(path,label) in enumerate(zip(query["paths"],query["y"].tolist(),strict=True)))
        write_csv(root/"per-seed.csv", seed_rows, list(seed_rows[0]))
        write_predictions(root/"predictions.csv.gz", item_rows)
        save_json(prior, dict(inputs=inputs, images=len(query["y"]), predictions=7*len(item_rows),
                              verified_baseline_predictions=3*len(item_rows),
                              evidence_sha256={k:file_hash(root/k) for k in ("per-seed.csv","predictions.csv.gz")}))
        status(f"{encoder} {dataset} scored all seven one-shot readouts on {len(query['y']):,} images across three seeds")


def run():
    plan = json.loads(PROTOCOL.read_text())
    if plan["readout_protocol_sha256"]!=file_hash(prototypes.PROTOCOL) or plan["readout_source_sha256"]!=file_hash(Path(prototypes.__file__)):
        raise ValueError("The original support-prototype intervention changed")
    cells = baseline_cells(OUT, plan["profile"])
    for dataset in plan["datasets"]:
        for encoder in plan["encoders"]:
            audit, folder = cells[encoder,plan["shots"],dataset]
            fit_cell(dataset, encoder, audit, folder, plan)
    from .clip_prototype_report import report_lines
    report_lines(OUT)
