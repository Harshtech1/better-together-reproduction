"""Isolate the OpenLLaMA training loss from the additional acoustic projection in Figure 6."""
import csv
import gzip
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import torch

from . import vision
from .audio import class_maps
from .audio_audit import fold_members
from .audio_figure_audit import caches
from .audio_prototypes import bootstrap_classes, prediction_hash, write_predictions
from .audit import predictions
from .common import OUT, environment, file_hash, fingerprint, run_lock, save_json, status
from .report import write_csv


PROTOCOL = Path(__file__).with_name("audio_capacity_trial.json")


def run():
    name = "esc-27-1shot"
    source = OUT/"checks/figure6/pilot"/name
    dest = OUT/"audio-capacity"/name
    device = torch.device("cpu")
    with run_lock(dest):
        plan = json.loads(PROTOCOL.read_text())
        if plan["trainer_sha256"] != file_hash(Path(vision.__file__)):
            raise ValueError("The matched capacity diagnostic requires the original optimizer and model builder")
        audit = json.loads((source/"summary.json").read_text())
        if audit["checkpoints"] != 45 or any(file_hash(source/p)!=d for p,d in audit["evidence_sha256"].items()):
            raise ValueError("The audited one-shot ESC-27 Figure 6 baselines changed")
        with (source/"per-checkpoint.csv").open(newline="") as stream:
            original = {(int(r["fold"]),int(r["seed"])):r for r in csv.DictReader(stream) if r["method"]=="uml"}
        if len(original)!=15:
            raise ValueError("The capacity trial needs 15 original randomly initialized UML classifiers")
        with gzip.open(source/"predictions.csv.gz","rt",newline="") as stream:
            baseline = {(int(r["train_fold"]),int(r["seed"]),r["file"]):r for r in csv.DictReader(stream)}
        pool = OUT/"audio-unaligned/candidates"
        parent = json.loads((pool/original[1,0]["candidate"]/"validation.json").read_text())["config"]
        features,metadata,evidence = caches(parent["audio_sha256"],parent["text_sha256"])
        indices = {r["filename"]:i for i,r in enumerate(metadata)}
        mapping = class_maps()[27]
        categories = {mapping[k]:i for i,k in enumerate(sorted(mapping))}
        metrics, output = [], []
        for fold in range(1,6):
            files = fold_members(metadata,mapping,fold,1)
            parts = {}
            for kind, names in files.items():
                ix = [indices[f] for f in names]
                parts[kind] = dict(x=features[ix],y=torch.tensor([categories[metadata[i]["category"]] for i in ix]))
            for seed in range(3):
                ref = original[fold,seed]
                folder = pool/ref["candidate"]
                prior = json.loads((folder/"validation.json").read_text())["config"]
                if (fingerprint(prior)!=folder.name or prior["split"]!=fingerprint(list(files.values())) or prior["method"]!="uml"
                        or prior["trainer"]!=plan["trainer_sha256"] or prior["implementation"]!=plan["baseline_source_sha256"]
                        or prior["environment"]!=environment(device) or prior["audio_sha256"]!=parent["audio_sha256"]
                        or prior["text_sha256"]!=parent["text_sha256"] or file_hash(folder/"model.pt")!=ref["checkpoint_sha256"]):
                    raise ValueError(f"Unaligned UML input or training identity differs for {folder}")
                control = dict(prior,method="capacity_control",alpha=0.,text_shots="none",text_sha256=None)
                control_dir = dest/"candidates"/fingerprint(control)
                initial = vision.make_probe(prior,device).state_dict()
                matched = vision.make_probe(control,device).state_dict()
                if set(initial)!=set(matched) or any(not torch.equal(initial[k],matched[k]) for k in initial):
                    raise ValueError("The two projection and classifier initializations differ")
                result = vision.fit(control,parts["train"],parts["validation"],None,device,control_dir)
                state = torch.load(control_dir/"model.pt",map_location="cpu",weights_only=True)
                v = predictions(parts["validation"]["x"],state,device)
                if (result["config"]!=control or not math.isclose(100*int((v==parts["validation"]["y"]).sum())/len(v),result["validation_pct"],abs_tol=1e-9)):
                    raise ValueError("The chosen capacity control changed on validation")
                y = parts["test"]["y"]
                pred = predictions(parts["test"]["x"],state,device)
                uml = predictions(parts["test"]["x"],torch.load(folder/"model.pt",weights_only=True,map_location="cpu"),device)
                if prediction_hash(uml)!=ref["predictions_sha256"]:
                    raise ValueError("The original UML predictions differ on the matched fold")
                for i,f in enumerate(files["test"]):
                    r = baseline[fold,seed,f]
                    if int(r["uml"])!=int(uml[i]) or int(r["label"])!=int(y[i]):
                        raise ValueError(f"The matched trial and original Figure 6 fold disagree for {f}")
                    output.append({**r,"capacity_control":int(pred[i])})
                correct = int((pred==y).sum())
                metrics.append(dict(fold=fold,seed=seed,correct=correct,n_test=len(y),test_pct=100*correct/len(y),
                                    candidate=control_dir.name,checkpoint_sha256=file_hash(control_dir/"model.pt"),predictions_sha256=prediction_hash(pred),
                                    original_uml=folder.name,original_uml_sha256=ref["checkpoint_sha256"],selected_step=result["selected_step"],
                                    validation_pct=result["validation_pct"],initial_tensors_match=True))
                write_csv(dest/"per-fold-seed.csv",metrics,list(metrics[0]))
                status(f"ESC-27 one-shot matched projection fold {fold} seed {seed} replayed")
        arms = ("unimodal", "capacity_control", "uml", "uml_init")
        counts = Counter()
        for r in output:
            for m in arms:
                counts[r["category"],m] += int(r[m])==int(r["label"])
        classes = [{"category":c,**{m:100*counts[c,m]/480 for m in arms}} for c in categories]
        means = {m:statistics.mean(r[m] for r in classes) for m in arms}
        differences = {base: {"change_pp":means["uml"]-means[base],"class_bootstrap_95_pp":bootstrap_classes([r["uml"]-r[base] for r in classes])}
                       for base in ("unimodal","capacity_control")}
        write_csv(dest/"per-class.csv",classes,list(classes[0]))
        write_predictions(dest/"predictions.csv.gz",output)
        save_json(dest/"summary.json",dict(subset=27,shots=1,profile="pilot",seeds=[0,1,2],folds=5,controls=len(metrics),observations=len(output),
                  unique_recordings=len({r["file"] for r in output}),matched_initializations=len(metrics),mean_test_pct=means,uml_contrasts=differences,
                  protocol_sha256=file_hash(PROTOCOL),source_sha256=file_hash(source/"summary.json"),inputs=evidence,
                  implementation_sha256=file_hash(Path(__file__)),evidence_sha256={p:file_hash(dest/p) for p in ("per-class.csv","per-fold-seed.csv","predictions.csv.gz")}))
        status(f"ESC-27 one-shot unaligned UML vs matched acoustic-only projection {differences['capacity_control']['change_pp']:+.3f} pp")
