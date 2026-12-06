"""Compare CPU and original GB10 CUDA evaluation of the same six selected MUStARD encoders."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .common import OUT, environment, file_hash, fingerprint, run_lock, save_json
from .replay import archived_multibench
from .report import write_csv
from .table1_pairs import digest,read_csv
from .table1_readout import PARTS,probabilities


def run():
    cpu = torch.device("cpu")
    original = OUT/"reports/mustard-paper-x-100-0_1_2.json"
    source = OUT/"table1-readout/mustard"
    dest = OUT/"table1-paired/mustard/selection/cpu-replay"
    with run_lock(dest):
        selected = json.loads(original.read_text())["records"]
        archive = json.loads((source/"summary.json").read_text())
        runner = archived_multibench(selected[0]["config"]["implementation"])
        splits,data_sha = runner.load_data("mustard",cpu)
        roster = read_csv(dest.parent/"splits.csv")
        keys = {part:[r["clip_id"] for r in roster if r["split"]==("valid" if part=="val" else part) and r["retained"]=="1"] for part in PARTS}
        refs = {(r["method"],int(r["seed"])):r for r in read_csv(dest.parent/"per-run.csv") if r["rule"]=="shared"}
        per_run,predictions = [],[]
        for record in selected:
            c,arm,seed = record["config"],record["method"],record["seed"]
            key = fingerprint(c)
            ckpt=OUT/"multibench/candidates"/key/"model.pt"
            ref=refs[arm,seed]
            if c["data_sha256"]!=data_sha or ref["candidate"]!=key or file_hash(ckpt)!=ref["checkpoint_sha256"]:
                raise ValueError("The CPU and GPU replays require the same source data and encoder")
            model=runner.build_model(splits[0],c,cpu)
            model.load_state_dict(torch.load(ckpt,weights_only=True,map_location=cpu))
            cpu_x={p:runner.embed_x(model,split,c["batch_size"]) for p,split in zip(PARTS,splits,strict=True)}
            probe=LogisticRegression(max_iter=200).fit(cpu_x["train"],splits[0].labels)
            raw=source/f"{arm}-{seed}.npz"
            if archive["files"][raw.name]!=file_hash(raw):
                raise ValueError("The archived GPU readout changed")
            with np.load(raw) as data:
                refit=LogisticRegression(max_iter=200).fit(data["x_train"],splits[0].labels)
                for part,split in zip(PARTS,splits,strict=True):
                    cuda_x=data["x_"+part]
                    reference=data["classes"][data["p_"+part].argmax(1)]
                    if part=="test" and digest(reference)!=ref["predictions_sha256"]:
                        raise ValueError("The GPU decisions differ from the original CUDA replay")
                    retained=data["classes"][probabilities(cpu_x[part],data["weights"],data["bias"]).argmax(1)]
                    records={"original":reference,"refit_gpu_features":refit.predict(cuda_x),
                             "cpu_features_original_probe":retained,"refit_cpu_features":probe.predict(cpu_x[part])}
                    difference=cpu_x[part].astype(np.float64)-cuda_x
                    row=dict(method=arm,seed=seed,split=part,items=len(split),checkpoint_sha256=ref["checkpoint_sha256"],
                             max_feature_difference=float(abs(difference).max()),
                             relative_feature_l2=float(np.linalg.norm(difference)/np.linalg.norm(cuda_x.astype(np.float64))))
                    for name,pred in records.items():
                        row[name+"_correct"]=int((pred==split.labels).sum())
                        row[name+"_changed"]=int((pred!=reference).sum())
                        row[name+"_prediction_sha256"]=digest(pred)
                    per_run.append(row)
                    predictions.extend(dict(method=arm,seed=seed,split=part,clip_id=key,label=int(split.labels[i]),
                                            **{name:int(v[i]) for name,v in records.items()})
                                       for i,key in enumerate(keys[part]))
        write_csv(dest/"per-run.csv",per_run,list(per_run[0]))
        write_csv(dest/"predictions.csv",predictions,list(predictions[0]))
        test=[r for r in per_run if r["split"]=="test"]
        changed={m:sum(r[m+"_changed"] for r in test)
                 for m in ("refit_gpu_features","cpu_features_original_probe","refit_cpu_features")}
        save_json(dest/"summary.json",dict(source=file_hash(original),gpu_reference=file_hash(dest.parent/"summary.json"),
                  readout_archive=file_hash(source/"summary.json"),implementation=file_hash(Path(__file__)),
                  runtime=environment(cpu),test_decisions=sum(r["items"] for r in test),changed=changed,
                  files={n:file_hash(dest/n) for n in ("per-run.csv","predictions.csv")}))
        print(f"MUStARD CPU comparison against {sum(r['items'] for r in test)} original CUDA decisions: {changed}",flush=True)
