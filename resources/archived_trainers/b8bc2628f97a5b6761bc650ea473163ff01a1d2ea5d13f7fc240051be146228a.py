"""Measure and replay Figure 39's held-out X reconstruction error at each optimizer step."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from . import gaussian
from .common import OUT, environment, file_hash, run_lock, save_json, save_tensor, status
from .report import write_csv


REFERENCE = Path(__file__).with_name("gaussian_reference.csv")
SEEDS = (0,1,2)
METHODS = ("unimodal","uml")
CHECKPOINTS = (0,100,250,499,500)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def manual_reconstruction(data, state):
    for name in ("inputs.0","encoder.0","encoder.2","decoder.0","decoder.2","outputs.0"):
        data = F.linear(data,state[name+".weight"],state[name+".bias"])
        if name in ("encoder.0","decoder.0"):
            data = data.clamp_min(0)
    return data


def simulate():
    root = OUT/"gaussian-curve"
    device = torch.device("cpu")
    torch.set_num_threads(2)
    previous = OUT/"reports/gaussian-500-0_1_2.json"
    archived = {}
    if previous.is_file():
        prior = json.loads(previous.read_text())
        if prior["environment"]==environment(device):
            archived = {(r["method"],r["seed"]):r for r in prior["records"]}
    with REFERENCE.open(newline="") as stream:
        reference = list(csv.DictReader(stream))
    if [int(r["step"]) for r in reference]!=list(range(500)):
        raise ValueError("Figure 39 expects all displayed training steps from 0 to 499")
    records, endpoints, saved, data_ids = [], [], [], {}
    with run_lock(root):
        for seed in SEEDS:
            x,y,val,test = gaussian.generate(seed)
            data_ids[seed] = {name:tensor_hash(t) for name,t in (("x_train",x),("y_train",y),("x_validation",val),("x_test",test))}
            for method in METHODS:
                pools = (x,) if method=="unimodal" else (x[:5000],y)
                for step,model in gaussian.training_states(seed,pools,500,device):
                    with torch.no_grad():
                        output = model(test,0)
                        mse = float(F.mse_loss(output,test))
                        if not torch.equal(manual_reconstruction(test,model.state_dict()),output):
                            raise ValueError(f"Gaussian raw-weight inference differs for {seed} {method} {step}")
                        records.append(dict(seed=seed,method=method,step=step,n_test=len(test),test_mse=mse))
                        if step in CHECKPOINTS:
                            path = root/"checkpoints"/f"{method}-seed{seed}-step{step}.pt"
                            save_tensor(path,model.state_dict())
                            restored = manual_reconstruction(test,torch.load(path,map_location="cpu",weights_only=True))
                            if not torch.equal(restored,output):
                                raise ValueError(f"Saved Figure 39 model changed at {path}")
                            saved.append(dict(seed=seed,method=method,step=step,path=str(path.relative_to(root)),
                                              model_sha256=file_hash(path),prediction_sha256=tensor_hash(restored),test_mse=mse))
                        if step in (499,500):
                            endpoint = dict(seed=seed,method=method,step=step,test_mse=mse,validation_mse=float(F.mse_loss(model(val,0),val)))
                            if step==500 and (method,seed) in archived:
                                prior = archived[method,seed]
                                if any(not math.isclose(endpoint[k],prior[k],rel_tol=2e-6,abs_tol=1e-7) for k in ("test_mse","validation_mse")):
                                    raise ValueError(f"Earlier Gaussian endpoint differs for {method} seed {seed}")
                            endpoints.append(endpoint)
                status(f"Figure 39 {method} seed {seed} passed raw-matrix replay at 501 steps")
        by_step = {}
        for row in records:
            by_step.setdefault((row["step"],row["method"]),[]).append(row["test_mse"])
        means = []
        for i,ref in enumerate(reference):
            values = {m:statistics.mean(by_step[i,m]) for m in METHODS}
            target = {m:float(ref[m+"_mse"]) for m in METHODS}
            means.append(dict(step=i,unimodal_mse=values["unimodal"],uml_mse=values["uml"],
                              unimodal_seed_sd=statistics.stdev(by_step[i,"unimodal"]),uml_seed_sd=statistics.stdev(by_step[i,"uml"]),
                              paper_unimodal_mse=target["unimodal"],paper_uml_mse=target["uml"],
                              local_reduction=values["unimodal"]-values["uml"],paper_reduction=target["unimodal"]-target["uml"]))
        for file,rows in (("per-step-seed.csv",records),("checkpoints.csv",saved),("endpoints.csv",endpoints),("comparison.csv",means)):
            write_csv(root/file,rows,list(rows[0]))
        save_json(root/"summary.json",dict(seeds=SEEDS,steps=500,plotted_last_step=499,n_test=2000,trajectories=6,
                  validated_states=len(records),saved_checkpoints=len(saved),dataset_sha256=data_ids,endpoint=means[-1],
                  plotted_steps_uml_lower=sum(r["local_reduction"]>0 for r in means),
                  plotted_paper_steps_uml_lower=sum(r["paper_reduction"]>0 for r in means),
                  old_final_matches=len(archived),prior_report_sha256=file_hash(previous) if archived else None,
                  reference_sha256=file_hash(REFERENCE),generator_sha256=file_hash(Path(gaussian.__file__)),
                  experiment_sha256=file_hash(Path(__file__)),runtime=environment(device),
                  evidence_sha256={f:file_hash(root/f) for f in ("per-step-seed.csv","checkpoints.csv","endpoints.csv","comparison.csv")}))
