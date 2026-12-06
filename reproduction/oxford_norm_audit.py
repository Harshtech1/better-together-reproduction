"""Double-precision item and interval replay for the Oxford Table 23 normalization experiment."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import vit_normalization_control as trial
from .clip_fewshot_audit import feature_inputs
from .common import file_hash, run_lock, save_json
from .report import write_csv


def run():
    folder = trial.DEST / "audit"
    with run_lock(folder):
        result = json.loads((trial.DEST/"summary.json").read_text())
        if any(file_hash(trial.DEST/p)!=h for p,h in result["files"].items()):
            raise ValueError("The original Oxford normalization comparison changed")
        data, _ = feature_inputs("oxford_pets","clip_vit_b16",json.loads((trial.SOURCE/"summary.json").read_text()))
        raw = data["test"]["x"].numpy().astype("float64")
        vectors = {"raw":raw, "unit":raw/np.linalg.norm(raw,axis=1,keepdims=True)}
        archived = torch.load(trial.DEST/"decisions.pt",map_location="cpu",weights_only=True)
        truth = data["test"]["y"].numpy()
        if archived["images"]!=data["test"]["paths"] or not np.array_equal(archived["y"].numpy(),truth):
            raise ValueError("The native Oxford filename or label roster differs")
        with (trial.DEST/"per-run.csv").open(newline="") as file:
            records = list(csv.DictReader(file))
        hits, independent, differences = {}, {}, []
        total, exact = 0, 0
        for r in records:
            path = trial.DEST/"candidates"/r["candidate"]/"model.pt"
            if file_hash(path)!=r["checkpoint_sha256"]:
                raise ValueError("A selected Oxford classifier changed")
            w = torch.load(path,weights_only=True,map_location="cpu")["head.weight"].numpy().astype("float64")
            key = f"{r['seed']}/{r['method']}/{r['normalization']}"
            scores = vectors[r["normalization"]] @ w.T
            replayed = scores.argmax(1)
            expected = archived["predictions"][key].numpy()
            margin = scores.max(1)-scores[np.arange(len(truth)),expected]
            if not np.all(margin < 2e-6):
                raise ValueError("A higher-precision Oxford decision changed beyond roundoff")
            for i in np.flatnonzero(expected!=replayed):
                differences.append(dict(seed=r["seed"],method=r["method"],normalization=r["normalization"],
                                        filename=archived["images"][i],label=int(truth[i]),saved=int(expected[i]),
                                        float64=int(replayed[i]),logit_difference=float(margin[i]),
                                        changes_correctness=bool((expected[i]==truth[i])!=(replayed[i]==truth[i]))))
            total += len(truth)
            exact += int((expected==replayed).sum())
            hits[r["method"],r["normalization"],int(r["seed"])] = expected==truth
            independent[r["method"],r["normalization"],int(r["seed"])] = replayed==truth
        breeds, metrics = [], []
        for r in result["comparisons"]:
            m = r["method"]
            before, after = (np.stack([hits[m,n,i] for i in (1,2,3)]).mean(0) for n in ("raw","unit"))
            changes = 100*(after-before)
            rng = np.random.default_rng(2025)
            sampled = np.concatenate([changes[rng.integers(len(truth),size=(100,len(truth)))].mean(1) for _ in range(200)])
            bounds = np.quantile(sampled,[.025,.975])
            np.testing.assert_allclose([100*before.mean(),100*after.mean(),changes.mean(),*bounds],
                        [r["raw_pct"],r["unit_pct"],r["gain_pp"],r["lower_pp"],r["upper_pp"]],atol=1e-10,rtol=0)
            db, da = (np.stack([independent[m,n,i] for i in (1,2,3)]).mean(0) for n in ("raw","unit"))
            independent_delta = 100*(da-db)
            if np.array_equal(independent_delta,changes):
                independent_bounds = bounds
            else:
                rng = np.random.default_rng(2025)
                sampled = np.concatenate([independent_delta[rng.integers(len(truth),size=(100,len(truth)))].mean(1) for _ in range(200)])
                independent_bounds = np.quantile(sampled,[.025,.975])
            metrics.append(dict(method=m,saved_gain=r["gain_pp"],float64_gain=float(independent_delta.mean()),
                                float64_lower=float(independent_bounds[0]),float64_upper=float(independent_bounds[1])))
            for c in np.unique(truth):
                subset = truth==c
                breeds.append(dict(method=m,label=int(c),images=int(subset.sum()),raw_pct=100*float(before[subset].mean()),
                                   unit_pct=100*float(after[subset].mean()),gain_pp=float(changes[subset].mean())))
        write_csv(folder/"per-class.csv",breeds,list(breeds[0]))
        write_csv(folder/"comparisons.csv",metrics,list(metrics[0]))
        write_csv(folder/"near-ties.csv",differences,["seed","method","normalization","filename","label","saved","float64",
                                                      "logit_difference","changes_correctness"])
        save_json(folder/"summary.json",dict(source_sha256=file_hash(trial.DEST/"summary.json"),
                  decisions=total,float64_agreements=exact,implementation_sha256=file_hash(Path(__file__)),
                  changed_correctness=sum(r["changes_correctness"] for r in differences),breed_sha256=file_hash(folder/"per-class.csv"),
                  ties_sha256=file_hash(folder/"near-ties.csv"),comparisons_sha256=file_hash(folder/"comparisons.csv")))
