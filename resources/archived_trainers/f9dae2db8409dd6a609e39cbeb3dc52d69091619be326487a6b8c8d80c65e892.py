"""Re-select Table 21 probes from saved validation scores and replay every held-out prediction."""
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from .aligned import METHODS, settings
from .audit import predictions
from .common import OUT, file_hash, fingerprint, run_lock, save_json, status
from .report import write_csv


def run(datasets, profile):
    collection = OUT / "aligned" / "candidates"
    for ds in datasets:
        source = OUT / "aligned" / "clip_rn50" / ds / f"-1shot-{profile}-1_2_3"
        dest = OUT / "checks" / "clip-full" / profile / ds
        with run_lock(dest):
            summary = json.loads((source / "summary.json").read_text())
            if (summary["dataset"], summary["encoder"], summary["shots"], summary["profile"], summary["seeds"]) != (
                    ds, "clip_rn50", -1, profile, [1,2,3]):
                raise ValueError(f"Table 21 protocol differs for {ds}")
            cache = OUT / summary["feature_manifest"]
            meta = json.loads((cache / "manifest.json").read_text())
            if (meta["config"]["dataset"] != ds or meta["config"]["encoder"] != "clip_rn50" or
                    any(file_hash(cache / (part + ".pt")) != meta["sha256"][part] for part in ("train","val","test","text"))):
                raise ValueError(f"Table 21 feature identity differs for {ds}")
            test = torch.load(cache / "test.pt", map_location="cpu", weights_only=True)
            with (source / "per-seed.csv").open(newline="") as stream:
                selected = list(csv.DictReader(stream))
            if len(selected) != 9 or {(int(r["seed"]),r["method"]) for r in selected} != {(s,m) for s in (1,2,3) for m in METHODS}:
                raise ValueError(f"Missing Table 21 seed or method for {ds}")
            checkpoints, scores = [], []
            for row in selected:
                folder = collection / row["candidate"]
                selected_fit = json.loads((folder / "validation.json").read_text())
                c = selected_fit["config"]
                if ((c["dataset"], c["method"], c["seed"], c["aligned_encoder"], c["shots"], c["split_sha256"])
                        != (ds, row["method"], int(row["seed"]), "clip_rn50", -1, "full") or c["features"] != meta["sha256"]
                        or fingerprint(c) != row["candidate"] or selected_fit["selected_step"] != int(row["selected_step"])
                        or selected_fit["validation_pct"] != float(row["validation_pct"])):
                    raise ValueError(f"Wrong Table 21 selection for {folder}")
                options = []
                for lr, wd, alpha, text_shots in settings(profile, c["method"] != "unimodal"):
                    expected = dict(c, lr=lr, wd=wd, alpha=alpha, text_shots=text_shots)
                    key = fingerprint(expected)
                    candidate = collection / key
                    fit = json.loads((candidate / "validation.json").read_text())
                    if fit["config"] != expected or not math.isfinite(fit["validation_pct"]) or not (candidate / "model.pt").is_file():
                        raise ValueError(f"Missing Table 21 validation evidence for {key}")
                    options.append(dict(seed=c["seed"], method=c["method"], candidate=key, lr=lr, wd=wd, alpha=alpha,
                                        text_shots=text_shots, validation_pct=fit["validation_pct"], selected=key == row["candidate"]))
                if max(options, key=lambda o: o["validation_pct"])["candidate"] != row["candidate"]:
                    raise ValueError(f"Validation selected a different Table 21 model from {folder}")
                scores.extend(options)
                checkpoint = folder / "model.pt"
                weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                pred = predictions(test["x"], weights, torch.device("cpu"))
                correct = int((pred == test["y"]).sum())
                digest = hashlib.sha256(pred.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
                if (digest != row["predictions_sha256"] or file_hash(checkpoint) != row["checkpoint_sha256"]
                        or correct != int(row["correct"]) or len(pred) != int(row["n_test"])
                        or not math.isclose(float(row["test_pct"]), 100 * correct / len(pred), abs_tol=1e-9)):
                    raise ValueError(f"Table 21 predictions disagreed for {folder}")
                checkpoints.append(dict(seed=c["seed"], method=c["method"], candidate=row["candidate"],
                                        validation_pct=selected_fit["validation_pct"], correct=correct, n_test=len(pred),
                                        checkpoint_sha256=file_hash(checkpoint), predictions_sha256=digest))
            write_csv(dest / "per-checkpoint.csv", checkpoints, list(checkpoints[0]))
            write_csv(dest / "validation.csv", scores, list(scores[0]))
            save_json(dest / "summary.json", dict(dataset=ds, profile=profile, source_sha256=file_hash(source / "summary.json"),
                      seed_report_sha256=file_hash(source / "per-seed.csv"), implementation_sha256=file_hash(Path(__file__)),
                      checkpoints=len(checkpoints), candidates=len(scores), predictions=sum(r["n_test"] for r in checkpoints)))
            status(f"Table 21 {profile} {ds} matched {len(checkpoints)} checkpoints from {len(scores)} validation fits")
