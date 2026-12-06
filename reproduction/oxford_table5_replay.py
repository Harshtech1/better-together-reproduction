"""Rescore all 144 Oxford Table 5 validation checkpoints and recover the registered winners."""
import json
from pathlib import Path

import numpy as np
import torch

from . import oxford_table5, vision
from .common import file_hash, fingerprint, run_lock, save_json
from .report import write_csv
from .table1_pairs import digest, read_csv


def current(directory):
    replay = directory / "replay"
    receipt = replay / "summary.json"
    if not receipt.is_file():
        return None
    result = json.loads(receipt.read_text())
    if (result["study_sha256"] != file_hash(directory / "summary.json")
            or any(file_hash(replay / name) != checksum for name, checksum in result["files"].items())):
        raise ValueError("Oxford Table 5 validation replay evidence changed")
    for row in read_csv(replay / "checkpoints.csv"):
        candidate = directory / "candidates" / row["candidate"]
        if (file_hash(candidate / "model.pt") != row["model_sha256"]
                or file_hash(candidate / "validation.json") != row["validation_sha256"]):
            raise ValueError(f"Oxford Table 5 candidate files changed at {candidate}")
    return result


@torch.inference_mode()
def run(root):
    study = oxford_table5.current(root)
    if not study:
        raise ValueError("The Oxford Table 5 experiment must finish before validation replay")
    base = root / "table1-readout/oxford_pets"
    directory = base / "table5-head"
    dest = directory / "replay"
    with run_lock(dest):
        previous = current(directory)
        if previous:
            return previous
        source = json.loads((base / "summary.json").read_text())["files"]
        if file_hash(base / "items.json") != source["items.json"]:
            raise ValueError("Oxford Table 5 validation labels changed")
        labels = torch.tensor(json.loads((base / "items.json").read_text())["val"]["labels"])
        device = torch.device("cpu")
        grid = list(vision.hyperparams("paper", False))
        ledger = read_csv(directory / "validation.csv")
        chosen = json.loads((directory / "selection.json").read_text())["winners"]
        rows, settings = [], []
        for arm in oxford_table5.ARMS:
            counts = {key: [] for key in grid}
            for seed in range(3):
                archive = base / f"{arm}-{seed}.npz"
                if file_hash(archive) != source[archive.name]:
                    raise ValueError(f"Oxford validation features changed at {archive}")
                with np.load(archive) as arrays:
                    features = torch.from_numpy(arrays["x_val"])
                data = dict(x=features, y=labels)
                for row in (r for r in ledger if r["arm"] == arm and int(r["seed"]) == seed):
                    folder = directory / "candidates" / row["candidate"]
                    fit = json.loads((folder / "validation.json").read_text())
                    cfg = fit["config"]
                    key = tuple(cfg[k] for k in oxford_table5.HP)
                    if (fingerprint(cfg) != folder.name or cfg["pretraining_method"] != arm or cfg["seed"] != seed
                            or key not in counts or cfg["frozen_features"] != source[archive.name]
                            or cfg["protocol"] != study["protocol_sha256"] or file_hash(folder / "validation.json") != row["validation_sha256"]):
                        raise ValueError(f"Oxford Table 5 validation configuration disagrees at {folder}")
                    state = torch.load(folder / "model.pt", weights_only=True, map_location=device)
                    native = vision.make_probe(cfg, device).eval()
                    native.load_state_dict(state)
                    pred, score = vision.classify(native, data, device)
                    precise = (features.double() @ state["head.weight"].double().T * state["img_scale"].double()).argmax(1)
                    correct = int((pred == labels).sum())
                    if not all(abs(score - value) < 1e-9 for value in (fit["validation_pct"], float(row["validation_pct"]))):
                        raise ValueError(f"Oxford Table 5 validation accuracy disagrees at {folder}")
                    counts[key].append((seed, correct, folder.name))
                    rows.append(dict(arm=arm, seed=seed, candidate=folder.name, correct=correct, images=len(labels),
                                     float64_correct=int((precise == labels).sum()), float64_agreements=int((pred == precise).sum()),
                                     native_sha256=digest(pred), float64_sha256=digest(precise),
                                     validation_sha256=row["validation_sha256"], model_sha256=file_hash(folder / "model.pt")))
            if any([seed for seed, _, _ in runs] != [0, 1, 2] for runs in counts.values()):
                raise ValueError("Each Table 5 configuration requires exactly three validation replays")
            totals = {key: sum(correct for _, correct, _ in runs) for key, runs in counts.items()}
            winner = max(grid, key=totals.get)
            if [name for _, _, name in counts[winner]] != chosen[arm]:
                raise ValueError("The independent correct counts selected different Oxford Table 5 weights")
            for key in grid:
                settings.append(dict(arm=arm, **dict(zip(oxford_table5.HP, key, strict=True)), correct=totals[key],
                                     decisions=3*len(labels), mean_validation_pct=100*totals[key]/(3*len(labels)),
                                     tied_for_best=totals[key] == totals[winner], selected=key == winner))
        if len(ledger) != len(rows) or len(rows) != study["validation_fits"]:
            raise ValueError("The validation replay must account for every original Oxford Table 5 fit")
        for name, data in (("checkpoints.csv", rows), ("settings.csv", settings)):
            write_csv(dest / name, data, list(data[0]))
        result = dict(study_sha256=file_hash(directory / "summary.json"), validation_fits=len(rows),
                      decisions=sum(r["images"] for r in rows), float64_agreements=sum(r["float64_agreements"] for r in rows),
                      ties={arm: sum(r["tied_for_best"] for r in settings if r["arm"] == arm) for arm in oxford_table5.ARMS},
                      files={p:file_hash(dest/p) for p in ("checkpoints.csv", "settings.csv")}, implementation_sha256=file_hash(Path(__file__)))
        save_json(dest / "summary.json", result)
        return result
