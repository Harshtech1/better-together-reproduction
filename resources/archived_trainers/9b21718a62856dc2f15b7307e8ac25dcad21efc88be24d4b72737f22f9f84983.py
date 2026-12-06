"""Score an Oxford Pets arm once no outstanding validation result can change its winning rate."""
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from . import ssl_audit, ssl_grid, ssl_vision
from .audio_prototypes import prediction_hash, write_predictions
from .common import OUT, file_hash, fingerprint, resolve_device, run_lock, save_json
from .report import write_csv


def identified(options, rates, seeds):
    valid = []
    for lr in rates:
        attempted = [options[lr,s][1] for s in seeds if (lr,s) in options]
        if any(r.get("status") == "nonfinite" for r in attempted):
            continue
        if len(attempted) != len(seeds):
            return None
        if not all(np.isfinite(r["validation_pct"]) for r in attempted):
            raise ValueError("A finite validation attempt contains an invalid accuracy")
        valid.append(lr)
    return ssl_grid.best_rate(options, valid, seeds) if valid else None


def current(root, arm):
    folder = root / "table1-paired/oxford_pets/identified-arm" / arm
    mark = folder / "summary.json"
    if not mark.is_file():
        return None
    result = json.loads(mark.read_text())
    if (result["pilot_sha256"] != file_hash(root / "ssl/oxford_pets-pilot-100epochs-0_1_2.json")
            or any(file_hash(folder / p) != sha for p, sha in result["files"].items())
            or any(file_hash(root / p) != sha for p, sha in result["validation_inputs"].items())):
        raise ValueError("The identified Oxford Pets arm changed after its validation decision")
    return result


@torch.inference_mode()
def run(arm, device_name):
    seed_ids = (0, 1, 2)
    pilot = OUT / "ssl/oxford_pets-pilot-100epochs-0_1_2.json"
    dest = OUT / "table1-paired/oxford_pets/identified-arm" / arm
    with run_lock(dest):
        previous = current(OUT, arm)
        if previous:
            return previous
        configs = {r["seed"]:r["config"] for r in json.loads(pilot.read_text())["records"] if r["method"] == arm}
        if set(configs) != set(seed_ids):
            raise ValueError("The three fixed Oxford source configurations are required")
        options, grid, hashes = {}, [], {}
        for lr in ssl_grid.RATES:
            for seed in seed_ids:
                cfg = dict(configs[seed], lr=lr)
                folder = OUT / "ssl/candidates" / fingerprint(cfg)
                fit, name = None, ""
                if (folder / "validation.json").is_file():
                    name = "validation.json"
                    fit = json.loads((folder / name).read_text())
                elif (folder / "nonfinite.json").is_file():
                    name = "nonfinite.json"
                    fit = ssl_grid.failure(folder,cfg)
                if fit is not None:
                    if fit["config"] != cfg:
                        raise ValueError("The Oxford candidate configuration changed")
                    options[lr,seed] = (folder,fit)
                    hashes[(folder / name).relative_to(OUT).as_posix()] = file_hash(folder / name)
                grid.append(dict(lr=lr, seed=seed, candidate=folder.name, outcome=fit.get("status","finite") if fit else "pending",
                                 validation_pct=fit["validation_pct"] if fit else None))
        winner = identified(options, ssl_grid.RATES, seed_ids)
        if winner is None:
            return None
        # Record the immutable validation evidence before opening any test labels or tokens.
        write_csv(dest / "validation-at-selection.csv", grid, list(grid[0]))
        save_json(dest / "selection.json", dict(arm=arm, selected_lr=winner, inputs=hashes,
                  ledger_sha256=file_hash(dest / "validation-at-selection.csv"),
                  rule="Every possible winning rate has a finite score on all three seeds. Each other rate has a witnessed numerical failure."))
        device = resolve_device(device_name)
        torch.set_num_threads(2)
        images, labels, _, source = ssl_vision.load("oxford_pets", device)
        cache = OUT / "ssl/tokens" / source
        splits = json.loads((cache / "splits.json").read_text())
        tests = splits["test"]
        if not np.array_equal(labels[2], [r[1] for r in tests]):
            raise ValueError("Oxford test labels disagree with the released image filenames")
        runs, decisions = [], []
        for seed in seed_ids:
            folder,fit = options[winner,seed]
            cfg = fit["config"]
            if cfg["tokens"] != source:
                raise ValueError("Oxford image tokens differ from the selected training inputs")
            model = ssl_vision.SequenceUML(cfg["image_dim"], cfg["text_dim"], cfg["positions"]).to(device)
            model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
            probe = torch.load(folder / "probe.pt", map_location="cpu", weights_only=True)
            for i, split in ((1,"val"),(2,"test")):
                x = torch.from_numpy(ssl_vision.image_embedding(model, images[i], device)).double()
                logits = x @ probe["weights"].T + probe["bias"]
                if not logits.isfinite().all():
                    raise ValueError("An identified Oxford model produced non-finite logits")
                predicted = probe["classes"][logits.argmax(1)]
                replay = ssl_audit.classify(model, probe, images[i].numpy(), device)
                if not torch.equal(replay, predicted):
                    raise ValueError("The independent Oxford readout changed an image decision")
                correct = int((predicted == torch.from_numpy(labels[i])).sum())
                if split == "val":
                    if not np.isclose(100*correct/len(predicted), fit["validation_pct"], rtol=0, atol=1e-9):
                        raise ValueError("The selected validation accuracy could not be replayed")
                    continue
                runs.append(dict(method=arm, seed=seed, lr=winner, candidate=folder.name, correct=correct, images=len(predicted),
                                 test_pct=100*correct/len(predicted), validation_pct=fit["validation_pct"],
                                 decisions_sha256=prediction_hash(predicted), model_sha256=file_hash(folder/"model.pt"), probe_sha256=file_hash(folder/"probe.pt")))
                decisions.extend(dict(seed=seed, item=p, label=c, prediction=y) for (p,c),y in zip(tests,predicted.tolist(),strict=True))
        write_csv(dest / "per-seed.csv", runs, list(runs[0]))
        write_predictions(dest / "predictions.csv.gz", decisions)
        result = dict(arm=arm, selected_lr=winner, finite=sum(r["outcome"]=="finite" for r in grid),
                      nonfinite=sum(r["outcome"]=="nonfinite" for r in grid), pending=sum(r["outcome"]=="pending" for r in grid),
                      images=len(tests), replayed_test_decisions=len(decisions), mean_test_pct=statistics.mean(r["test_pct"] for r in runs),
                      pilot_sha256=file_hash(pilot), validation_inputs=hashes, implementation_sha256=file_hash(Path(__file__)),
                      files={p:file_hash(dest/p) for p in ("selection.json","validation-at-selection.csv","per-seed.csv","predictions.csv.gz")})
        save_json(dest / "summary.json", result)
        return result


def report_lines(root):
    lines = []
    for arm in ("unimodal", "uml"):
        r = current(root, arm)
        if r is None:
            continue
        path = root / "table1-paired/oxford_pets/identified-arm" / arm
        final = root / "checks/ssl/oxford_pets-lr-grid-100epochs" / arm / "summary.json"
        reconciled = ""
        if final.is_file():
            full = json.loads(final.read_text())
            with (path / "per-seed.csv").open() as stream:
                a = {int(s["seed"]):s["decisions_sha256"] for s in csv.DictReader(stream)}
            with (final.parent / "per-seed.csv").open() as stream:
                b = {int(s["seed"]):s["test_predictions_sha256"] for s in csv.DictReader(stream)}
            if a != b or full["selected_lr"] != r["selected_lr"]:
                raise ValueError("The completed Oxford grid differs from the earlier validation-identified arm")
            reconciled = " The completed validation search reproduced every earlier held-out decision."
        label = "image-only" if arm == "unimodal" else "UML"
        prefix = path.relative_to(root).as_posix()
        lines += ["", f"The Oxford Pets {label} winner was determined when {r['finite']} fits had finite validation scores, "
                  f"{r['nonfinite']} had verified numerical failures, and {r['pending']} were outstanding. "
                  f"Every outstanding fit belonged to an already ineligible rate. At learning rate {r['selected_lr']:g}, "
                  f"the three seeds averaged {r['mean_test_pct']:.2f}% on {r['images']:,} held-out images. A second readout "
                  f"reproduced all {r['replayed_test_decisions']:,} decisions.{reconciled} "
                  f"[Validation evidence at selection]({prefix}/validation-at-selection.csv) · [Per-seed results]({prefix}/per-seed.csv)"]
    return lines
