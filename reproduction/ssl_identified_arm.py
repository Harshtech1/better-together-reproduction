"""Score an Oxford Pets arm once no outstanding validation result can change its winning rate."""
import csv
import gzip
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
    with (folder / "per-seed.csv").open() as stream:
        for row in csv.DictReader(stream):
            candidate = root / "ssl/candidates" / row["candidate"]
            if any(file_hash(candidate / (name + ".pt")) != row[name + "_sha256"] for name in ("model", "probe")):
                raise ValueError(f"The Oxford Pets checkpoint changed at {candidate}")
    return result


def record_selection(dest, arm, winner, hashes, grid):
    """Preserve the first validation decision across an interruption while scoring test images."""
    decision = dest / "selection.json"
    ledger = dest / "validation-at-selection.csv"
    if decision.exists():
        prior = json.loads(decision.read_text())
        if (prior["arm"] != arm or prior["selected_lr"] != winner or prior["ledger_sha256"] != file_hash(ledger)
                or any(hashes.get(path) != sha for path, sha in prior["inputs"].items())):
            raise ValueError("Oxford validation evidence changed after the learning-rate decision")
        with ledger.open() as stream:
            return prior["inputs"], list(csv.DictReader(stream))
    write_csv(ledger, grid, list(grid[0]))
    save_json(decision, dict(arm=arm, selected_lr=winner, inputs=hashes, ledger_sha256=file_hash(ledger),
              rule="Compare mean validation accuracy for rates with finite scores on all three seeds. A witnessed numerical failure makes a rate ineligible."))
    return hashes, grid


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
        hashes, grid = record_selection(dest, arm, winner, hashes, grid)
        device = resolve_device(device_name)
        torch.set_num_threads(2)
        source = options[winner, 0][1]["config"]["tokens"]
        cache = OUT / "ssl/tokens" / source
        splits, images, labels, patch_hashes = ssl_audit.patch_inputs("oxford_pets", cache)
        tests = splits["test"]
        runs, decisions = [], []
        for seed in seed_ids:
            folder,fit = options[winner,seed]
            cfg = fit["config"]
            if cfg["tokens"] != source:
                raise ValueError("Oxford image tokens differ from the selected training inputs")
            model = ssl_vision.SequenceUML(cfg["image_dim"], cfg["text_dim"], cfg["positions"]).to(device)
            model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
            probe = torch.load(folder / "probe.pt", map_location="cpu", weights_only=True)
            for split in ("val", "test"):
                tokens = images[split]
                x = torch.from_numpy(ssl_vision.image_embedding(model, torch.from_numpy(tokens), device)).double()
                logits = x @ probe["weights"].T + probe["bias"]
                if not logits.isfinite().all():
                    raise ValueError("An identified Oxford model produced non-finite logits")
                predicted = probe["classes"][logits.argmax(1)]
                replay = ssl_audit.classify(model, probe, tokens, device)
                if not torch.equal(replay, predicted):
                    raise ValueError("The independent Oxford readout changed an image decision")
                correct = int((predicted == labels[split]).sum())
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
                      pilot_sha256=file_hash(pilot), validation_inputs=hashes, patch_sha256=patch_hashes, implementation_sha256=file_hash(Path(__file__)),
                      files={p:file_hash(dest/p) for p in ("selection.json","validation-at-selection.csv","per-seed.csv","predictions.csv.gz")})
        save_json(dest / "summary.json", result)
        return result


def compare_fixed(root, arm, result):
    """Pair the selected and fixed learning rates on the same seed and image."""
    from .table1_pairs import paired_interval

    baseline = root / "table1-paired/oxford_pets"
    dest = baseline / "identified-arm" / arm
    with run_lock(dest):
        fixed = json.loads((baseline / "summary.json").read_text())
        fixed_sha = file_hash(baseline / "predictions.csv")
        selected_sha = file_hash(dest / "predictions.csv.gz")
        if fixed_sha != fixed["evidence_sha256"]["predictions.csv"] or selected_sha != result["files"]["predictions.csv.gz"]:
            raise ValueError("The fixed or selected Oxford Pets held-out predictions changed")
        sources = dict(fixed_predictions=fixed_sha, selected_predictions=selected_sha, selected_receipt=file_hash(dest / "summary.json"),
                       fixed_receipt=file_hash(baseline / "summary.json"))
        receipt = dest / "fixed-comparison.json"
        per_seed = dest / "fixed-comparison.csv"
        if receipt.is_file():
            prior = json.loads(receipt.read_text())
            if prior["sources"] != sources or prior["per_seed_sha256"] != file_hash(per_seed):
                raise ValueError("Oxford Pets learning-rate comparison evidence changed")
            return prior

        with (baseline / "predictions.csv").open() as stream, gzip.open(dest / "predictions.csv.gz", "rt") as chosen:
            base_rows = list(csv.DictReader(stream))
            selected = {(int(r["seed"]), r["item"]): (int(r["label"]), int(r["prediction"])) for r in csv.DictReader(chosen)}
        samples = [r["item"] for r in base_rows if int(r["seed"]) == 0]
        if (len(set(samples)) != len(samples) or len(samples) != result["images"] or len(samples) != fixed["unique_items"]
                or len(selected) != len(base_rows) or len(selected) != 3 * len(samples)):
            raise ValueError("Oxford Pets learning-rate comparisons require one observation per image and seed")
        rows, differences = [], []
        for seed in fixed["seeds"]:
            records = {r["item"]: r for r in base_rows if int(r["seed"]) == seed}
            if set(records) != set(samples):
                raise ValueError("The fixed Oxford Pets seeds used different held-out images")
            reference = np.array([int(records[p]["label"]) for p in samples])
            base_pred = np.array([int(records[p][arm]) for p in samples])
            labels, next_pred = np.array([selected[seed, p] for p in samples]).T
            if not np.array_equal(labels, reference):
                raise ValueError("The Oxford Pets fixed and selected labels differ for a shared image")
            base_correct, next_correct = base_pred == reference, next_pred == reference
            delta = next_correct.astype(int) - base_correct
            differences.append(delta)
            rows.append(dict(seed=seed, images=len(samples), fixed_correct=int(base_correct.sum()), selected_correct=int(next_correct.sum()),
                             gained=int((delta == 1).sum()), lost=int((delta == -1).sum()), fixed_pct=100*base_correct.mean(),
                             selected_pct=100*next_correct.mean(), gain_pp=100*delta.mean()))
        fixed_pct = float(np.mean([r["fixed_pct"] for r in rows]))
        selected_pct = float(np.mean([r["selected_pct"] for r in rows]))
        if not (np.isclose(fixed_pct, fixed[arm + "_pct"]) and np.isclose(selected_pct, result["mean_test_pct"])):
            raise ValueError("The paired Oxford Pets decisions did not reproduce the two reported means")
        write_csv(per_seed, rows, list(rows[0]))
        comparison = dict(method=arm, images=len(samples), seeds=fixed["seeds"], fixed_lr=.0001, selected_lr=result["selected_lr"],
                          fixed_pct=fixed_pct, selected_pct=selected_pct, gain_pp=selected_pct-fixed_pct,
                          paired_image_interval_95_pp=paired_interval(differences), bootstrap_draws=20000, bootstrap_seed=2025,
                          gained=sum(r["gained"] for r in rows), lost=sum(r["lost"] for r in rows), sources=sources,
                          per_seed_sha256=file_hash(per_seed), implementation_sha256=file_hash(Path(__file__)))
        save_json(receipt, comparison)
        return comparison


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
        if (path / "fixed-comparison.json").is_file():
            change = compare_fixed(root, arm, r)
            lo, hi = change["paired_image_interval_95_pp"]
            lines.append(f"Changing the {label} learning rate from {change['fixed_lr']:g} to {change['selected_lr']:g} "
                         f"moved mean accuracy from {change['fixed_pct']:.2f}% to {change['selected_pct']:.2f}% "
                         f"({change['gain_pp']:+.2f} pp, paired image 95% interval [{lo:+.2f}, {hi:+.2f}]). "
                         f"[Per-seed changes on the same images]({prefix}/fixed-comparison.csv)")
    return lines
