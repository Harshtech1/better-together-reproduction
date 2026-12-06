"""Replay MUStARD validation selection rules and link their decisions to the original clips."""
import csv
import itertools
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .assets import AFFECT_SHA, download
from .common import DOWNLOADS, MULTI, OUT, atomic_write, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .pooling import METHODS, SEEDS, grid
from .replay import archived_multibench
from .report import write_csv
from .table1_pairs import digest, paired_interval


URL = ("https://raw.githubusercontent.com/soujanyaporia/MUStARD/"
       "b34b5134beeec42a36cdac79330637de9cc9894e/data/sarcasm_data.json")
METADATA_SHA = "ec9533032c5f143f197cb5fa5d4b29ab9bf56a20b0dc05d5b31d052f5957d39c"
RULES = ("shared", "per_seed", "other_two_seeds")


def clips(fetch):
    path = DOWNLOADS / "mustard/sarcasm_data.json"
    if not path.is_file() and fetch:
        atomic_write(path, lambda target: download(URL, target))
    data = MULTI / "data_files/sarcasm.pkl"
    if file_hash(path) != METADATA_SHA or file_hash(data) != AFFECT_SHA["mustard"]:
        raise ValueError("The MUStARD author metadata or MultiBench release differs")
    metadata = json.loads(path.read_text())
    with data.open("rb") as handle:
        release = pickle.load(handle)
    roster = []
    for part, split in release.items():
        for index, (key, label, text) in enumerate(zip(split["id"], split["labels"], split["text"], strict=True)):
            entry = metadata[key]
            if entry["sarcasm"] != (label > 0):
                raise ValueError(f"Different sarcasm label for {key}")
            roster.append(dict(split=part, release_index=index, clip_id=key, label=int(label > 0),
                               show=entry["show"], speaker=entry["speaker"], retained=int(text.sum() != 0)))
    if len(roster) != 690 or {r["clip_id"] for r in roster} != set(metadata):
        raise ValueError("The official 690 example IDs must span the three MultiBench splits exactly once")
    return roster


def select(candidates):
    """All choices depend only on validation counts. Input ordering breaks exact ties."""
    outputs = []
    for method in METHODS:
        settings = defaultdict(dict)
        for r in candidates:
            if r["method"] == method:
                key = r["lr"], r["zdim"], r["warm_epochs"]
                seed = int(r["seed"])
                if seed in settings[key]:
                    raise ValueError("Duplicate MUStARD validation candidate")
                settings[key][seed] = r
        if not settings or any(set(group) != set(SEEDS) for group in settings.values()):
            raise ValueError("A validation setting is missing a training seed")
        for seed, rule in itertools.product(SEEDS, RULES):
            votes = {"shared": SEEDS, "per_seed": (seed,), "other_two_seeds": tuple(s for s in SEEDS if s != seed)}[rule]
            counts = [sum(int(group[s]["release_correct"]) for s in votes) for group in settings.values()]
            winning = max(counts)
            chosen = list(settings.values())[counts.index(winning)][seed]
            outputs.append(dict(rule=rule, method=method, seed=seed, candidate=chosen["candidate"],
                                lr=float(chosen["lr"]), width=int(chosen["zdim"]), warm_epochs=int(chosen["warm_epochs"]),
                                validation_votes=",".join(map(str,votes)), validation_ties=counts.count(winning),
                                selection_correct=winning, selection_total=len(votes)*int(chosen["n_val"])))
    return outputs


def groups(items, delta, field):
    names = [r["show"] if field == "show" else (r["show"], r["speaker"]) for r in items]
    keys = sorted(set(names))
    index = np.array([keys.index(n) for n in names])
    sizes = np.bincount(index)
    changes = np.bincount(index, weights=delta.mean(axis=0))
    if len(keys) <= 4:
        draws = np.array(list(itertools.product(range(len(keys)), repeat=len(keys))))
    else:
        draws = np.random.default_rng(2025).integers(len(keys), size=(20000, len(keys)))
    estimates = 100 * changes[draws].sum(1) / sizes[draws].sum(1)
    lo, hi = np.quantile(estimates, [.025, .975])
    return dict(groups=len(keys), resamples=len(draws), equal_group_gain_pp=float(100*(changes/sizes).mean()),
                low_pp=float(lo), high_pp=float(hi))


def run(fetch=False, device_name="cuda"):
    base = OUT / "table1-paired/mustard"
    dest = base / "selection"
    original = OUT / "reports/mustard-paper-x-100-0_1_2.json"
    original_sha = file_hash(original)
    parent = OUT / "checks/mustard-pooling" / original_sha
    with run_lock(dest):
        roster = clips(fetch)
        report = json.loads(original.read_text())
        paired = json.loads((base/"summary.json").read_text())
        if paired["evidence_sha256"]["predictions.csv"] != file_hash(base/"predictions.csv"):
            raise ValueError("The original paired predictions changed")
        validation = list(csv.DictReader((parent/"validation.csv").read_text().splitlines()))
        template = report["records"][0]["config"]
        configs = {fingerprint(c):c for c in grid(template)}
        if len(configs) != 180 or list(configs) != [r["candidate"] for r in validation]:
            raise ValueError("The original three-seed grid or its tie order changed")
        for row in validation:
            c = configs[row["candidate"]]
            saved = json.loads((OUT/"multibench/candidates"/row["candidate"]/"validation.json").read_text())
            if (saved["config"] != c or (row["method"],int(row["seed"]),float(row["lr"]),int(row["zdim"]),int(row["warm_epochs"]))
                    != (c["method"],c["seed"],c["lr"],c["zdim"],c["warm_epochs"])
                    or int(row["n_val"]) != report["sizes"][1]
                    or round(saved["validation_pct"]*int(row["n_val"])/100) != int(row["release_correct"])):
                raise ValueError("An audited validation count or setting differs from its original fit")
        choices = select(validation)
        original_ids = {(r["method"],r["seed"]):fingerprint(r["config"]) for r in report["records"]}
        if any(r["candidate"] != original_ids[r["method"],r["seed"]] for r in choices if r["rule"]=="shared"):
            raise ValueError("Shared validation selection must reproduce all six original winners")
        write_csv(dest/"choices.csv", choices, list(choices[0]))
        write_csv(dest/"splits.csv", roster, list(roster[0]))
        save_json(dest/"design.json", dict(source=original_sha, metadata=URL, metadata_sha256=METADATA_SHA,
                  validation_sha256=file_hash(parent/"validation.csv"), choices_sha256=file_hash(dest/"choices.csv"),
                  scope="Exploratory sensitivity specified after the original pooled-seed test result. "
                        "Use the original pooling and all 180 validation counts. Select on all three seeds, "
                        "the same seed, or the other two seeds, retaining the first maximum in the training grid. "
                        "Keep all 138 original test clips. Resample shows or show and speaker groups together."))

        device = resolve_device(device_name)
        runner = archived_multibench(template["implementation"])
        (train, val, test), data_sha = runner.load_data("mustard", device)
        items = [r for r in roster if r["split"] == "test" and r["retained"]]
        for part, data in zip(("train","valid","test"), (train,val,test), strict=True):
            labels = [r["label"] for r in roster if r["split"]==part and r["retained"]]
            if not np.array_equal(data.labels, labels) or data_sha != template["data_sha256"]:
                raise ValueError("The original clip identifiers cannot be aligned to the benchmark labels")
        references = list(csv.DictReader((base/"predictions.csv").read_text().splitlines()))
        bank, per_run, predictions = {}, [], []
        validation_by_id = {r["candidate"]:r for r in validation}
        for r in choices:
            key, method, seed = r["candidate"], r["method"], r["seed"]
            ckpt = OUT/"multibench/candidates"/key/"model.pt"
            if key not in bank:
                c, ref = configs[key], validation_by_id[key]
                if file_hash(ckpt) != ref["checkpoint_sha256"]:
                    raise ValueError("The selected source checkpoint changed")
                model = runner.build_model(train,c,device)
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                probe = runner.fit_probe(model,train,"mustard",c["batch_size"])
                pred_val = probe.predict(runner.embed_x(model,val,c["batch_size"]))
                if int((pred_val==val.labels).sum()) != int(ref["release_correct"]):
                    raise ValueError("The refitted readout did not reproduce its validation count")
                bank[key] = probe.predict(runner.embed_x(model,test,c["batch_size"]))
            pred = bank[key]
            if r["rule"] == "shared":
                previous = sorted((v for v in references if int(v["seed"])==seed), key=lambda v:int(v["item"]))
                if not np.array_equal(pred,[int(v[method]) for v in previous]):
                    raise ValueError("An original held-out prediction changed during selection replay")
            correct = int((pred==test.labels).sum())
            per_run.append(dict(**r, checkpoint_sha256=file_hash(ckpt), predictions_sha256=digest(pred),
                                correct=correct, clips=len(test), accuracy_pct=100*correct/len(test)))
            predictions.extend(dict(rule=r["rule"],method=method,seed=seed,clip_id=item["clip_id"],show=item["show"],
                                    speaker=item["speaker"],label=item["label"],prediction=int(value))
                               for item,value in zip(items,pred,strict=True))
        strata, effects = [], []
        for rule in RULES:
            selected = {(r["method"],r["seed"]):bank[r["candidate"]] for r in choices if r["rule"]==rule}
            correct = {m:np.stack([selected[m,s]==test.labels for s in SEEDS]) for m in METHODS}
            delta = correct["uml"].astype(int) - correct["unimodal"]
            effects.append(dict(rule=rule, unimodal_pct=100*correct["unimodal"].mean(), uml_pct=100*correct["uml"].mean(),
                                gain_pp=100*delta.mean(), clip_interval_pp=paired_interval(delta),
                                show=groups(items,delta,"show"), speaker=groups(items,delta,"speaker")))
            for show in sorted({r["show"] for r in items}):
                mask = [r["show"] == show for r in items]
                for seed in SEEDS:
                    strata.append(dict(rule=rule, show=show, seed=seed, test_clips=sum(mask),
                                       unimodal_correct=int(correct["unimodal"][seed,mask].sum()),
                                       uml_correct=int(correct["uml"][seed,mask].sum())))
        for filename, rows in (("per-run.csv",per_run),("predictions.csv",predictions),("per-show.csv",strata)):
            write_csv(dest/filename, rows, list(rows[0]))
        files = ("design.json","choices.csv","splits.csv","per-run.csv","predictions.csv","per-show.csv")
        save_json(dest/"summary.json",dict(source=original_sha, data_sha256=data_sha, metadata_sha256=METADATA_SHA,
                  implementation_sha256=file_hash(Path(__file__)), device=str(device), candidates=180,
                  checkpoints_replayed=len(bank), seeds=SEEDS, effects=effects,
                  retained=dict(Counter(r["split"] for r in roster if r["retained"])),
                  files={f:file_hash(dest/f) for f in files}))
        for row in effects:
            status(f"MUStARD {row['rule']}: {row['unimodal_pct']:.2f}% to {row['uml_pct']:.2f}%, "
                   f"show-bootstrap interval [{row['show']['low_pp']:+.2f}, {row['show']['high_pp']:+.2f}] pp")
