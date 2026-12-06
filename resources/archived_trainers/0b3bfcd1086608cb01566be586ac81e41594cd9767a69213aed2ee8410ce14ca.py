"""Appendix E.13.3 audio-only and audio-plus-text arms on ImageNet-ESC-19/27."""
import ast
import io
import itertools
import json
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from torch import nn
from torch.nn import functional as F

from .assets import ESC_REV, SPLITS_REV, esc_metadata, prepare
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .report import write_csv
from .vision import Batches, build_lr_scheduler, build_optimizer

REFERENCE = DOWNLOADS / "cross_modal_adaptation"


def class_maps():
    # Read the release's literal without executing its top-level experiment setup.
    tree = ast.parse((REFERENCE / "imagenet_esc.py").read_text())
    mapping = next(ast.literal_eval(s.value) for s in tree.body if isinstance(s, ast.Assign) and
                   any(isinstance(t, ast.Name) and t.id == "CLASS_MAP" for t in s.targets))
    return {n: mapping[f"imagenet_{n}"]["class_map"] for n in (19, 27)}


@torch.inference_mode()
def extract(device):
    archive = DOWNLOADS / "ESC-50.zip"
    weights = DOWNLOADS / "AudioCLIP-Partial-Training.pt"
    split = VISION / "indices" / "imagenet" / "shot_1-seed_1.json"
    spec = dict(esc_revision=ESC_REV, data_sha256=file_hash(archive), model_sha256=file_hash(weights),
                benchmark_revision=SPLITS_REV, class_name_source=file_hash(split), batch_size=10,
                extraction_seed=0, train_mode=True, dtype="float32", runtime=environment(device),
                implementation=file_hash(Path(__file__)))
    directory = OUT / "audio" / "features" / fingerprint(spec)
    cache = directory / "features.pt"
    with run_lock(directory):
        info = directory / "source.json"
        if cache.exists() and info.exists() and json.loads(info.read_text())["sha256"] == file_hash(cache):
            return torch.load(cache, weights_only=True), file_hash(cache)
        sys.path.insert(0, str(REFERENCE / "audioclip"))
        from model import AudioCLIP
        torch.manual_seed(0)
        model = AudioCLIP(pretrained=False)
        state = torch.load(weights, weights_only=True, map_location="cpu")
        loaded = model.load_state_dict(state, strict=False)
        if any(not key.endswith("num_batches_tracked") for key in loaded.missing_keys):
            raise ValueError(f"Incomplete AudioCLIP checkpoint: {loaded.missing_keys}")
        del state
        model.requires_grad_(False).to(device).eval()
        names = {row["label"]: row["classname"].replace("_", " ")
                 for row in json.loads(split.read_text())["train"]["data"]}
        ids = sorted(class_maps()[27])
        text = F.normalize(model.encode_text([[names[i]] for i in ids]), dim=1).cpu()
        model.audio.train()
        encodings, categories, folds, files = [], [], [], []
        with zipfile.ZipFile(archive) as source:
            metadata = esc_metadata(source)
            for fold in range(1, 6):
                rows = [row for row in metadata if int(row["fold"]) == fold]
                for i in range(0, len(rows), 10):
                    batch = []
                    for row in rows[i:i+10]:
                        key = f"ESC-50-{ESC_REV}/audio/" + row["filename"]
                        rate, pcm = wavfile.read(io.BytesIO(source.read(key)))
                        if rate != 44100 or pcm.shape != (220500,) or pcm.dtype != np.int16:
                            raise ValueError(f"Unexpected ESC-50 PCM format in {key}")
                        batch.append(torch.from_numpy(pcm.astype(np.float32) / 32768))
                        categories.append(row["category"])
                        folds.append(fold)
                        files.append(row["filename"])
                    raw = torch.stack(batch).unsqueeze(1).to(device)
                    encodings.append(F.normalize(model.encode_audio(raw), dim=1).cpu())
                status(f"AudioCLIP fold {fold}: encoded {len(rows)} recordings in original CSV order")
        audio = torch.cat(encodings)
        if audio.shape != (2000, 1024) or not torch.isfinite(audio).all() or not torch.isfinite(text).all():
            raise ValueError("Invalid AudioCLIP embeddings")
        data = dict(x=audio, folds=torch.tensor(folds), categories=categories, files=files, text=text, ids=ids)
        save_tensor(cache, data)
        save_json(info, dict(spec=spec, sha256=file_hash(cache)))
        return data, file_hash(cache)


def split_fold(data, mapping, fold, shots):
    ids = sorted(mapping)
    lookup = {mapping[i]: j for j, i in enumerate(ids)}
    labels = torch.tensor([lookup.get(c, -1) for c in data["categories"]])
    active = labels >= 0
    train, val = [], []
    for label in range(len(ids)):
        same = torch.where((data["folds"] == fold) & (labels == label))[0]
        if len(same) != 8:
            raise ValueError("Each ESC training fold must contain eight clips per target class")
        train.extend(same[:shots].tolist())
        val.extend(same[shots:2*shots].tolist())
    test = torch.where(active & (data["folds"] != fold))[0].tolist()
    if len(test) != 32 * len(ids) or set(train) & set(val) or (set(train) | set(val)) & set(test):
        raise ValueError("Unexpected ESC fold overlap or test count")
    rows = [(data["x"][idx], labels[idx]) for idx in (train, val, test)]
    text = data["text"][[data["ids"].index(i) for i in ids]]
    paths = [[data["files"][i] for i in idx] for idx in (train, val, test)]
    return rows, text, paths


def candidate(config, parts, text, device, dest):
    with run_lock(dest):
        path = dest / "validation.json"
        if path.exists() and (dest / "model.pt").exists():
            return json.loads(path.read_text())
        (x, y), (vx, vy), _ = parts
        seed, other = config["seed"], config["method"] == "audio_text"
        torch.manual_seed(seed)
        head = nn.Linear(x.shape[1], len(text), bias=False).to(device)
        if other:
            with torch.no_grad():
                head.weight.copy_(text)
        audio_batch = Batches(len(y), 4 if other else 8, 1000+2*seed, device)
        text_batch = Batches(len(text), 4, 1001+2*seed, device) if other else None
        opt = build_optimizer(head.parameters(), "adamw", config["lr"], config["wd"])
        sched = build_lr_scheduler(opt, "cosine", 50, 12800, warmup_type="linear", warmup_lr=1e-5)
        scale = float(np.exp(4.60517))
        best = -1
        for step in range(12800):
            ix = audio_batch.next()
            batch, targets = x[ix], y[ix]
            if other:
                iy = text_batch.next()
                batch = torch.cat((batch, text[iy]))
                targets = torch.cat((targets, iy))
            loss = F.cross_entropy(head(batch) * scale, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % 100 == 0:
                with torch.no_grad():
                    correct = int((head(vx).argmax(1) == vy).sum())
                if correct > best:
                    best, best_step = correct, step + 1
                    weights = head.weight.detach().cpu().clone()
        save_tensor(dest / "model.pt", weights)
        metrics = dict(config=config, validation_pct=100*best/len(vy), selected_step=best_step)
        save_json(path, metrics)
        return metrics


def run(subsets, shots_list, seeds, profile, device_name):
    device = resolve_device(device_name)
    prepare("esc50")
    data, digest = extract(device)
    maps = class_maps()
    lrs = (0.001,) if profile == "pilot" else (0.1, 0.01, 0.001, 0.0001)
    wds = (0.0,) if profile == "pilot" else (0.0, 0.01, 0.0001)
    for subset, shots in itertools.product(subsets, shots_list):
        records = []
        group = OUT / "audio" / f"esc-{subset}-{shots}shot-{profile}-{'_'.join(map(str,seeds))}"
        for fold in range(1, 6):
            parts, text, paths = split_fold(data, maps[subset], fold, shots)
            parts = [(F.normalize(x.to(device), dim=1), y.to(device)) for x, y in parts]
            text = F.normalize(text.to(device), dim=1)
            save_json(group / f"split-{fold}.json", dict(zip(("train", "validation", "test"), paths)))
            for seed, method in itertools.product(seeds, ("audio_only", "audio_text")):
                trials = []
                for lr, wd in itertools.product(lrs, wds):
                    config = dict(subset=subset, shots=shots, fold=fold, seed=seed, method=method,
                                  lr=lr, wd=wd, data=digest, split=fingerprint(paths), runtime=environment(device),
                                  implementation=file_hash(Path(__file__)))
                    dest = OUT / "audio" / "candidates" / fingerprint(config)
                    trials.append((candidate(config, parts, text, device, dest), dest))
                selected, dest = max(trials, key=lambda v: v[0]["validation_pct"])
                with torch.inference_mode():
                    weight = torch.load(dest / "model.pt", weights_only=True, map_location=device)
                    tx, ty = parts[2]
                    correct = int((F.linear(tx, weight).argmax(1) == ty).sum())
                row = dict(seed=seed, fold=fold, method=method, n_test=len(ty), correct=correct,
                           test_pct=100*correct/len(ty), validation_pct=selected["validation_pct"],
                           selected_step=selected["selected_step"], candidate=dest.name)
                records.append(row)
                write_csv(group / "per-fold-seed.csv", records, list(row))
                status(f"ESC-{subset} {shots}-shot fold={fold} seed={seed} {method} test={row['test_pct']:.2f}")
        rows_by_seed = [{m: statistics.mean(r["test_pct"] for r in records if r["seed"] == s and r["method"] == m)
                         for m in ("audio_only", "audio_text")} | {"seed": s} for s in seeds]
        save_json(group / "summary.json", dict(subset=subset, shots=shots, profile=profile, seeds=seeds,
                  five_fold_means=rows_by_seed, records=records,
                  protocol="Each seed averages the five overlapping test folds before computing the seed mean. "
                           "AudioCLIP train-mode acoustic features and the frozen aligned RN50 text encoder. "
                           "Eight audio examples per baseline update, four audio and four text examples for UML."))
