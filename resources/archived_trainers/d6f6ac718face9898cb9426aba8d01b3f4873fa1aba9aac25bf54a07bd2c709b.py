"""Table 23 with public, normalized ImageNet ViT-B/16 features and audited inferred support."""
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from . import aligned, imagenet_vit_inputs as inputs, vision
from .assets import CLIP_WEIGHTS
from .audio_prototypes import prediction_hash
from .common import DOWNLOADS, OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import text_examples
from .report import write_csv
from engine.clip import clip


@torch.inference_mode()
def encode_text(device_name):
    device = resolve_device(device_name)
    folder = inputs.DEST / "text"
    roster = VISION / "indices/imagenet/shot_1-seed_1.json"
    classes = {r["label"]:r["classname"] for r in json.loads(roster.read_text())["train"]["data"]}
    prompts, labels, missing = text_examples(SimpleNamespace(lab2cname=classes), "imagenet")
    model_name, digest = CLIP_WEIGHTS["clip_vit_b16"]
    weights = DOWNLOADS / model_name
    if file_hash(weights) != digest or set(labels) != set(range(1000)) or missing:
        raise ValueError("Missing published checkpoint or ImageNet class descriptions")
    key = dict(weights_sha256=digest, class_names_sha256=file_hash(roster), prompt_fingerprint=fingerprint(list(zip(labels,prompts))),
               descriptors_sha256=file_hash(VISION / "descriptions/cupl/descriptors_imagenet.json"), environment=environment(device))
    with run_lock(folder):
        summary = folder / "summary.json"
        if summary.is_file():
            saved = json.loads(summary.read_text())
            if saved["configuration"] == key and all(file_hash(folder/p)==h for p,h in saved["files"].items()):
                return
        model, _ = clip.load(str(weights), device="cpu", jit=False)
        model.float().eval().requires_grad_(False).to(device)
        vectors = []
        for start in range(0, len(prompts), 128):
            tokens = clip.tokenize(prompts[start:start+128], truncate=True).to(device)
            vectors.append(F.normalize(model.encode_text(tokens).float()).cpu())
        x = torch.cat(vectors)
        if x.shape != (len(prompts), 512) or not torch.isfinite(x).all():
            raise ValueError("Unexpected text feature dimensions")
        rows = [dict(label=i, prompt=p) for i,p in zip(labels,prompts,strict=True)]
        write_csv(folder / "prompts.csv", rows, ["label","prompt"])
        save_tensor(folder / "features.pt", dict(x=x,y=torch.tensor(labels)))
        save_json(summary,dict(configuration=key, prompts=len(prompts), classes=len(classes),
                               files={p:file_hash(folder/p) for p in ("features.pt","prompts.csv")}))
        status(f"Encoded {len(prompts)} released ImageNet descriptions")


def load():
    image_dir, text_dir = inputs.DEST / "inputs", inputs.DEST / "text"
    im = json.loads((image_dir / "summary.json").read_text())
    tx = json.loads((text_dir / "summary.json").read_text())
    if any(file_hash(folder/p)!=h for folder,meta in ((image_dir,im),(text_dir,tx)) for p,h in meta["files"].items()):
        raise ValueError("The verified image or text evidence has changed")
    for seed in ("2", "3"):
        check = im["anchors"][seed]
        if check["checked"] != 8000 or check["high_confidence"] < 4000 or check["agreements"]/check["high_confidence"] < .95:
            raise ValueError("Insufficient support for the inferred training row order on held-aside anchor seeds")
    image = torch.load(image_dir/"features.pt", weights_only=True, map_location="cpu")
    text = torch.load(text_dir/"features.pt", weights_only=True, map_location="cpu")
    identity = dict(image=file_hash(image_dir / "summary.json"), text=file_hash(text_dir / "summary.json"))
    return image, text, json.loads((image_dir / "splits.json").read_text()), identity


def train_cell(images, texts, splits, identity, k, profile, device):
    folder = inputs.DEST / "table23" / profile / f"{k}shot"
    base = dict(dataset="imagenet", aligned_encoder="clip_vit_b16", shots=k, classes=1000, image_dim=512,
                text_dim=512, batch_size=32, learn_scale=False, logit=4.60517, max_steps=12800, patience=5,
                features=identity, environment=environment(device), trainer=file_hash(Path(vision.__file__)),
                protocol="inferred image support and unit-normalized image and text embeddings")
    experiment = fingerprint(dict(config=base, profile=profile, runner=file_hash(Path(__file__))))
    with run_lock(folder):
        summary = folder / "summary.json"
        if summary.is_file():
            old = json.loads(summary.read_text())
            if old["identity"]==experiment and all(file_hash(folder/p)==h for p,h in old["files"].items()):
                return
        positions = {name:i for i,name in enumerate(images["paths"])}
        target = dict(x=images["test_x"], y=images["test_y"])
        alternative = dict(x=images["second_test"], y=images["test_y"])
        runs, candidates, predictions = [], [], {}
        for seed in inputs.SEEDS:
            parts = []
            for part in ("train","val"):
                indices = [positions[name] for name in splits[f"{k}/{seed}/{part}"]]
                parts.append(dict(x=images["support"][indices], y=images["y"][indices]))
            tr, va = parts
            split_sha = file_hash(VISION / f"indices/imagenet/shot_{k}-seed_{seed}.json")
            for arm in aligned.METHODS:
                options = []
                for lr, wd, alpha, text_shots in aligned.settings(profile, arm!="unimodal"):
                    config = dict(base, seed=seed, method=arm, split_sha256=split_sha, lr=lr, wd=wd, alpha=alpha, text_shots=text_shots)
                    path = inputs.DEST / "candidates" / fingerprint(config)
                    fit = vision.fit(config,tr,va,texts if arm!="unimodal" else None,device,path)
                    if fit["config"]!=config:
                        raise ValueError("Table 23 candidate identity changed")
                    options.append((fit, path))
                selected, path = max(options,key=lambda item:item[0]["validation_pct"])
                model = vision.make_probe(selected["config"],device)
                weights = torch.load(path/"model.pt",weights_only=True,map_location=device)
                model.load_state_dict(weights)
                val_pred, val_pct = vision.classify(model,va,device)
                if abs(val_pct-selected["validation_pct"])>1e-9:
                    raise ValueError("Table 23 validation decisions failed replay")
                pred, score = vision.classify(model,target,device)
                second, second_score = vision.classify(model,alternative,device)
                selected_sha = file_hash(path/"model.pt")
                with torch.inference_mode():
                    w = weights["head.weight"].cpu().double()
                    for part, expected in ((va, val_pred),(target,pred),(alternative,second)):
                        for start in range(0,len(part["y"]),512):
                            scores = part["x"][start:start+512].double() @ w.T
                            chosen = expected[start:start+len(scores)]
                            if (scores.amax(1)-scores.gather(1,chosen[:,None]).flatten()).max()>2e-6:
                                raise ValueError("An independent double-precision replay changed a classifier decision")
                predictions[f"{seed}/{arm}"] = dict(test=pred.to(torch.int16),second=second.to(torch.int16),validation=val_pred.to(torch.int16))
                runs.append(dict(seed=seed,method=arm,validation_pct=val_pct,selected_step=selected["selected_step"],test_pct=score,
                                 correct=int((pred==target["y"]).sum()),total=len(pred),second_test_pct=second_score,
                                 second_agrees=int((pred==second).sum()),checkpoint_sha256=selected_sha,
                                 predictions_sha256=prediction_hash(pred),candidate=path.relative_to(OUT).as_posix(),split_sha256=split_sha))
                for fit, candidate in options:
                    candidates.append(dict(seed=seed,method=arm,candidate=candidate.name,validation_pct=fit["validation_pct"],
                                           settings_sha256=file_hash(candidate/"validation.json"),selected=candidate==path))
                status(f"Table 23 ImageNet {profile} {k}-shot seed {seed} {arm}: {score:.2f}%")
        rows = []
        for arm in aligned.METHODS:
            chosen = [r for r in runs if r["method"]==arm]
            percentage = float(np.mean([r["test_pct"] for r in chosen]))
            paper = aligned.reference("clip_vit_b16","imagenet",k,arm)
            rows.append(dict(method=arm,local_pct=percentage,paper_pct=paper,gap_pp=percentage-paper,
                             second_test_pct=float(np.mean([r["second_test_pct"] for r in chosen]))))
        write_csv(folder/"per-run.csv",runs,list(runs[0]))
        write_csv(folder/"candidates.csv",candidates,list(candidates[0]))
        write_csv(folder/"comparison.csv",rows,list(rows[0]))
        save_tensor(folder/"decisions.pt",dict(paths=images["test_paths"], y=images["test_y"],predictions=predictions))
        files=("per-run.csv","candidates.csv","comparison.csv","decisions.pt")
        save_json(summary,dict(identity=experiment,profile=profile,shots=k,seeds=list(inputs.SEEDS),evidence=identity,comparison=rows,
                               runs=len(runs),validation_candidates=len(candidates),files={p:file_hash(folder/p) for p in files}))


def run(shots, profiles, device_name):
    torch.set_num_threads(2)
    device = resolve_device(device_name)
    image, text, splits, identity = load()
    for profile, k in itertools.product(profiles, shots):
        train_cell(image, text, splits, identity, k, profile, device)
        from .report import report
        report()
