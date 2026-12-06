"""Run the Table 1 LR grid with the original trainer and preserve evidence for divergent fits."""
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from . import ssl_vision
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status


RATES = (.0001, .001, .01)


def failure(folder, config):
    path = folder / "nonfinite.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    if (result["config"] != config or result["completed_epochs"] != config["epochs"]
            or result["checkpoint_sha256"] != file_hash(folder / "training-state.pt")
            or not any(r["nonfinite_values"] for r in result["embeddings"].values())
            or (folder / "validation.json").is_file()):
        raise ValueError(f"Invalid numerical-failure evidence at {folder}")
    return result


def best_rate(options, rates, seeds):
    valid = [lr for lr in rates if all(options[lr,s][1]["validation_pct"] is not None and
                                       math.isfinite(options[lr,s][1]["validation_pct"]) for s in seeds)]
    if not valid:
        raise ValueError("No learning rate has a finite validation score for every requested seed")
    return max(valid, key=lambda lr: statistics.mean(options[lr,s][1]["validation_pct"] for s in seeds))


def candidate(config, images, labels, texts, device, folder):
    previous = failure(folder, config)
    if previous:
        return previous
    try:
        return ssl_vision.candidate(config, images, labels, texts, device, folder)
    except ValueError as exc:
        if not any(term in str(exc).lower() for term in ("nan", "infinity", "non-finite", "too large for dtype")):
            raise
        reason = str(exc).splitlines()[0]
    with run_lock(folder):
        previous = failure(folder, config)
        if previous:
            return previous
        state = folder / "training-state.pt"
        original = torch.load(state, map_location="cpu", mmap=True, weights_only=True)
        if original["completed_epochs"] != config["epochs"]:
            raise ValueError("The failed linear probe did not follow a full training run")
        model = ssl_vision.SequenceUML(config["image_dim"], config["text_dim"], config["positions"]).to(device)
        model.load_state_dict(original["model"])
        parameters = {k:int((~v.isfinite()).sum()) for k,v in original["model"].items()}
        embeddings = {}
        for split, x in zip(("train","val"), images[:2], strict=True):
            hidden = ssl_vision.image_embedding(model, x, device)
            bad = ~np.isfinite(hidden)
            embeddings[split] = dict(examples=len(x), coordinates=hidden.size,
                                     affected_examples=int(bad.any(axis=1).sum()), nonfinite_values=int(bad.sum()))
        if not any(row["nonfinite_values"] for row in embeddings.values()):
            raise ValueError(f"The reported probe failure could not be reproduced: {reason}")
        result = dict(config=config, status="nonfinite", validation_pct=None, error=reason, completed_epochs=original["completed_epochs"],
                      checkpoint_sha256=file_hash(state), nonfinite_parameters=parameters, embeddings=embeddings,
                      verification_sha256=file_hash(Path(__file__)))
        save_json(folder / "nonfinite.json", result)
        status(f"{config['dataset']} {config['method']} LR {config['lr']:g} seed {config['seed']} finished {config['epochs']} epochs with non-finite embeddings")
        return result


def run(dataset, seeds, epochs, device_name):
    device = resolve_device(device_name)
    images, labels, texts, tokens = ssl_vision.load(dataset, device)
    settings = dict(dataset=dataset, batch_size=32, epochs=epochs, image_dim=images[0].shape[-1],
                    text_dim=texts[0].shape[-1], positions=max(images[0].shape[1], max(len(t) for t in texts)),
                    width=256, layers=4, heads=4, tokens=tokens, environment=environment(device),
                    implementation=file_hash(Path(ssl_vision.__file__)))
    records, failures = [], []
    for method in ("unimodal", "uml"):
        options = {}
        for lr in RATES:
            for seed in seeds:
                config = dict(settings, lr=lr, method=method, seed=seed)
                folder = OUT / "ssl/candidates" / fingerprint(config)
                result = candidate(config, images, labels, texts, device, folder)
                if result["config"] != config:
                    raise ValueError("A Table 1 grid candidate has a different training configuration")
                options[lr,seed] = (folder,result)
                if result.get("status") == "nonfinite":
                    failures.append(dict(method=method, lr=lr, seed=seed, candidate=folder.name, evidence_sha256=file_hash(folder / "nonfinite.json")))
        winner = best_rate(options, RATES, seeds)
        for seed in seeds:
            folder, fit = options[winner,seed]
            with run_lock(folder):
                test = folder / "test.json"
                if not test.is_file():
                    model = ssl_vision.SequenceUML(settings["image_dim"], settings["text_dim"], settings["positions"]).to(device)
                    model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
                    probe = torch.load(folder / "probe.pt", map_location="cpu", weights_only=True)
                    x = torch.from_numpy(ssl_vision.image_embedding(model, images[2], device)).double()
                    scores = x @ probe["weights"].T + probe["bias"]
                    if not scores.isfinite().all():
                        raise ValueError("A validation-selected finite model has non-finite held-out logits")
                    index = (scores[:,0]>0).long() if scores.shape[1]==1 else scores.argmax(1)
                    correct = int((probe["classes"][index] == torch.from_numpy(labels[2])).sum())
                    save_json(test, dict(n_test=len(x), correct=correct, test_pct=100*correct/len(x)))
                records.append(dict(**fit, **json.loads(test.read_text()), seed=seed, method=method))
    dest = OUT / "ssl" / f"{dataset}-lr-grid-{epochs}epochs-{'_'.join(map(str,seeds))}.json"
    save_json(dest, dict(dataset=dataset, profile="lr-grid", records=records, paper=ssl_vision.TARGETS[dataset],
                         nonfinite_candidates=failures, selection_sha256=file_hash(Path(__file__)),
                         assumptions="The original patch/token trainer uses Adam, equal stream losses, learned positions and a logistic probe. "
                         "Each rate must produce a finite validation score for every seed. Divergent seeds retain their full checkpoints."))
    status(f"Saved {dest}")
