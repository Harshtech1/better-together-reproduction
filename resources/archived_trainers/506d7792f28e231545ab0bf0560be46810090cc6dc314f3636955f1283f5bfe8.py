"""SUN397 prompt granularity and text-shot experiments for v1 Figures 33–35."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch

from . import vision
from .assets import MODELS, model_path
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import benchmark, load_features, verify_splits
from .llama_stream import pooled_embeddings
from .prompt_reference import TEXT_SHOTS
from .ratio import draw_indices
from .report import write_csv
from engine.templates import get_templates


def vanilla_features(classes, device):
    template, = get_templates("sun397", "vanilla")
    labels = sorted(classes)
    prompts = [template.format(classes[label].replace("_", " ")) for label in labels]
    config = dict(model=list(MODELS["text"]), prompts=prompts, labels=labels, batch_size=16, batches_per_group=25,
                  decoder=file_hash(Path(__file__).with_name("llama_stream.py")), environment=environment(device))
    directory = OUT/"prompts"/"features"/fingerprint(config)
    with run_lock(directory):
        path, manifest = directory/"features.pt", directory/"manifest.json"
        if not manifest.exists() or not path.is_file():
            vectors = pooled_embeddings(model_path("text"), prompts, device, 16, batches_per_group=25)
            if vectors.ndim != 2 or len(vectors) != len(labels) or not torch.isfinite(vectors).all():
                raise ValueError("Invalid frozen class-name embeddings")
            save_tensor(path, dict(x=vectors, y=torch.tensor(labels)))
            save_json(manifest, dict(config=config, sha256=file_hash(path)))
        info = json.loads(manifest.read_text())
        if info["config"] != config or file_hash(path) != info["sha256"]:
            raise ValueError("Class-name feature manifest disagrees with the tensor cache")
        return torch.load(path, map_location="cpu", weights_only=True), info["sha256"], str(manifest.relative_to(OUT))


def prompt_order(labels, seed, classes):
    if torch.unique(labels, sorted=True).tolist() != list(range(classes)):
        raise ValueError("The SUN397 experiment requires a caption pool for every image class")
    groups = draw_indices(labels, seed)
    if min(map(len, groups)) < max(TEXT_SHOTS):
        raise ValueError("A SUN397 class has fewer prompts than the largest published budget")
    return [group[:max(TEXT_SHOTS)].tolist() for group in groups]


def conditions(study):
    yield "none", 0, "unimodal"
    if study == "granularity":
        for prompt in ("vanilla", "cupl"):
            for method in ("uml", "uml_init"):
                yield prompt, None, method
    elif study == "counts":
        for n in TEXT_SHOTS[1:]:
            for method in ("uml", "uml_init"):
                yield "count", n, method
    else:
        raise ValueError(f"Unknown prompt study {study}")


def settings(profile, prompt):
    # Integer text budgets sample individual descriptions before initialization and training.
    # Averaging or resampling within that subset would change the treatment.
    grid = vision.hyperparams(profile, prompt != "none")
    return dict.fromkeys((*h[:5], "selected" if prompt == "count" else "average" if prompt == "vanilla" else h[5]) for h in grid)


def fit_condition(base, tr, val, test, text, prompt, count, profile, device):
    candidates = []
    parameters = ("lr", "wd", "batch_size", "learn_scale", "alpha", "text_shots")
    collection = "vision" if prompt in ("none", "cupl") else "prompts"
    for values in settings(profile, prompt):
        config = {**base, **dict(zip(parameters, values))}
        directory = OUT/collection/"candidates"/fingerprint(config)
        fit = vision.fit(config, tr, val, text, device, directory)
        if fit["config"] != config:
            raise ValueError(f"Candidate configuration differs at {directory}")
        candidates.append((fit, directory))
    selected, winner = max(candidates, key=lambda candidate: candidate[0]["validation_pct"])
    with run_lock(winner):
        model = vision.make_probe(selected["config"], device)
        model.load_state_dict(torch.load(winner/"model.pt", map_location=device, weights_only=True))
        pred, pct = vision.classify(model, test, device)
        result = dict(test_pct=pct, n_test=len(pred), correct=int((pred==test["y"]).sum()))
        path = winner/"test.json"
        if path.exists() and json.loads(path.read_text()) != result:
            raise ValueError(f"Held-out replay disagrees with the stored score in {winner}")
        save_json(path, result)
    common = dict(seed=base["seed"], method=base["method"], prompt=prompt, text_shots_per_class=count)
    record = dict(**common, **result, validation_pct=selected["validation_pct"], selected_step=selected["selected_step"],
                  candidate=str(winner.relative_to(OUT)), checkpoint_sha256=file_hash(winner/"model.pt"),
                  prediction_sha256=hashlib.sha256(pred.numpy().astype("<i8").tobytes()).hexdigest())
    scores = [dict(**common, candidate=str(folder.relative_to(OUT)), validation_pct=fit["validation_pct"],
                   selected=(folder==winner)) for fit,folder in candidates]
    return record, scores


def comparisons(study, shots, seeds, records):
    refs = Path(__file__).with_name("prompt_reference.csv")
    results = []
    with refs.open(newline="") as f:
        for row in csv.DictReader(f):
            figure = int(row["figure"])
            if int(row["shots"]) != shots or (figure == 35) != (study == "counts"):
                continue
            count = int(row["text_shots"]) if row["text_shots"] else None
            prompt, method = row["prompt"], row["method"]
            # Both zero-text curves in Figure 35 show the same native image-only baseline.
            key = ("none", 0, "unimodal") if prompt == "none" or count == 0 else (prompt, count, method)
            scores = [r for r in records if (r["prompt"], r["text_shots_per_class"], r["method"]) == key]
            if sorted(r["seed"] for r in scores) != sorted(seeds):
                raise ValueError(f"Incomplete prompt experiment for {key}, {shots} image shots")
            values = [r["test_pct"] for r in scores]
            local, paper = statistics.mean(values), float(row["paper_plot_pct"])
            results.append(dict(figure=figure, shots=shots, method=method, prompt=prompt, text_shots=count,
                                local_pct=local, seed_sd=statistics.stdev(values) if len(seeds)>1 else None,
                                paper_plot_pct=paper, gap_pp=local-paper))
    if len(results) != (16 if study == "counts" else 6):
        raise ValueError(f"Incomplete published reference for {study}, {shots} shots")
    return results


def run(study, shots_list, seeds, profile, device_name, feature_device):
    device = resolve_device(device_name)
    bench = benchmark("sun397")
    verify_splits(bench)
    vanilla = vanilla_sha = manifest = None
    if study == "granularity":
        vanilla, vanilla_sha, manifest = vanilla_features(bench.lab2cname, resolve_device(feature_device))
    image, imeta = load_features("sun397", "image")
    captions, tmeta = load_features("sun397", "text")
    classes = len(bench.lab2cname)
    labels = {str(k):v for k,v in bench.lab2cname.items()}
    if any(meta["config"]["classes"] != labels for meta in (imeta, tmeta)):
        raise ValueError("SUN397 image and text class indices must agree")
    orders = {s: prompt_order(captions["y"], s, classes) for s in seeds} if study == "counts" else {}
    base = dict(dataset="sun397", max_steps=12800, classes=classes, image_dim=image["train"]["x"].shape[1],
                image_sha256=imeta["sha256"], implementation=file_hash(Path(vision.__file__)), environment=environment(device))
    for shots in shots_list:
        directory = OUT/"prompts"/study/f"{shots}shot-{profile}-{'_'.join(map(str,seeds))}"
        splits = {s:vision.split_for_seed(image, "sun397", shots, s) for s in seeds}
        protocol = dict(study=study, shots=shots, seeds=seeds, profile=profile, trainer=base, cupl_sha256=tmeta["sha256"],
                        implementation=file_hash(Path(__file__)), vanilla_manifest=manifest, vanilla_sha256=vanilla_sha,
                        paper_reference_sha256=file_hash(Path(__file__).with_name("prompt_reference.csv")),
                        splits={str(s):splits[s][2] for s in seeds})
        with run_lock(directory):
            save_json(directory/"protocol.json", protocol)
            if orders:
                save_json(directory/"prompt-indices.json", orders)
            records, validation = [], []
            for seed in seeds:
                tr, val, split_hash = splits[seed]
                for prompt, count, method in conditions(study):
                    text, digest = None, None
                    config = dict(base, shots=shots, seed=seed, method=method, split_sha256=split_hash)
                    if prompt == "vanilla":
                        text, digest = vanilla, vanilla_sha
                    elif prompt == "cupl":
                        text, digest = captions, tmeta["sha256"]
                    elif prompt == "count":
                        indices = torch.tensor([idx for group in orders[seed] for idx in group[:count]])
                        text = {k:captions[k][indices] for k in ("x","y")}
                        digest = tmeta["sha256"]
                        config["text_indices_sha256"] = hashlib.sha256(indices.numpy().astype("<i8").tobytes()).hexdigest()
                    config.update(text_sha256=digest, text_dim=text["x"].shape[1] if text is not None else 0)
                    record, candidates = fit_condition(config, tr, val, image["test"], text, prompt, count, profile, device)
                    records.append(record)
                    validation.extend(candidates)
                    write_csv(directory/"per-seed.csv", records, list(records[0]))
                    status(f"SUN397 {study} {shots}-shot seed {seed} {prompt} {count if count is not None else ''} {method}: {record['test_pct']:.2f}%")
            results = comparisons(study, shots, seeds, records)
            write_csv(directory/"validation.csv", validation, list(validation[0]))
            write_csv(directory/"comparison.csv", results, list(results[0]))
            save_json(directory/"summary.json", dict(protocol=protocol, comparison=results, fits=len(validation), checkpoints=len(records)))
