"""Reconstruct the audio-only and unaligned audio/text arms of Figure 6."""
import itertools
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from . import audio, llama_stream, vision
from .assets import MODELS, model_path, prepare
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import text_examples
from .report import write_csv

# Relative increases printed over the audio-plus-text bars in the supplied v1 Figure 6.
PAPER_GAINS = {19: {1: 11.5, 2: 9.8, 4: 6.6}, 27: {1: 8.4, 2: 15.9, 4: 2.4}}


def descriptions(ids, device):
    split = VISION / "indices" / "imagenet" / "shot_1-seed_1.json"
    names = {r["label"]: r["classname"] for r in json.loads(split.read_text())["train"]["data"] if r["label"] in ids}
    if set(names) != set(ids):
        raise ValueError("Missing published ImageNet labels for the ESC mapping")
    prompts, labels, missing = text_examples(SimpleNamespace(lab2cname=names), "imagenet")
    spec = dict(model=MODELS["text"], prompts=fingerprint(list(zip(prompts, labels))), runtime=environment(device),
                decoder=file_hash(Path(llama_stream.__file__)), batch=16, missing=missing)
    directory = OUT / "audio-unaligned" / "text" / fingerprint(spec)
    path = directory / "features.pt"
    with run_lock(directory):
        manifest = directory / "source.json"
        if not (path.exists() and manifest.exists()):
            vectors = llama_stream.pooled_embeddings(model_path("text"), prompts, device, 16)
            if vectors.shape != (len(labels), 3200) or not torch.isfinite(vectors).all():
                raise ValueError("Invalid OpenLLaMA caption embeddings")
            save_tensor(path, dict(x=vectors, y=torch.tensor(labels)))
            save_json(manifest, dict(config=spec, sha256=file_hash(path), counts_by_label={i:labels.count(i) for i in ids}))
        digest = file_hash(path)
        if json.loads(manifest.read_text())["sha256"] != digest:
            raise ValueError("Caption embedding cache checksum mismatch")
        return torch.load(path, weights_only=True, map_location="cpu"), digest, missing


def run(subsets, shots_list, seeds, profile, device_name, text_device):
    device = resolve_device(device_name)
    prepare("esc50")
    maps = audio.class_maps()
    # The aligned comparison already cached the specified train-mode AudioCLIP embeddings on CPU.
    acoustic, acoustic_sha = audio.extract(torch.device("cpu"))
    captions, text_sha, missing = descriptions(sorted(maps[27]), resolve_device(text_device))
    methods = ("unimodal", "uml", "uml_init")
    for subset, shots in itertools.product(subsets, shots_list):
        directory = OUT / "audio-unaligned" / f"esc-{subset}-{shots}shot-{profile}-{'_'.join(map(str,seeds))}"
        with run_lock(directory):
            rows = []
            ids = sorted(maps[subset])
            blocks = [torch.where(captions["y"] == label)[0] for label in ids]
            texts = dict(x=captions["x"][torch.cat(blocks)], y=torch.repeat_interleave(torch.arange(len(ids)),
                         torch.tensor([len(b) for b in blocks])))
            for fold in range(1, 6):
                parts, _, paths = audio.split_fold(acoustic, maps[subset], fold, shots)
                tr, va, te = [dict(x=x, y=y) for x, y in parts]
                save_json(directory / f"split-{fold}.json", dict(zip(("train","validation","test"), paths)))
                for seed, method in itertools.product(seeds, methods):
                    use_text = method != "unimodal"
                    base = dict(dataset=f"imagenet_esc_{subset}", shots=shots, fold=fold, seed=seed, method=method,
                                  image_dim=tr["x"].shape[1], text_dim=texts["x"].shape[1] if method != "unimodal" else 0,
                                  classes=len(ids), max_steps=12800,
                                  split=fingerprint(paths), audio_sha256=acoustic_sha, text_sha256=text_sha if method != "unimodal" else None,
                                  environment=environment(device), trainer=file_hash(Path(vision.__file__)),
                                  implementation=file_hash(Path(__file__)))
                    grid = ([(0.001, 0., 8, True, 1. if use_text else 0., "average" if use_text else "none")]
                            if profile=="pilot" else vision.hyperparams("paper", use_text))
                    candidates = []
                    for lr, wd, batch, scale, alpha, text_shots in grid:
                        config = dict(base, lr=lr, wd=wd, batch_size=batch, learn_scale=scale, alpha=alpha, text_shots=text_shots)
                        dest = OUT / "audio-unaligned" / "candidates" / fingerprint(config)
                        candidates.append((vision.fit(config, tr, va, texts if use_text else None, device, dest), dest))
                    selected, dest = max(candidates, key=lambda t: t[0]["validation_pct"])
                    model = vision.make_probe(selected["config"], device)
                    model.load_state_dict(torch.load(dest / "model.pt", map_location=device, weights_only=True))
                    pred, score = vision.classify(model, te, device)
                    rows.append(dict(fold=fold, seed=seed, method=method, n_test=len(pred), correct=int((pred==te["y"]).sum()),
                                     test_pct=score, validation_pct=selected["validation_pct"],
                                     selected_step=selected["selected_step"], candidate=dest.name))
                write_csv(directory / "per-fold-seed.csv", rows, list(rows[0]))
                status(f"Figure 6 ESC-{subset} {shots}-shot fold {fold} finished")
            seed_means = [{m: statistics.mean(r["test_pct"] for r in rows if r["seed"]==s and r["method"]==m)
                           for m in methods} | {"seed": s} for s in seeds]
            save_json(directory / "summary.json", dict(subset=subset, shots=shots, seeds=seeds, profile=profile, five_fold_means=seed_means,
                      missing_imagenet_descriptions=missing, paper_gain_pct=PAPER_GAINS[subset][shots],
                      protocol="Frozen AudioCLIP ES-ResNeXt acoustic embeddings and OpenLLaMA-3B-v2 CuPL descriptions. "
                               "One acoustic batch per update in all arms. UML also draws an independent text batch "
                               "from class-averaged captions. Both regular and text-initialized UML are reported because "
                               "Figure 6 gives a single audio-plus-text bar. The pilot fixes AdamW at 0.001, batch 8 and patience 10."))
