"""Pinned SUN397 text embeddings for the language-encoder comparison in Figure 32."""
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from .common import DOWNLOADS, OUT, VISION, environment, file_hash, fingerprint, run_lock, save_json, save_tensor, status
from .features import benchmark, text_examples
from engine.models.languagemodel import TextModel


MODELS = {
    "bert": ("google-bert/bert-large-uncased", "6da4b6a26a1877e173fca3225479512db81a5e5b",
             "28349a5c57338d0dca591bb95de533897c2399095c69d61e09604b46f444a4c4", 1024),
    "roberta": ("FacebookAI/roberta-large", "722cf37b1afa9454edce342e7895e588b6ff1d59",
                "047c85f0b96269cd62e6f732644f067004eebd95af5b5d35965ae2528f13bf38", 1024),
    "gpt2": ("openai-community/gpt2-large", "32b71b12589c2f8d625668d2335a01cac3249519",
             "5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce", 1280),
}


def model_files(name):
    repo, revision, digest, _ = MODELS[name]
    files = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    files += ["vocab.txt"] if name == "bert" else ["vocab.json", "merges.txt"]
    hub = DOWNLOADS / "huggingface/hub"
    path = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    if not all((path / f).is_file() for f in files):
        path = Path(snapshot_download(repo, revision=revision, allow_patterns=files, cache_dir=hub, token=False))
    hashes = {f: file_hash(path / f) for f in files}
    if hashes["model.safetensors"] != digest:
        raise ValueError(f"Weight checksum differs for {repo} revision {revision}")
    return path, hashes


@torch.inference_mode()
def check_pooling(name, model, prompts, vectors, device):
    errors = []
    for index in sorted({0, len(prompts)//2, len(prompts)-1}):
        tokens = model.tokenizer(prompts[index], truncation=True, return_tensors="pt").to(device)
        if name == "gpt2":
            hidden = model.model.transformer(**tokens, use_cache=False).last_hidden_state
            pooled = hidden.mean(dim=1)
        else:
            pooled = model.model(**tokens).last_hidden_state[:,0]
        expected = pooled[0].float().cpu()
        error = float((expected - vectors[index]).norm() / expected.norm().clamp_min(1e-12))
        if not 0 <= error <= 3e-4:
            raise ValueError(f"Native unpadded {name} embedding disagrees for caption {index}: {error}")
        errors.append(dict(row=index, relative_l2=error))
    return errors


@torch.inference_mode()
def extract(name, device, batch_size=16):
    repo, revision, _, width = MODELS[name]
    path, hashes = model_files(name)
    bench = benchmark("sun397")
    prompts, labels, missing = text_examples(bench, "sun397")
    classes = {str(k):v for k,v in bench.lab2cname.items()}
    if missing or set(labels) != set(bench.lab2cname):
        raise ValueError("The Figure 32 text features require the official SUN397 caption pool for all classes")
    ordered = hashlib.sha256(json.dumps(list(zip(labels,prompts)), ensure_ascii=False).encode()).hexdigest()
    config = dict(dataset="sun397", encoder=name, repo=repo, revision=revision, model_files=hashes, classes=classes,
                  prompts_sha256=ordered, rows=len(labels), dtype="float32", batch_size=batch_size,
                  pooling="last-layer non-padding token mean" if name == "gpt2" else "first token of the final hidden layer",
                  upstream_sha256=file_hash(VISION / "engine/models/languagemodel.py"),
                  extractor_sha256=file_hash(Path(__file__)), environment=environment(device))
    folder = OUT / "language-encoders/features" / name / fingerprint(config)
    with run_lock(folder):
        tensor, manifest = folder / "text.pt", folder / "manifest.json"
        if not manifest.is_file() or not tensor.is_file():
            model = TextModel(str(path)).eval().requires_grad_(False).to(device)
            vectors = []
            for start in range(0, len(prompts), batch_size):
                tokens = model.tokenizer(prompts[start:start+batch_size], padding=True, truncation=True, return_tensors="pt").to(device)
                vectors.append(model(tokens).float().cpu())
                if start % (batch_size * 100) == 0:
                    status(f"SUN397 {name} captions {min(start+batch_size,len(prompts))}/{len(prompts)}")
            x = torch.cat(vectors)
            if x.shape != (len(labels),width) or not torch.isfinite(x).all():
                raise ValueError(f"Invalid {name} caption features")
            checks = check_pooling(name, model, prompts, x, device)
            save_tensor(tensor, dict(x=x, y=torch.tensor(labels)))
            save_json(manifest, dict(config=config, sha256=file_hash(tensor), unpadded_replay=checks))
        meta = json.loads(manifest.read_text())
        if meta["config"] != config or file_hash(tensor) != meta["sha256"]:
            raise ValueError(f"Cached features differ from the {name} manifest")
        data = torch.load(tensor, map_location="cpu", weights_only=True)
        if data["x"].shape != (len(labels),width) or data["y"].tolist() != labels:
            raise ValueError(f"Stored SUN397 class order or embedding dimension differs for {name}")
    return data, meta, manifest
