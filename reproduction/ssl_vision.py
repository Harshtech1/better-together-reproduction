"""Reconstruct the self-supervised standard vision/text comparison in Table 1."""
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .ssl_tokens import load

TARGETS = {"oxford_pets": (85.04, 86.32), "dtd": (78.13, 78.49), "ucf101": (79.86, 80.98)}


class SequenceUML(nn.Module):
    def __init__(self, image_dim, text_dim, max_tokens):
        super().__init__()
        width = 256
        self.inputs = nn.ModuleDict({m: nn.Linear(d, width) for m, d in (("image", image_dim), ("text", text_dim))})
        self.outputs = nn.ModuleDict({m: nn.Linear(width, d) for m, d in (("image", image_dim), ("text", text_dim))})
        self.positions = nn.Embedding(max_tokens, width)
        layer = nn.TransformerEncoderLayer(width, nhead=4, batch_first=True)
        self.shared = nn.TransformerEncoder(layer, num_layers=4, enable_nested_tensor=False)

    def encode(self, x, modality, lengths=None):
        pos = torch.arange(x.shape[1], device=x.device)
        x = self.inputs[modality](x) + self.positions(pos)
        invalid = pos[None, :] >= lengths[:, None] if lengths is not None else None
        mask = torch.ones((len(pos), len(pos)), dtype=torch.bool, device=x.device).triu(1)
        return self.shared(x, mask=mask, src_key_padding_mask=invalid, is_causal=True)

    def loss(self, x, modality, lengths=None):
        hidden = self.encode(x, modality, lengths)
        pred = self.outputs[modality](hidden[:, :-1])
        target = x[:, 1:]
        if lengths is not None:
            valid = torch.arange(1, x.shape[1], device=x.device)[None, :] < lengths[:, None]
            pred, target = pred[valid], target[valid]
        return F.mse_loss(pred, target)


@torch.inference_mode()
def image_embedding(model, images, device):
    model.eval()
    result = [model.encode(x.to(device), "image").mean(1).cpu().numpy() for x in images.split(32)]
    return np.concatenate(result)


def candidate(config, images, labels, texts, device, directory):
    with run_lock(directory):
        metrics = directory / "validation.json"
        if metrics.exists() and (directory / "model.pt").is_file():
            return json.loads(metrics.read_text())
        torch.manual_seed(config["seed"])
        model = SequenceUML(config["image_dim"], config["text_dim"], config["positions"]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
        gx = torch.Generator().manual_seed(1000 + 2 * config["seed"])
        gy = torch.Generator().manual_seed(1001 + 2 * config["seed"])
        batch = config["batch_size"]
        epoch_file = directory / "training-state.pt"
        start_epoch = 0
        if epoch_file.exists():
            previous = torch.load(epoch_file, map_location="cpu", weights_only=True)
            model.load_state_dict(previous["model"])
            opt.load_state_dict(previous["optimizer"])
            gx.set_state(previous["gx"])
            gy.set_state(previous["gy"])
            torch.set_rng_state(previous["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(previous["gpu_rng"], device)
            start_epoch = previous["completed_epochs"]
            del previous
        for epoch in range(start_epoch, config["epochs"]):
            model.train()
            text_order = torch.empty(0, dtype=torch.long)
            for ix in torch.randperm(len(images[0]), generator=gx).split(batch):
                loss = model.loss(images[0][ix].to(device), "image")
                if config["method"] == "uml":
                    if len(text_order) < len(ix):
                        text_order = torch.cat((text_order, torch.randperm(len(texts), generator=gy)))
                    iy, text_order = text_order[:len(ix)], text_order[len(ix):]
                    seq = [texts[i] for i in iy.tolist()]
                    lengths = torch.tensor([len(t) for t in seq], device=device)
                    loss = loss + model.loss(pad_sequence(seq, batch_first=True).to(device), "text", lengths)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch == 0 or (epoch + 1) % 10 == 0:
                status(f"{config['dataset']} SSL {config['method']} seed={config['seed']} epoch={epoch+1}")
            if (epoch + 1) % 5 == 0 or epoch + 1 == config["epochs"]:
                save_tensor(epoch_file, dict(completed_epochs=epoch+1, model=model.state_dict(), optimizer=opt.state_dict(),
                                             gx=gx.get_state(), gy=gy.get_state(), cpu_rng=torch.get_rng_state(),
                                             gpu_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
        xtrain = image_embedding(model, images[0], device)
        probe = LogisticRegression(max_iter=1000, random_state=config["seed"]).fit(xtrain, labels[0])
        val = probe.score(image_embedding(model, images[1], device), labels[1])
        save_tensor(directory / "model.pt", {k: v.cpu() for k, v in model.state_dict().items()})
        save_tensor(directory / "probe.pt", dict(weights=torch.tensor(probe.coef_), bias=torch.tensor(probe.intercept_),
                                               classes=torch.tensor(probe.classes_)))
        info = dict(config=config, validation_pct=100*float(val))
        save_json(metrics, info)
        epoch_file.unlink(missing_ok=True)
        return info


def run(name, seeds, profile, epochs, device_name):
    device = resolve_device(device_name)
    images, labels, texts, source = load(name, device)
    settings = dict(dataset=name, batch_size=32, epochs=epochs, image_dim=images[0].shape[-1],
                    text_dim=texts[0].shape[-1], positions=max(images[0].shape[1], max(len(t) for t in texts)),
                    width=256, layers=4, heads=4, tokens=source, environment=environment(device),
                    implementation=file_hash(Path(__file__)))
    lrs = [0.0001] if profile == "pilot" else [0.0001, 0.001, 0.01]
    records = []
    for method in ("unimodal", "uml"):
        trials = []
        for lr in lrs:
            fits = []
            for seed in seeds:
                config = dict(settings, lr=lr, seed=seed, method=method)
                dest = OUT / "ssl" / "candidates" / fingerprint(config)
                fits.append((candidate(config, images, labels, texts, device, dest), dest))
            trials.append(fits)
        selected = max(trials, key=lambda fits: statistics.mean(v["validation_pct"] for v, _ in fits))
        for fit, dest in selected:
            with run_lock(dest):
                path = dest / "test.json"
                if not path.exists():
                    model = SequenceUML(settings["image_dim"], settings["text_dim"], settings["positions"]).to(device)
                    model.load_state_dict(torch.load(dest / "model.pt", weights_only=True, map_location=device))
                    probe = torch.load(dest / "probe.pt", weights_only=True, map_location="cpu")
                    x = torch.from_numpy(image_embedding(model, images[2], device)).double()
                    pred = probe["classes"][(x @ probe["weights"].T + probe["bias"]).argmax(1)]
                    correct = int((pred == torch.from_numpy(labels[2])).sum())
                    save_json(path, dict(n_test=len(pred), correct=correct, test_pct=100*correct/len(pred)))
                records.append(dict(**fit, **json.loads(path.read_text()), seed=fit["config"]["seed"], method=method))
    dest = OUT / "ssl" / f"{name}-{profile}-{epochs}epochs-{'_'.join(map(str,seeds))}.json"
    save_json(dest, dict(dataset=name, profile=profile, records=records, paper=TARGETS[name],
                         assumptions="Patch sequences include the frozen DINO class token. Text padding is masked in the loss. "
                         "The reconstruction uses learned positions, Adam, equal stream losses and a logistic probe. "
                         "The per-regime optimizer settings and exact seeds for this table are unreported."))
    status(f"Saved {dest}")
