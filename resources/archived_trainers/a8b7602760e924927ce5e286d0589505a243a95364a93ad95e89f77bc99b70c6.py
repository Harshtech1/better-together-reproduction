"""Reconstruction of the fixed-sample-budget experiment in Appendix E.14."""
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .common import OUT, atomic_write, environment, file_hash, resolve_device, save_json, status


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = nn.ModuleList(nn.Linear(50, 128) for _ in range(2))
        self.encoder = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))
        self.decoder = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 128))
        self.outputs = nn.ModuleList(nn.Linear(128, 50) for _ in range(2))

    def forward(self, x, modality):
        return self.outputs[modality](self.decoder(self.encoder(self.inputs[modality](x))))


def generate(seed):
    g = torch.Generator().manual_seed(seed)
    maps = [(torch.randn(10, 50, generator=g) / 10**0.5,
             torch.randn(5, 50, generator=g) / 5**0.5) for _ in range(2)]

    def draw(n, kind, attenuated=False):
        shared = torch.randn(n, 10, generator=g)
        if attenuated:
            shared[:, 1:] *= 0.05
        unique = torch.randn(n, 5, generator=g)
        return shared @ maps[kind][0] + unique @ maps[kind][1] + 0.3*torch.randn(n, 50, generator=g)

    return draw(10000, 0, True), draw(5000, 1), draw(2000, 0), draw(2000, 0)


def run(seeds, device_name, steps):
    device = resolve_device(device_name)
    torch.set_num_threads(2)
    records, curves = [], []
    for seed in seeds:
        x, y, val, test = [a.to(device) for a in generate(seed)]
        for both in (False, True):
            torch.manual_seed(seed + 100)
            model = Autoencoder().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            pools = (x[:5000], y) if both else (x,)
            batch = 64 if both else 128
            generators = [torch.Generator(device=device).manual_seed(1000+seed+i) for i in range(len(pools))]
            orders = [torch.empty(0, dtype=torch.long, device=device) for _ in pools]
            method = "uml" if both else "unimodal"
            for step in range(steps+1):
                if step % 25 == 0 or step == steps:
                    with torch.no_grad():
                        mse = F.mse_loss(model(val, 0), val).item()
                    curves.append(dict(seed=seed, method=method, step=step, validation_mse=mse))
                if step == steps:
                    break
                losses = []
                for m, pool in enumerate(pools):
                    if len(orders[m]) < batch:
                        orders[m] = torch.cat((orders[m], torch.randperm(len(pool), generator=generators[m], device=device)))
                    idx, orders[m] = orders[m][:batch], orders[m][batch:]
                    losses.append(F.mse_loss(model(pool[idx], m), pool[idx]))
                optimizer.zero_grad(set_to_none=True)
                torch.stack(losses).mean().backward()
                optimizer.step()
            with torch.no_grad():
                mse = F.mse_loss(model(test, 0), test).item()
            records.append(dict(seed=seed, method=method, validation_mse=curves[-1]["validation_mse"], test_mse=mse))
            status(f"Gaussian seed={seed} {method} held-out X MSE={mse:.5f}")
    tag = f"gaussian-{steps}-{'_'.join(map(str,seeds))}"
    directory = OUT / "reports"
    def write_curve(path):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=curves[0].keys())
            writer.writeheader()
            writer.writerows(curves)
    atomic_write(directory / f"{tag}-curve.csv", write_curve)
    save_json(directory / f"{tag}.json", dict(
        experiment="gaussian", profile="reconstruction", metric="target reconstruction MSE", steps=steps, records=records,
        assumptions="Fixed independent Gaussian projection matrices with variance 1/latent dimension per block, Adam LR 0.001, 128 total samples per update, 2000 independent validation and 2000 test observations. These details are not specified in E.14.",
        environment=environment(device), implementation=file_hash(Path(__file__))))
