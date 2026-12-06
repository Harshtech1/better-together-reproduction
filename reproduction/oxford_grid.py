"""Fit independent Oxford Pets UML learning-rate candidates for the ongoing Table 1 search."""
import json
import time
from pathlib import Path

from . import ssl_vision
from .ssl_grid import candidate
from .common import OUT, environment, file_hash, fingerprint, resolve_device, status


def fit_auxiliary_settings(rates=(.001,.01), seeds=(0,1,2), after_image_grid=False):
    import torch
    torch.set_num_threads(2)
    if after_image_grid:
        from .ssl_report import selection
        while not selection(OUT, "oxford_pets", "unimodal", "lr-grid", 100):
            time.sleep(20)
    device=resolve_device("cuda")
    base=OUT/"ssl"
    pilot=json.loads((base/"oxford_pets-pilot-100epochs-0_1_2.json").read_text())
    configs={c["seed"]:c for r in pilot["records"] if (c:=r["config"])["method"]=="uml"}
    if set(configs)!={0,1,2} or any(c["dataset"]!="oxford_pets" or c["epochs"]!=100 or c["lr"]!=.0001 for c in configs.values()):
        raise ValueError("Expected the three original full-length Oxford Pets UML configurations")
    images,labels,texts,source=ssl_vision.load("oxford_pets",device)
    for lr in rates:
        for seed in seeds:
            cfg=dict(configs[seed],lr=lr)
            if (cfg["tokens"]!=source or cfg["implementation"]!=file_hash(Path(ssl_vision.__file__))
                    or cfg["environment"]!=environment(device)):
                raise ValueError("The source tokens, environment or trainer changed since the fixed Oxford comparison")
            folder=base/"candidates"/fingerprint(cfg)
            result=candidate(cfg,images,labels,texts,device,folder)
            if result.get("status") == "nonfinite" and result["config"] == cfg:
                status(f"Oxford Pets UML {lr:g}, seed {seed}, recorded numerical failure")
                continue
            if cfg!=result["config"] or not (folder/"model.pt").is_file():
                raise ValueError("The independent Oxford validation candidate did not finish")
            status(f"Oxford Pets UML {lr:g}, seed {seed}, validation {result['validation_pct']:.2f}%")
