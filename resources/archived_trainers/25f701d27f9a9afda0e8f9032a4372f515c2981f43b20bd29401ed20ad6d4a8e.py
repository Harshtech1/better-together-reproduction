"""Replay Table 1's vision classifiers against the published image splits and saved patch tokens."""
import hashlib
import itertools
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .common import OUT, VISION, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .features import benchmark, names_and_labels, verify_splits
from .report import write_csv
from .ssl_vision import SequenceUML


def selection(root, dataset, method, profile, epochs):
    lrs = (.0001,) if profile == "pilot" else (.0001,.001,.01)
    options = {}
    groups = set()
    for path in (root / "ssl/candidates").glob("*/validation.json"):
        fit = json.loads(path.read_text())
        c = fit["config"]
        if (c["dataset"],c["method"],c["epochs"]) != (dataset,method,epochs) or c["lr"] not in lrs or c["seed"] not in (0,1,2):
            continue
        key = (c["lr"],c["seed"])
        if fingerprint(c)!=path.parent.name or key in options:
            raise ValueError(f"Ambiguous Table 1 checkpoint at {path}")
        groups.add(fingerprint({k:v for k,v in c.items() if k not in ("lr","method","seed")}))
        options[key] = (path.parent,fit)
    if len(groups)>1:
        raise ValueError(f"Mixed Table 1 training settings for {dataset} {method}")
    if set(options) != set(itertools.product(lrs,range(3))):
        return None
    winner = max(lrs, key=lambda lr:statistics.mean(options[lr,s][1]["validation_pct"] for s in range(3)))
    if not all((options[winner,s][0] / "test.json").is_file() for s in range(3)):
        return None
    return options, winner


@torch.inference_mode()
def classify(encoder, probe, tokens, device):
    encoder.eval()
    preds = []
    for start in range(0,len(tokens),32):
        batch = torch.from_numpy(tokens[start:start+32]).to(device)
        pos = torch.arange(batch.shape[1],device=device)
        mask = pos[None,:] > pos[:,None]
        hidden = encoder.inputs["image"](batch) + encoder.positions(pos)
        features = encoder.shared(hidden, mask=mask, is_causal=True).mean(1).cpu().double()
        scores = features @ probe["weights"].T + probe["bias"]
        index = (scores[:,0]>0).long() if scores.shape[1]==1 else scores.argmax(1)
        preds.append(probe["classes"][index])
    return torch.cat(preds)


def audit(dataset, method, profile, epochs, options, best, device):
    directory = OUT / "checks/ssl" / f"{dataset}-{profile}-{epochs}epochs" / method
    with run_lock(directory):
        grid = [dict(seed=s,lr=lr,candidate=folder.name,validation_pct=fit["validation_pct"],selected=lr==best,
                     source_sha256=file_hash(folder / "validation.json")) for (lr,s),(folder,fit) in sorted(options.items())]
        cache = OUT / "ssl/tokens" / options[best,0][1]["config"]["tokens"]
        source = json.loads((cache / "source.json").read_text())
        bench = benchmark(dataset)
        verify_splits(bench)
        parts = ("train","val","test")
        splits = {p:names_and_labels(getattr(bench,p)) for p in parts}
        saved = json.loads((cache / "splits.json").read_text())
        if (source["dataset"]!=dataset or fingerprint(source)!=cache.name or source["splits"]!=fingerprint(list(splits.values()))
                or any(saved[p]!=[list(r) for r in splits[p]] for p in parts)
                or source["descriptions"]!=file_hash(VISION / "descriptions/cupl" / f"descriptors_{dataset}.json")):
            raise ValueError(f"Table 1 patch identities differ from the official splits at {cache}")
        tensors, labels, hashes = {}, {}, {}
        for p in ("val","test"):
            meta = json.loads((cache / (p+".json")).read_text())
            array = cache / (p+".npy")
            hashes[p] = file_hash(array)
            tensors[p] = np.load(array, mmap_mode="c")
            labels[p] = torch.tensor([label for _,label in splits[p]])
            if (hashes[p] != meta["sha256"] or list(tensors[p].shape)!=meta["shape"]
                    or meta["shape"] != [len(labels[p]),257,768] or str(tensors[p].dtype)!=meta["dtype"]):
                raise ValueError(f"Incorrect Table 1 patch cache at {array}")
        rows = []
        for seed in range(3):
            folder, fit = options[best,seed]
            conf = fit["config"]
            published = json.loads((folder / "test.json").read_text())
            model = SequenceUML(conf["image_dim"],conf["text_dim"],conf["positions"]).to(device)
            model.load_state_dict(torch.load(folder / "model.pt",map_location=device,weights_only=True))
            probe = torch.load(folder / "probe.pt",map_location="cpu",weights_only=True)
            metrics = {}
            for p in ("val","test"):
                pred = classify(model,probe,tensors[p],device)
                correct = int((pred==labels[p]).sum())
                accuracy = 100*correct/len(pred)
                recorded = fit["validation_pct"] if p=="val" else published["test_pct"]
                if (not math.isclose(accuracy,recorded,abs_tol=1e-9)
                        or (p=="test" and (correct,len(pred))!=(published["correct"],published["n_test"]))):
                    raise ValueError(f"Table 1 {p} score differs for {folder}")
                metrics.update({p+"_pct":accuracy,p+"_correct":correct,"n_"+p:len(pred),
                                p+"_predictions_sha256":hashlib.sha256(pred.numpy().astype("<i8",copy=False).tobytes()).hexdigest()})
            rows.append(dict(seed=seed,method=method,lr=best,candidate=folder.name,
                             model_sha256=file_hash(folder / "model.pt"),probe_sha256=file_hash(folder / "probe.pt"),**metrics))
            status(f"Table 1 {dataset} {method} seed {seed} replayed {metrics['n_test']} held-out images")
        write_csv(directory / "per-seed.csv",rows,list(rows[0]))
        write_csv(directory / "validation.csv",grid,list(grid[0]))
        save_json(directory / "summary.json",dict(dataset=dataset,method=method,profile=profile,epochs=epochs,
                  seeds=[0,1,2],selected_lr=best,validation_fits=len(grid),patch_sha256=hashes,
                  splits_sha256=file_hash(cache / "splits.json"),source_token_config_sha256=file_hash(cache / "source.json"),
                  validation_sha256=file_hash(directory / "validation.csv"),per_seed_sha256=file_hash(directory / "per-seed.csv"),
                  implementation_sha256=file_hash(Path(__file__)),test_pct=statistics.mean(r["test_pct"] for r in rows),
                  predictions=sum(r["n_test"] for r in rows)))


def run(datasets, methods, profile, epochs, wait, device_name):
    from .ssl_report import completed
    device = resolve_device(device_name)
    for ds,method in itertools.product(datasets,methods):
        if (ds,method) in completed(OUT,profile,epochs):
            continue
        ready = selection(OUT,ds,method,profile,epochs)
        if not ready and not wait:
            raise ValueError(f"The complete {ds} {method} validation search and its three test results are pending")
        while not ready:
            time.sleep(30)
            ready = selection(OUT,ds,method,profile,epochs)
        audit(ds,method,profile,epochs,*ready,device)
        from .report import report
        report()
