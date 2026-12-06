"""Score already-selected full ImageNet heads on every image of an external test set."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import aligned, vision
from .audio_prototypes import prediction_hash
from .common import OUT, file_hash, run_lock, save_json, save_tensor, status
from .report import write_csv
from .shift_features import DEST


COHORTS = {"clip_vit_b16": ("imagenet-vitb16", "table23"), "clip_rn50": ("imagenet-rn50", "table22")}


def paired_gain(y, baseline, treatment):
    """Paired micro accuracy with a bootstrap over test classes, retaining the three fitted seeds."""
    labels, index, counts = np.unique(y, return_inverse=True, return_counts=True)
    delta = ((treatment == y).astype(float) - (baseline == y)).mean(axis=0)
    changes = np.bincount(index, weights=delta, minlength=len(labels))
    generator = np.random.default_rng(251008492)
    estimates = []
    for _ in range(20):
        draw = generator.integers(0, len(labels), size=(500, len(labels)))
        estimates.extend(100 * changes[draw].sum(1) / counts[draw].sum(1))
    low, high = np.quantile(estimates, [.025,.975])
    return dict(gain_pp=100*delta.mean(), low_pp=float(low), high_pp=float(high),
                macro_gain_pp=float(100*(changes/counts).mean()))


@torch.inference_mode()
def predict(model, x, classes, device):
    """Verify the trained float32 probe against an independent float64 linear readout."""
    selected_classes = np.asarray(classes)
    weight = model.head.weight.detach().cpu().numpy().astype(np.float64)
    if model.img_scale.item() <= 0 or not isinstance(model.project, torch.nn.Identity):
        raise ValueError("An aligned ImageNet probe must have an identity projection and positive scale")
    predictions = {"domain": [], "all1000": []}
    differences = dict.fromkeys(predictions, 0)
    for batch in x.split(512):
        native = model(batch.to(device)).cpu().numpy()
        exact = batch.numpy().astype(np.float64) @ weight.T
        for mode, allowed in (("domain", selected_classes), ("all1000", None)):
            target = exact if allowed is None else exact[:, allowed]
            normal = native if allowed is None else native[:, allowed]
            winners, observed = target.argmax(1), normal.argmax(1)
            margin = target.max(1) - target[np.arange(len(batch)), observed]
            if np.max(margin) > 2e-6:
                raise ValueError(f"{mode} float32 and float64 readouts disagree outside numerical tie tolerance")
            differences[mode] += int(np.count_nonzero(winners != observed))
            predictions[mode].append(winners if allowed is None else allowed[winners])
    return {mode:torch.from_numpy(np.concatenate(chunks)).short() for mode,chunks in predictions.items()}, differences


def evaluate(domain, encoder, shots, profile, data, images, device):
    release, table = COHORTS[encoder]
    cohort = OUT / release / table / profile / f"{shots}shot"
    summary = cohort / "summary.json"
    if not summary.is_file():
        return False
    original = json.loads(summary.read_text())
    if file_hash(cohort/"per-run.csv") != original["files"]["per-run.csv"]:
        raise ValueError("The original ImageNet checkpoint roster changed")
    with (cohort/"per-run.csv").open(newline="") as stream:
        runs = list(csv.DictReader(stream))
    if {(int(r["seed"]), r["method"]) for r in runs} != {(s,m) for s in (1,2,3) for m in aligned.METHODS} or len(runs)!=9:
        raise ValueError("External transfer requires all nine original selected checkpoints")
    folder = DEST / "transfer" / domain / encoder / profile / f"{shots}shot"
    classes = sorted(map(int, images["counts"]))
    y = data["y"].numpy()
    with run_lock(folder):
        marker = folder/"summary.json"
        identity = dict(source_cohort=file_hash(summary), inputs=images["files"],
                        implementation=file_hash(Path(__file__)), evaluation_device=str(device))
        if marker.is_file():
            old = json.loads(marker.read_text())
            if old["identity"]==identity and all(file_hash(folder/p)==h for p,h in old["files"].items()):
                return True
        selected, predictions = [], {}
        for row in runs:
            method, seed = row["method"], int(row["seed"])
            candidate = OUT/row["candidate"] if encoder=="clip_vit_b16" else OUT/release/"candidates"/row["candidate"]
            if file_hash(candidate/"model.pt") != row["checkpoint_sha256"]:
                raise ValueError("An external test checkpoint differs from the source validation winner")
            cfg = json.loads((candidate/"validation.json").read_text())["config"]
            if (cfg["method"], cfg["seed"], cfg["shots"], cfg["aligned_encoder"]) != (method,seed,shots,encoder):
                raise ValueError("Incorrect ImageNet head configuration")
            model = vision.make_probe(cfg,device)
            model.load_state_dict(torch.load(candidate/"model.pt",weights_only=True,map_location=device))
            predicted, ties = predict(model, data["x"], classes, device)
            for mode,p in predicted.items():
                predictions[f"{seed}/{method}/{mode}"] = p
                correct = int(np.count_nonzero(p.numpy()==y))
                selected.append(dict(seed=seed, method=method, label_space=mode, correct=correct, images=len(y),
                                     accuracy_pct=100*correct/len(y), source_validation_pct=row["validation_pct"],
                                     source_test_pct=row["test_pct"], candidate=str(candidate.relative_to(OUT)),
                                     checkpoint_sha256=row["checkpoint_sha256"], prediction_sha256=prediction_hash(p),
                                     float32_tie_differences=ties[mode]))
        comparisons = []
        for mode in ("domain","all1000"):
            modes = {arm:np.stack([predictions[f"{s}/{arm}/{mode}"].numpy() for s in (1,2,3)]) for arm in aligned.METHODS}
            for arm in aligned.METHODS:
                scores = 100*(modes[arm]==y).mean(1)
                comparisons.append(dict(method=arm, label_space=mode, mean_pct=float(scores.mean()),
                                        seed_min_pct=float(scores.min()), seed_max_pct=float(scores.max()),
                                        **paired_gain(y, modes["unimodal"], modes[arm])))
        write_csv(folder/"per-run.csv",selected,list(selected[0]))
        write_csv(folder/"comparison.csv",comparisons,list(comparisons[0]))
        save_tensor(folder/"decisions.pt",dict(labels=data["y"], classes=classes, predictions=predictions))
        files = ("per-run.csv","comparison.csv","decisions.pt")
        save_json(marker,dict(identity=identity, domain=domain, encoder=encoder, profile=profile, shots=shots,
                              classes=len(classes), images=len(y), checkpoints=9, comparison=comparisons,
                              files={p:file_hash(folder/p) for p in files}))
        status(f"{domain} {encoder} {profile} {shots}-shot: " + ", ".join(
            f"{r['method']} {r['mean_pct']:.2f}%" for r in comparisons if r["label_space"]=="domain"))
        return True


def run(domain, encoder, shots, profiles, device_name):
    from .common import resolve_device
    torch.set_num_threads(2)
    device = resolve_device(device_name)
    folder = DEST / "features" / domain / encoder
    meta = json.loads((folder/"summary.json").read_text())
    if (meta["spec"]["domain"]!=domain or meta["spec"]["encoder"]!=encoder
            or any(file_hash(folder/p)!=h for p,h in meta["files"].items())):
        raise ValueError("External test inputs changed")
    data = torch.load(folder/"features.pt",weights_only=True,map_location="cpu",mmap=True)
    for profile in profiles:
        for k in shots:
            evaluate(domain,encoder,k,profile,data,meta,device)


def study():
    from .shift_features import extract
    from .report import report
    for encoder in ("clip_vit_b16","clip_rn50"):
        for domain in ("imagenetv2","imagenet_a","imagenet_r","imagenet_sketch"):
            torch.set_num_threads(2)
            extract(domain,encoder,"cuda",fetch=True)
            run(domain,encoder,(1,2,4,8,16),("pilot","paper"),"cpu")
            report()
