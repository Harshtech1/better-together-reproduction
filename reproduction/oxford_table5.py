"""Apply the Table 5 linear-probe grid to Oxford Pets' frozen Table 1 visual representations."""
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from . import vision
from .audio_prototypes import write_predictions
from .common import OUT, environment, file_hash, fingerprint, run_lock, save_json, status
from .report import write_csv
from .table1_pairs import digest, paired_interval, read_csv


PROTOCOL = Path(__file__).with_name("oxford_table5_head.json")
ARMS = ("unimodal", "uml")
HP = ("lr", "wd", "batch_size", "learn_scale", "alpha", "text_shots")


def current(root):
    base = root / "table1-readout/oxford_pets"
    dest = base / "table5-head"
    path = dest / "summary.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    if (result["source_sha256"] != file_hash(base / "summary.json") or result["protocol_sha256"] != file_hash(PROTOCOL)
            or any(file_hash(dest / f) != h for f,h in result["files"].items())):
        raise ValueError("The fixed Oxford Table 5 head comparison changed")
    return result


def run():
    base = OUT / "table1-readout/oxford_pets"
    dest = base / "table5-head"
    protocol = json.loads(PROTOCOL.read_text())
    parent = json.loads((base / "summary.json").read_text())
    if (file_hash(base / "summary.json") != protocol["frozen_source_sha256"]
            or file_hash(Path(vision.__file__)) != protocol["probe_trainer_sha256"]):
        raise ValueError("The predeclared Oxford representations or linear probe trainer changed")
    inputs = ["items.json","predictions.csv",*(f"{a}-{s}.npz" for a in ARMS for s in range(3))]
    if any(file_hash(base / f) != parent["files"][f] for f in inputs):
        raise ValueError("Oxford labels, representation vectors or historical predictions differ from their parent")
    items = json.loads((base / "items.json").read_text())
    cpu = torch.device("cpu")
    hp = list(vision.hyperparams("paper", False))
    if len(hp) != 24:
        raise ValueError("Table 5 specifies 24 image-only head configurations")
    with run_lock(dest):
        prior = current(OUT)
        if prior:
            return prior
        ledger, choices = [], {}
        for arm in ARMS:
            groups = {key:[] for key in hp}
            for seed in range(3):
                feature = base / f"{arm}-{seed}.npz"
                with np.load(feature) as arrays:
                    data = {p:dict(x=torch.from_numpy(arrays["x_"+p]), y=torch.tensor(items[p]["labels"])) for p in ("train","val")}
                config = dict(dataset="oxford_pets", pretraining_method=arm, method="unimodal", seed=seed, image_dim=256,
                              text_dim=256, classes=37, max_steps=12800, patience=10, environment=environment(cpu),
                              frozen_features=parent["files"][feature.name], protocol=file_hash(PROTOCOL), trainer=protocol["probe_trainer_sha256"])
                for key, settings in groups.items():
                    cfg = dict(config, **dict(zip(HP, key, strict=True)))
                    folder = dest / "candidates" / fingerprint(cfg)
                    fit = vision.fit(cfg, data["train"], data["val"], None, cpu, folder)
                    if fit["config"] != cfg or not np.isfinite(fit["validation_pct"]):
                        raise ValueError("The Table 5 selected configuration differs from its fitted probe")
                    settings.append((folder, fit))
                    ledger.append(dict(arm=arm, seed=seed, **dict(zip(HP,key,strict=True)), candidate=folder.name,
                                       validation_pct=fit["validation_pct"], selected_step=fit["selected_step"], executed_steps=fit["executed_steps"],
                                       validation_sha256=file_hash(folder/"validation.json")))
                status(f"Oxford Table 5 {arm} seed {seed} finished all {len(hp)} validation settings")
            winner = max(groups, key=lambda key:statistics.mean(r["validation_pct"] for _,r in groups[key]))
            choices[arm] = groups[winner]
        selected = {folder.name for runs in choices.values() for folder, _ in runs}
        for row in ledger:
            row["selected"] = row["candidate"] in selected
        write_csv(dest / "validation.csv", ledger, list(ledger[0]))
        decision = dict(source_sha256=file_hash(base/"summary.json"), validation_sha256=file_hash(dest/"validation.csv"),
                        protocol_sha256=file_hash(PROTOCOL), winners={a:[f.name for f,_ in fits] for a,fits in choices.items()})
        selection_file = dest / "selection.json"
        if selection_file.is_file() and json.loads(selection_file.read_text()) != decision:
            raise ValueError("The Table 5 validation winner changed after the held-out decision was opened")
        if not selection_file.is_file():
            save_json(selection_file, decision)
        historical_rows = [r for r in read_csv(base/"predictions.csv") if r["split"] == "test"]
        truth = np.asarray(items["test"]["labels"])
        predictions, per_seed, disagreements = {}, [], []
        for arm, fits in choices.items():
            for seed, (folder,fit) in enumerate(fits):
                cfg = fit["config"]
                weights = torch.load(folder/"model.pt", map_location="cpu", weights_only=True)
                head = vision.make_probe(cfg, cpu).eval()
                head.load_state_dict(weights)
                with np.load(base/f"{arm}-{seed}.npz") as features:
                    x = torch.from_numpy(features["x_test"])
                    old = features["classes"][features["p_test"].argmax(1)]
                    val = dict(x=torch.from_numpy(features["x_val"]), y=torch.tensor(items["val"]["labels"]))
                original = [r for r in historical_rows if int(r["seed"]) == seed]
                if (not np.array_equal(old, [int(r[arm]) for r in original]) or not np.array_equal(truth, [int(r["label"]) for r in original])
                        or [r["item"] for r in original] != items["test"]["items"] or not np.isclose(vision.classify(head,val,cpu)[1], fit["validation_pct"])):
                    raise ValueError("Oxford original test decisions or selected validation score differ on replay")
                pred, score = vision.classify(head, dict(x=x, y=torch.from_numpy(truth)), cpu)
                scores = (x.double() @ weights["head.weight"].double().T) * weights["img_scale"].double()
                check = scores.argmax(1)
                for j in torch.nonzero(pred != check).flatten().tolist():
                    gap = (scores[j,check[j]]-scores[j,pred[j]]).item()
                    if gap > 1e-5*max(1.,scores[j].abs().max().item()):
                        raise ValueError("A float64 Table 5 prediction differs beyond a floating-point tie")
                    disagreements.append(dict(arm=arm, seed=seed, item=items["test"]["items"][j], native=int(pred[j]), float64=int(check[j]), gap=gap))
                predictions[arm,seed] = (old,pred.numpy())
                per_seed.append(dict(arm=arm, seed=seed, candidate=folder.name, **{k:cfg[k] for k in HP[:4]}, selected_step=fit["selected_step"],
                                     validation_pct=fit["validation_pct"], original_test_pct=100*(old==truth).mean(), test_pct=score,
                                     correct=int((pred.numpy()==truth).sum()), images=len(truth), predictions_sha256=digest(pred),
                                     float64_agreements=int((pred==check).sum()), model_sha256=file_hash(folder/"model.pt")))
        names = ("unimodal_logistic","unimodal_adamw","uml_logistic","uml_adamw")
        correct = {name:np.stack([predictions[ARMS[i//2],s][i%2] == truth for s in range(3)]) for i,name in enumerate(names)}
        effects = []
        for a,b in ((1,3),(0,2),(0,1),(2,3)):
            baseline, treatment = names[a], names[b]
            delta = correct[treatment].astype(int) - correct[baseline]
            lo, hi = paired_interval(delta)
            effects.append(dict(baseline=baseline, treatment=treatment, baseline_pct=100*correct[baseline].mean(),
                                treatment_pct=100*correct[treatment].mean(), gain_pp=100*delta.mean(), low_pp=lo, high_pp=hi))
        individual = [dict(seed=s, item=item, label=int(truth[j]),
                           **{name:int(predictions[ARMS[i//2],s][i%2][j]) for i,name in enumerate(names)})
                      for s in range(3) for j,item in enumerate(items["test"]["items"])]
        write_predictions(dest/"predictions.csv.gz", individual)
        for name, data in (("per-seed.csv",per_seed),("comparisons.csv",effects)):
            write_csv(dest/name, data, list(data[0]))
        write_csv(dest/"near-ties.csv", disagreements, ["arm","seed","item","native","float64","gap"])
        files = ("validation.csv","selection.json","predictions.csv.gz","per-seed.csv","comparisons.csv","near-ties.csv")
        result = dict(protocol_sha256=file_hash(PROTOCOL), source_sha256=file_hash(base/"summary.json"), validation_fits=len(ledger),
                      images=len(truth), decisions=6*len(truth), float64_agreements=6*len(truth)-len(disagreements), comparisons=effects,
                      files={f:file_hash(dest/f) for f in files}, implementation_sha256=file_hash(Path(__file__)))
        save_json(dest/"summary.json", result)
        return result


def report_lines(root):
    r = current(root)
    if not r:
        return []
    lines = ["### Table 5 linear probes on frozen Oxford Pets representations", "",
             "Each of the six original encoders supplies its 256-dimensional pooled visual output. The Table 5 sensitivity trains "
             "a bias-free AdamW head on the same images and labels. Each arm selects one of 24 settings by mean validation accuracy "
             "across its three seeds. The intervals resample held-out images. [Recorded design](../../reproduction/oxford_table5_head.json)", "",
             "| Baseline | Classifier compared | Baseline accuracy | Compared accuracy | Gain (95% image interval, pp) |",
             "|---|---|---:|---:|---:|"]
    labels = dict(unimodal_logistic="Image-only, logistic",unimodal_adamw="Image-only, AdamW",uml_logistic="UML, logistic",uml_adamw="UML, AdamW")
    for e in r["comparisons"]:
        lines.append(f"| {labels[e['baseline']]} | {labels[e['treatment']]} | {e['baseline_pct']:.2f}% | "
                     f"{e['treatment_pct']:.2f}% | {e['gain_pp']:+.2f} [{e['low_pp']:+.2f}, {e['high_pp']:+.2f}] |")
    path = "table1-readout/oxford_pets/table5-head"
    from .oxford_table5_replay import current as validation_replay
    replay = validation_replay(root / path)
    if replay:
        lines += ["", f"Independent validation replay recovered the two selected settings from all {replay['validation_fits']} heads. "
                  f"Float64 arithmetic matched {replay['float64_agreements']:,} of {replay['decisions']:,} native validation decisions. "
                  f"{replay['ties']['unimodal']} settings tied for best on the image-only arm and {replay['ties']['uml']} on UML. "
                  f"[Three-seed validation rankings]({path}/replay/settings.csv) · [Checkpoint checksums and counts]({path}/replay/checkpoints.csv)"]
    return lines + ["",f"The independent float64 heads matched {r['float64_agreements']:,} of {r['decisions']:,} native decisions. "
                    f"[All 144 validation fits]({path}/validation.csv) · [Selected models]({path}/per-seed.csv) · "
                    f"[Per-image decisions]({path}/predictions.csv.gz)", ""]
