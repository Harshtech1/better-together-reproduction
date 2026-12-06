"""Test a fixed probability blend on the original Table 1 visual checkpoints."""
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression

from .common import OUT, atomic_write, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .report import write_csv
from .table1_pairs import METHODS, digest, paired_interval, read_csv


PROTOCOL = Path(__file__).with_name("table1_readout_trial.json")
PARTS = ("train", "val", "test")
ARMS = ("unimodal", "uml", "raw", "unimodal_raw", "uml_raw")


def save_arrays(path, arrays):
    def write(temp):
        with temp.open("wb") as stream:
            np.savez(stream, **arrays)
    atomic_write(path, write)


def probabilities(features, weights, bias):
    scores = np.asarray(features, dtype=np.float64) @ weights.T + bias
    if scores.shape[1] == 1:
        positive = expit(scores[:, 0])
        return np.column_stack((1 - positive, positive))
    return softmax(scores, axis=1)


def archive_probe(dest, features, weights, bias, classes, reference=None):
    arrays = dict(weights=np.asarray(weights), bias=np.asarray(bias), classes=np.asarray(classes))
    for part, values in features.items():
        proba = probabilities(values, arrays["weights"], arrays["bias"])
        if reference is not None:
            np.testing.assert_allclose(proba, reference.predict_proba(values), atol=1e-12, rtol=1e-10)
        arrays["p_" + part] = proba
        arrays["x_" + part] = values
    save_arrays(dest, arrays)


def raw_probe(dest, features, labels):
    probe = LogisticRegression(C=1, max_iter=1000, random_state=0, solver="lbfgs").fit(features["train"], labels["train"])
    archive_probe(dest / "raw.npz", features, probe.coef_, probe.intercept_, probe.classes_, probe)
    return int(probe.n_iter_.max())


def mustard(dest, device):
    from .replay import archived_multibench
    source = OUT / "reports/mustard-paper-x-100-0_1_2.json"
    parent = OUT / "checks/multibench/mustard-paper-x-100-0_1_2"
    audit = json.loads((parent / "summary.json").read_text())
    if not audit["success"] or audit["report_sha256"] != file_hash(source):
        raise ValueError("MUStARD checkpoint audit and selected training report disagree")
    runner = archived_multibench(audit["runner_sha256"])
    splits, data_sha = runner.load_data("mustard", device)
    if data_sha != audit["dataset_sha256"]:
        raise ValueError("Different MUStARD features")
    original = json.loads(source.read_text())["records"]
    batch, = {r["config"]["batch_size"] for r in original}
    refs = {(r["method"], int(r["seed"])):r for r in read_csv(parent / "per-checkpoint.csv")}
    labels = {p: s.labels for p, s in zip(PARTS, splits)}
    names = {p: list(map(str, range(len(s)))) for p, s in zip(PARTS, splits)}
    features = {p: torch.cat([s.batch(0, ids).mean(1).cpu() for ids in torch.arange(len(s)).split(batch)]).numpy()
                for p, s in zip(PARTS, splits)}
    raw_iterations = raw_probe(dest, features, labels)
    evidence = dict(data_sha256=data_sha, training_report_sha256=file_hash(source),
                    original_audit_sha256=file_hash(parent / "summary.json"), raw_probe_iterations=raw_iterations,
                    source_per_seed_sha256=file_hash(parent / "per-checkpoint.csv"), original_models={})
    for record in original:
        c = record["config"]
        arm, seed = c["method"], c["seed"]
        ckpt = OUT / "multibench/candidates" / fingerprint(c) / "model.pt"
        if file_hash(ckpt) != refs[arm, seed]["checkpoint_sha256"]:
            raise ValueError(f"Different MUStARD checkpoint at {ckpt}")
        model = runner.build_model(splits[0], c, device)
        model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device))
        learned = {p: runner.embed_x(model, s, batch) for p, s in zip(PARTS, splits)}
        probe = LogisticRegression(max_iter=200).fit(learned["train"], labels["train"])
        if digest(probe.predict(learned["test"])) != refs[arm, seed]["prediction_sha256"]:
            raise ValueError(f"Historical MUStARD decisions changed for {arm} seed {seed}")
        archive_probe(dest / f"{arm}-{seed}.npz", learned, probe.coef_, probe.intercept_, probe.classes_, probe)
        evidence["original_models"][f"{arm}-{seed}"] = file_hash(ckpt)
    return names, labels, evidence


def oxford(dest, device):
    from .features import benchmark, names_and_labels, verify_splits
    from .ssl_report import completed
    from .ssl_vision import SequenceUML, image_embedding
    selected = completed(OUT, "pilot")
    bench = benchmark("oxford_pets")
    verify_splits(bench)
    splits = {p: names_and_labels(getattr(bench, p)) for p in PARTS}
    names = {p: [r[0] for r in rows] for p, rows in splits.items()}
    labels = {p: np.array([r[1] for r in rows]) for p, rows in splits.items()}
    evidence = dict(original_models={}, original_audits={})
    cache, tokens = None, {}
    for arm in METHODS:
        audit, parent = selected["oxford_pets", arm]
        evidence["original_audits"][arm] = file_hash(parent / "summary.json")
        for ref in read_csv(parent / "per-seed.csv"):
            folder = OUT / "ssl/candidates" / ref["candidate"]
            c = json.loads((folder / "validation.json").read_text())["config"]
            seed = int(ref["seed"])
            if (fingerprint(c) != folder.name or (c["method"], c["seed"], c["dataset"], c["epochs"], c["lr"]) !=
                    (arm, seed, "oxford_pets", 100, .0001) or file_hash(folder / "model.pt") != ref["model_sha256"]
                    or file_hash(folder / "probe.pt") != ref["probe_sha256"]):
                raise ValueError(f"Different Oxford Pets source checkpoint at {folder}")
            current = OUT / "ssl/tokens" / c["tokens"]
            if cache is None:
                cache = current
                saved = json.loads((cache / "splits.json").read_text())
                if (any(saved[p] != [list(r) for r in splits[p]] for p in PARTS)
                        or fingerprint(json.loads((cache / "source.json").read_text())) != cache.name):
                    raise ValueError("Oxford Pets token rows differ from the benchmark")
                evidence["patch_sha256"] = {}
                for p in PARTS:
                    array = cache / (p + ".npy")
                    sha = file_hash(array)
                    if sha != json.loads((cache / (p + ".json")).read_text())["sha256"]:
                        raise ValueError(f"Oxford Pets patch array changed at {array}")
                    tokens[p] = torch.from_numpy(np.load(array, mmap_mode="c"))
                    evidence["patch_sha256"][p] = sha
                raw = {p: np.ascontiguousarray(t[:, 0, :].numpy()) for p, t in tokens.items()}
                evidence["raw_probe_iterations"] = raw_probe(dest, raw, labels)
            if (cache != current or any(evidence["patch_sha256"][p] != sha for p, sha in audit["patch_sha256"].items())
                    or file_hash(cache / "splits.json") != audit["splits_sha256"]
                    or file_hash(cache / "source.json") != audit["source_token_config_sha256"]):
                raise ValueError("Oxford Pets arms must use the identical audited patch cache")
            model = SequenceUML(c["image_dim"], c["text_dim"], c["positions"]).to(device)
            model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
            probe = torch.load(folder / "probe.pt", map_location="cpu", weights_only=True)
            learned = {p: image_embedding(model, t, device) for p, t in tokens.items()}
            path = dest / f"{arm}-{seed}.npz"
            archive_probe(path, learned, probe["weights"].numpy(), probe["bias"].numpy(), probe["classes"].numpy())
            with np.load(path) as arrays:
                for p in ("val", "test"):
                    if digest(arrays["classes"][arrays["p_" + p].argmax(1)]) != ref[p + "_predictions_sha256"]:
                        raise ValueError(f"Oxford Pets historical {p} predictions changed for {arm} seed {seed}")
            evidence["original_models"][f"{arm}-{seed}"] = dict(candidate=folder.name,
                                    checkpoint_sha256=ref["model_sha256"], probe_sha256=ref["probe_sha256"])
            status(f"Oxford Pets readout replayed {arm} seed {seed} on train, validation and test")
    return names, labels, evidence


def compare(correct, arm, baseline):
    diff = correct[arm].astype(int) - correct[baseline]
    return dict(gain_pp=100*float(diff.mean()), item_interval_pp=paired_interval(diff),
                repaired_by_seed=(diff == 1).sum(1).tolist(), lost_by_seed=(diff == -1).sum(1).tolist())


def replay(dest, dataset):
    """Regenerate probabilities with torch float64, then compare all unchanged test decisions to their earlier audit."""
    roster = json.loads((dest / "items.json").read_text())
    labels = {p: np.array(roster[p]["labels"]) for p in PARTS}
    classes = np.unique(labels["train"])
    probabilities_by_arm = {}
    for name in ["raw", *(f"{m}-{s}" for m, s in itertools.product(METHODS, range(3)))]:
        probabilities_by_arm[name] = {}
        with np.load(dest / (name + ".npz")) as data:
            np.testing.assert_array_equal(data["classes"], classes)
            for p in PARTS:
                scores = torch.from_numpy(data["x_" + p]).double() @ torch.from_numpy(data["weights"]).double().T
                scores += torch.from_numpy(data["bias"])
                if scores.shape[1] == 1:
                    pos = scores.sigmoid()
                    prob = torch.cat((1 - pos, pos), dim=1)
                else:
                    prob = scores.softmax(1)
                np.testing.assert_allclose(prob.numpy(), data["p_" + p], rtol=1e-10, atol=1e-12)
                probabilities_by_arm[name][p] = data["p_" + p]
    baseline = OUT / "table1-paired" / dataset
    parent = json.loads((baseline / "summary.json").read_text())
    if file_hash(baseline / "predictions.csv") != parent["evidence_sha256"]["predictions.csv"]:
        raise ValueError("Earlier Table 1 reference decisions changed")
    old = read_csv(baseline / "predictions.csv")
    scores, decisions, correct = [], {}, {}
    for p in PARTS:
        ids = roster[p]["items"]
        if len(set(ids)) != len(labels[p]) or len(ids) != len(labels[p]):
            raise ValueError(f"Repeated or missing {p} item IDs")
        for seed in range(3):
            raw = probabilities_by_arm["raw"][p]
            probs = {m: probabilities_by_arm[f"{m}-{seed}"][p] for m in METHODS}
            probs.update(raw=raw, unimodal_raw=(probs["unimodal"]+raw)/2, uml_raw=(probs["uml"]+raw)/2)
            preds = {m: classes[probs[m].argmax(1)] for m in ARMS}
            if p == "test":
                earlier = [r for r in old if int(r["seed"]) == seed]
                np.testing.assert_array_equal([r["item"] for r in earlier], ids)
                np.testing.assert_array_equal([int(r["label"]) for r in earlier], labels[p])
                for m in METHODS:
                    np.testing.assert_array_equal([int(r[m]) for r in earlier], preds[m])
                for m in ARMS:
                    correct.setdefault(m, []).append(preds[m] == labels[p])
            scores.append(dict(split=p, seed=seed, items=len(ids), **{m:100*float((preds[m] == labels[p]).mean()) for m in ARMS}))
            decisions[p,seed] = preds
    correct = {m: np.stack(values) for m, values in correct.items()}
    rows = (dict(split=p, seed=s, item=item, label=label, **{m:decisions[p,s][m][i] for m in ARMS})
            for (p,s) in decisions for i,(item,label) in enumerate(zip(roster[p]["items"],labels[p],strict=True)))
    write_csv(dest / "predictions.csv", rows, ["split","seed","item","label",*ARMS])
    write_csv(dest / "per-seed.csv", scores, list(scores[0]))
    comparisons = {m:compare(correct, "uml_raw", m) for m in ("uml", "raw", "unimodal_raw")}
    return dict(test_pct={m:100*float(v.mean()) for m,v in correct.items()}, comparisons=comparisons,
                meets_primary=(comparisons["uml"]["gain_pp"] >= 1 and comparisons["uml"]["item_interval_pp"][0] > 0)
                              if dataset == "oxford_pets" else None,
                historical_test_predictions_verified=len(old)*2, earlier_predictions_sha256=file_hash(baseline / "predictions.csv"))


def run(datasets, device_name, audit_only):
    for ds in datasets:
        dest = OUT / "table1-readout" / ds
        with run_lock(dest):
            if audit_only:
                saved = json.loads((dest / "summary.json").read_text())
                for name, sha in saved["files"].items():
                    if file_hash(dest / name) != sha:
                        raise ValueError(f"Readout evidence changed at {dest / name}")
                if replay(dest, ds) != saved["results"]:
                    raise ValueError(f"Readout replay disagrees for {ds}")
                status(f"Replayed every {ds} readout and its paired test intervals")
                continue
            device = resolve_device(device_name)
            names, labels, evidence = (mustard if ds == "mustard" else oxford)(dest, device)
            save_json(dest / "items.json", {p:dict(items=names[p], labels=labels[p].tolist()) for p in PARTS})
            result = replay(dest, ds)
            files = ["items.json", "predictions.csv", "per-seed.csv", "raw.npz",
                     *(f"{m}-{s}.npz" for m,s in itertools.product(METHODS,range(3)))]
            save_json(dest / "summary.json", dict(dataset=ds, seeds=[0,1,2], protocol_sha256=file_hash(PROTOCOL),
                       implementation_sha256=file_hash(Path(__file__)), runtime=environment(device), inputs=evidence,
                       sizes={p:len(ids) for p,ids in names.items()}, results=result, files={n:file_hash(dest/n) for n in files}))
            status(f"{ds} readout {result['test_pct']} with paired change {result['comparisons']['uml']}")


def report_lines(root):
    lines = []
    for ds, name in (("oxford_pets","Oxford Pets"),("mustard","MUStARD")):
        dest = root / "table1-readout" / ds
        if not (dest / "summary.json").is_file():
            continue
        entry = json.loads((dest / "summary.json").read_text())
        if (entry["protocol_sha256"] != file_hash(PROTOCOL) or
                any(file_hash(dest / n) != entry["files"][n] for n in ("per-seed.csv","predictions.csv"))):
            raise ValueError(f"Table 1 readout evidence changed at {dest}")
        result = entry["results"]
        pct, diff = result["test_pct"], result["comparisons"]["uml"]
        lo, hi = diff["item_interval_pp"]
        path = dest.relative_to(root)
        lines.append(f"| {name} | {pct['unimodal']:.2f} | {pct['uml']:.2f} | {pct['raw']:.2f} | "
                     f"{pct['unimodal_raw']:.2f} | {pct['uml_raw']:.2f} | {diff['gain_pp']:+.2f} ({lo:+.2f}, {hi:+.2f}) "
                     f"| [Per seed]({path}/per-seed.csv) · [Predictions]({path}/predictions.csv) |")
    if not lines:
        return []
    output = ["## Fixed visual readout on the Table 1 classifiers", "",
            "A logistic classifier reads the original visual input. It uses the same training labels. The blend averages "
            "its class probabilities with the trained readout at equal weight. Oxford Pets is primary and MUStARD is the transfer. "
            "The criterion was registered after the original Table 1 results were known and before computing the treatment. "
            "The intervals resample test items with all three trained seeds grouped.", "",
            "| Dataset | Target only % | UML % | Raw % | Target + raw % | UML + raw % | Gain over UML in pp (95% interval) | Evidence |",
            "|---|---:|---:|---:|---:|---:|---:|---|", *lines, ""]
    breed = root/"table1-readout/oxford_pets/breeds"
    if (breed/"summary.json").is_file():
        result = json.loads((breed/"summary.json").read_text())
        if (result["source_sha256"]!=file_hash(breed.parent/"summary.json")
                or any(file_hash(breed/p)!=h for p,h in result["files"].items())):
            raise ValueError("Oxford Pets breed analysis differs from the original readout trial")
        effects = {(r["treatment"],r["control"],r["species"]):r for r in result["comparisons"]}
        comparisons = [("uml","unimodal","Original UML vs target only"),("uml_raw","uml","Blend vs original UML"),
                       ("uml_raw","raw","Blend vs raw visual classifier"),
                       ("uml_raw","unimodal_raw","Blend vs target-only blend")]
        output+=["### Oxford Pets results by breed","",
                 "The authors’ annotations match all 7,349 local image IDs, labels and train/test assignments. "
                 "The following comparison resamples the 37 test breeds with replacement 20,000 times. "
                 "Each sampled breed retains its photographs and all three fitted seeds. "
                 "[Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)","",
                 "| Comparison | All images, gain (95% breed interval) | Breeds improved / tied / decreased | Cat gain | Dog gain |",
                 "|---|---:|---:|---:|---:|"]
        for arm,control,label in comparisons:
            r=effects[arm,control,"all"]
            output.append(f"| {label} | {r['gain_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] | "
                          f"{r['breeds_improved']} / {r['breeds_tied']} / {r['breeds_decreased']} | "
                          f"{effects[arm,control,'cat']['gain_pp']:+.2f} | {effects[arm,control,'dog']['gain_pp']:+.2f} |")
        changes=[r for r in read_csv(breed/"error-transitions.csv") if r["treatment"]=="uml_raw" and r["control"]=="uml"]
        correct="correct_breed"
        mistakes=("wrong_breed_same_species","wrong_species")
        nets=[sum(int(r["images"])*((r["before"]==m and r["after"]==correct)-
                                    (r["before"]==correct and r["after"]==m)) for r in changes) for m in mistakes]
        output+=["",f"Across all three seeds, the blend produced {sum(nets)} additional correct breed decisions. "
                 f"Of these, {nets[0]} came from the net change in within-species breed mistakes and {nets[1]} from cross-species mistakes. "
                 "All gains in the table are percentage points of breed-classification accuracy. "
                 "[Counts by seed and breed](table1-readout/oxford_pets/breeds/per-breed.csv) · "
                 "[Paired intervals](table1-readout/oxford_pets/breeds/comparison.csv) · "
                 "[Within-species and cross-species error changes](table1-readout/oxford_pets/breeds/error-transitions.csv)",""]
    pooling = root/"table1-readout/oxford_pets/patch-pooling"
    if (pooling/"summary.json").is_file():
        trial=json.loads((pooling/"summary.json").read_text())
        if (trial["source"]!=file_hash(pooling.parent/"summary.json")
                or any(file_hash(pooling/n)!=h for n,h in trial["files"].items())):
            raise ValueError("Oxford patch pooling differs from its archived fixed models or decisions")
        pairs={r["pooling"]:r for r in trial["comparisons"] if r["method"]=="uml" and r["control"]=="unimodal"}
        output+=["### Oxford Pets patch pooling","",
                 f"The all-token readout reproduced {trial['original_test_decisions']:,} original held-out decisions. "
                 "The second readout averages only spatial outputs from the same six trained encoders. "
                 "Both keep the class token in the input and use the same training-only logistic classifier.","",
                 "| Readout | Visual only | UML | Gain in points (95% image interval) |","|---|---:|---:|---:|"]
        for pool,label in (("all_257","Class token and 256 patches"),("patches_256","256 patches")):
            r=pairs[pool]
            output.append(f"| {label} | {r['control_pct']:.2f}% | {r['method_pct']:.2f}% | "
                          f"{r['gain_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] |")
        output+=["","[Per-run results](table1-readout/oxford_pets/patch-pooling/per-run.csv) · "
                 "[Direct checks of the pooled embeddings](table1-readout/oxford_pets/patch-pooling/full-forward-checks.csv) · "
                 "[Individual decisions](table1-readout/oxford_pets/patch-pooling/predictions.csv)",""]
    return output
