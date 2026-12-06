"""Traverse the published visual benchmarks on one GPU and refresh the report."""
import json
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .assets import MODELS, prepare
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from . import features
from .report import report
from .vision import run


def methods_for(shot):
    methods = ["unimodal", "uml", "uml_init"]
    if shot == 1:
        methods.extend(["trimmed", "capacity_control"])
    return methods


def finished(dataset, shot, seeds, profile):
    methods = methods_for(shot)
    name = f"{dataset}-{shot}shot-{profile}-12800-{'_'.join(methods)}-{'_'.join(map(str,seeds))}.json"
    path = OUT / "reports" / name
    if not path.is_file():
        return False
    summary = json.loads(path.read_text())
    records = summary["records"]
    if (summary["experiment"], summary["shots"], summary["profile"]) != (dataset, shot, profile):
        return False
    expected = {(m, s) for m in methods for s in seeds}
    if len(records) != len(expected) or {(r["method"], r["seed"]) for r in records} != expected:
        return False
    for record in records:
        directory = OUT / "vision" / "candidates" / fingerprint(record["config"])
        test = directory / "test.json"
        if not all((directory / f).is_file() for f in ("model.pt", "validation.json", "test.json")):
            return False
        metrics = json.loads(test.read_text())
        if not all(record[k] == metrics[k] for k in ("correct", "n_test", "test_pct")):
            return False
    return True


def missing_features(dataset, device):
    bench = features.benchmark(dataset)
    features.verify_splits(bench)
    ids = {"image": fingerprint([features.names_and_labels(getattr(bench, s)) for s in ("train", "val", "test")]),
           "text": file_hash(VISION / "descriptions" / "cupl" / f"descriptors_{dataset}.json")}
    directory = OUT / "features" / dataset
    # The archived extractor used the same computation and raised on missing descriptions.
    # Successful text caches from that version therefore have full class coverage.
    current = file_hash(Path(features.__file__))
    versions = {current, "22c62003c45daee5b059161fe158ae0b8d40d98ff10b65e5519972bb42c4116d",
                "cee6f248aa2022b5666d8d4564fc08102fbf2ea9154df04266984c6f6fbcfaeb"}
    missing = []
    for kind, data_id in ids.items():
        index = directory / f"{kind}.json"
        if index.exists():
            meta = json.loads(index.read_text())
            config = meta["config"]
            cache = directory / meta["cache"]
            if kind == "text" and config["implementation"] == current:
                compatible = {file_hash(Path(features.__file__).with_name("llama_stream.py")),
                              "e12b2947177caa16514ad8161f12d14ff2aa0bf896bf7936af70e57f4b180c21"}
                if config.get("decoder_implementation") not in compatible:
                    missing.append(kind)
                    continue
            if (config["implementation"] in versions and config["dataset"] == dataset and
                    config["data"] == data_id and config["modality"] == kind and
                    config["environment"] == environment(resolve_device(device)) and
                    config["model"] == list(MODELS[kind]) and config["dtype"] == "float32" and
                    config["classes"] == {str(k): v for k, v in bench.lab2cname.items()} and
                    cache.is_file() and file_hash(cache) == meta["sha256"]):
                continue
        missing.append(kind)
    return missing


def run_suite(datasets, shots, seeds, profile, device, download, resume=False):
    settings = dict(datasets=datasets, shots=shots, seeds=seeds, profile=profile, device=device, prepare=download)
    directory = OUT / "suites" / fingerprint(settings)
    state_path = directory / "progress.json"
    errors = []
    with run_lock(directory):
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(settings=settings, tasks={})
        def update(key, phase, **details):
            state["tasks"][key] = dict(phase=phase, utc=datetime.now(timezone.utc).isoformat(), **details)
            save_json(state_path, state)
        for dataset in datasets:
            try:
                remaining = [shot for shot in shots if not (resume and finished(dataset, shot, seeds, profile))]
                if not remaining:
                    update(dataset, "complete", reused_shots=shots)
                    status(f"{dataset}: verified existing reports for shots {shots}")
                    continue
                update(dataset, "preparing inputs")
                if download:
                    prepare(dataset)
                kinds = missing_features(dataset, device) if resume else ["image", "text"]
                if kinds:
                    features.prepare_features(dataset, device, kinds=kinds)
                for shot in remaining:
                    update(dataset, "training", shot=shot)
                    run(dataset, shot, seeds, methods_for(shot), profile, device, 12800)
                    report()
                update(dataset, "complete")
            except (OSError, ValueError, AssertionError, RuntimeError, KeyError, subprocess.CalledProcessError) as e:
                errors.append(dataset)
                update(dataset, "failed", error=str(e))
                traceback.print_exc()
        status(f"Suite status: {state_path}")
        if errors:
            raise SystemExit(f"Datasets requiring attention: {', '.join(errors)}")
