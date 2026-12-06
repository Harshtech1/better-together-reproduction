"""Traverse the published visual benchmarks on one GPU and refresh the report."""
import json
import traceback
from datetime import datetime, timezone

from .assets import prepare
from .common import OUT, fingerprint, run_lock, save_json, status
from .features import prepare_features
from .report import report
from .vision import run


def run_suite(datasets, shots, seeds, profile, device, download):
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
                update(dataset, "preparing inputs")
                if download:
                    prepare(dataset)
                prepare_features(dataset, device)
                for shot in shots:
                    update(dataset, "training", shot=shot)
                    methods = ["unimodal", "uml", "uml_init"]
                    if shot == 1:
                        methods += ["trimmed", "capacity_control"]
                    run(dataset, shot, seeds, methods, profile, device, 12800)
                    report()
                update(dataset, "complete")
            except (OSError, ValueError, AssertionError, RuntimeError, KeyError) as e:
                errors.append(dataset)
                update(dataset, "failed", error=str(e))
                traceback.print_exc()
        status(f"Suite status: {state_path}")
        if errors:
            raise SystemExit(f"Datasets requiring attention: {', '.join(errors)}")
