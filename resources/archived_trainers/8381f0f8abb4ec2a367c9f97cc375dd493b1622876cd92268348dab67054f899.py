"""Continue the single-workstation benchmark queue and persist the outcome of each command."""
import json
import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone

from .common import OUT, ROOT, run_lock, save_json


DATASETS = ("oxford_pets", "dtd", "caltech101", "oxford_flowers", "ucf101",
            "fgvc_aircraft", "stanford_cars", "food101", "sun397")


def commands(phase):
    if phase == "aligned":
        pair_datasets = ("oxford_pets", "dtd", "oxford_flowers")
        for ds in pair_datasets:
            yield f"{ds}-decision-boundary", ["aligned-vision", "--datasets", ds]
        for encoder in ("clip_rn50", "clip_vit_b16"):
            for ds in DATASETS:
                shots = ["1", "4", "8", "16"] if ds in pair_datasets and encoder == "clip_rn50" else ["1","2","4","8","16"]
                yield f"{encoder}-{ds}", ["aligned-vision", "--datasets", ds, "--encoders", encoder, "--shots", *shots]
        return
    if phase == "ssl":
        for ds in ("oxford_pets", "dtd", "ucf101"):
            yield f"{ds}-ssl", ["ssl-vision", "--dataset", ds]
        return
    if phase == "public-tables":
        for ds in ("mosi", "ur_funny", "mosei"):
            yield f"{ds}-paper", ["multibench", "--dataset", ds, "--profile", "paper"]
        for ds in DATASETS:
            yield f"{ds}-paper-fewshot", ["vision-suite", "--resume", "--datasets", ds, "--profile", "paper"]
            yield f"{ds}-full-tuning", ["finetune", "--dataset", ds, "--profile", "paper",
                                        "--methods", "unimodal", "uml", "uml_init"]
            yield f"{ds}-additional-shots", ["vision-suite", "--resume", "--datasets", ds, "--shots", "8", "16", "-1"]
        return
    yield "vision-pilots", ["vision-suite", "--prepare", "--resume", "--datasets", *DATASETS]
    yield "mosi-pilot", ["multibench", "--dataset", "mosi"]
    yield "oxford-pets-full-tuning", ["finetune", "--dataset", "oxford_pets"]
    yield "ur-funny-pilot", ["multibench", "--dataset", "ur_funny"]
    yield "mosei-pilot", ["multibench", "--dataset", "mosei"]
    yield "oxford-pets-paper-1shot", ["vision-suite", "--resume", "--profile", "paper",
                                      "--datasets", "oxford_pets", "--shots", "1"]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def run(phase="benchmarks", after_unit=None):
    directory = OUT / "queue" if phase == "benchmarks" else OUT / "queue" / phase
    with run_lock(directory):
        state_file = directory / "status.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        jobs = list(commands(phase))
        for name, args in jobs:
            state.setdefault(name, {"state": "queued", "arguments": args})
        save_json(state_file, state)
        if after_unit:
            while subprocess.run(["systemctl", "--user", "is-active", "--quiet", after_unit]).returncode == 0:
                time.sleep(30)
        failed = []
        for name, args in jobs:
            entry = state[name]
            if entry["state"] == "complete" and entry["arguments"] == args:
                continue
            path = directory / f"{name}.log"
            entry.update(state="running", started=timestamp(), arguments=args, log=str(path))
            save_json(state_file, state)
            with path.open("a", buffering=1) as log:
                print(f"\n{entry['started']}  {' '.join(args)}", file=log, flush=True)
                code = subprocess.call([sys.executable, "-u", "reproduce.py", *args],
                                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            entry.update(state="complete" if code == 0 else "failed", finished=timestamp(), exit_code=code)
            save_json(state_file, state)
            if code:
                failed.append(name)
            with (directory / "report.log").open("a") as log:
                result = subprocess.call([sys.executable, "reproduce.py", "report"],
                                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result:
                failed.append(f"report after {name}")
        if failed:
            raise SystemExit("Commands requiring attention: " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["benchmarks", "ssl", "public-tables", "aligned"], default="benchmarks")
    parser.add_argument("--after-unit", help="Share the GPU slot of a previously started local user service")
    args = parser.parse_args()
    run(args.phase, args.after_unit)
