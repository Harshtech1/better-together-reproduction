"""Continue the single-workstation benchmark queue and persist the outcome of each command."""
import json
import subprocess
import sys
from datetime import datetime, timezone

from .common import OUT, ROOT, run_lock, save_json


DATASETS = ("oxford_pets", "dtd", "caltech101", "oxford_flowers", "ucf101",
            "fgvc_aircraft", "stanford_cars", "food101", "sun397")


def commands():
    yield "vision-pilots", ["vision-suite", "--prepare", "--resume", "--datasets", *DATASETS]
    yield "mosi-pilot", ["multibench", "--dataset", "mosi"]
    yield "oxford-pets-full-tuning", ["finetune", "--dataset", "oxford_pets"]
    yield "ur-funny-pilot", ["multibench", "--dataset", "ur_funny"]
    yield "mosei-pilot", ["multibench", "--dataset", "mosei"]
    yield "oxford-pets-paper-1shot", ["vision-suite", "--resume", "--profile", "paper",
                                      "--datasets", "oxford_pets", "--shots", "1"]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def run():
    directory = OUT / "queue"
    with run_lock(directory):
        state_file = directory / "status.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        jobs = list(commands())
        for name, args in jobs:
            state.setdefault(name, {"state": "queued", "arguments": args})
        save_json(state_file, state)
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
    run()
