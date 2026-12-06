"""Run an explicit professor-review recipe from any current directory."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from restore_archives import restore

ROOT = Path(__file__).resolve().parents[1]


def load_recipe(name):
    path = ROOT / "experiments" / f"{name}.json"
    recipe = json.loads(path.read_text())
    if not recipe.get("steps") or any(
        not isinstance(step, list) or not step or not all(isinstance(x, str) for x in step)
        for step in recipe["steps"]
    ):
        raise ValueError(f"Invalid steps in {path}")
    return recipe


def commands(recipe, device, batch_size):
    replacements = {"{device}": device, "{feature_batch_size}": str(batch_size)}
    return [[sys.executable, "-u", str(ROOT / "reproduce.py"),
             *(replacements.get(token, token) for token in step)] for step in recipe["steps"]]


def main():
    choices = sorted(p.stem for p in (ROOT / "experiments").glob("*.json"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=choices)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without downloads or training")
    args = parser.parse_args()
    if args.feature_batch_size < 1:
        parser.error("--feature-batch-size must be positive")
    recipe = load_recipe(args.recipe)
    plan = commands(recipe, args.device, args.feature_batch_size)
    print(recipe["description"], flush=True)
    for i, command in enumerate(plan, 1):
        print(f"{i:02d}. {shlex.join(command)}", flush=True)
    if args.dry_run:
        return
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Run tools/check_environment.py --device cuda first.")
    # One recipe at a time avoids concurrent writers to shared feature and report files.
    folder = ROOT / "results/handoff"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".recipe.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another handoff recipe is running in this source folder")
        restore()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        run_dir = folder / f"{args.recipe}-{stamp}"
        run_dir.mkdir()
        state = dict(recipe=args.recipe, started_utc=stamp, commands=plan, steps=[])
        state_path = run_dir / "status.json"

        def save():
            temp = state_path.with_suffix(".tmp")
            temp.write_text(json.dumps(state, indent=2) + "\n")
            temp.replace(state_path)

        env = dict(os.environ, PYTHONUNBUFFERED="1")
        # Small frozen probes slow down substantially with a huge CPU thread pool.
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("MKL_NUM_THREADS", "4")
        for i, command in enumerate(plan, 1):
            log = run_dir / f"{i:02d}-{command[3]}.log"
            record = dict(step=i, command=command, status="running", log=log.name)
            state["steps"].append(record)
            save()
            print(f"\nRunning step {i}/{len(plan)}. Log: {log}", flush=True)
            with log.open("w") as output:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True)
                try:
                    for line in process.stdout:
                        output.write(line)
                        output.flush()
                        print(line, end="", flush=True)
                    code = process.wait()
                except KeyboardInterrupt:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    record["status"] = "interrupted"
                    save()
                    raise
            record.update(status="complete" if code == 0 else "failed", returncode=code)
            save()
            if code:
                raise SystemExit(code)
        state["status"] = "complete"
        save()
        print(f"Recipe complete. Status: {state_path}", flush=True)


if __name__ == "__main__":
    main()
