"""Restore the local user services after a machine restart, preserving completed evidence."""
import json
import subprocess
import sys

from .common import OUT, ROOT
from .queue import DATASETS, commands

MUSTARD_SOURCE = "c4df0f9d7d5702b526670d44ccd65926049658472d0ff356588346aaf7bca9c7"


def phase_done(phase):
    folder = OUT / "queue" if phase == "benchmarks" else OUT / "queue" / phase
    path = folder / "status.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    return all(state.get(name, {}).get("state") == "complete" and state[name]["arguments"] == args
               for name, args in commands(phase))


def start(name, arguments, complete, *, log=None, threads=2, nice=10):
    unit = "better-together-" + name
    check = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True)
    if check.stdout.strip() in ("active", "activating", "reloading"):
        print(f"{name}: already running")
        return
    if complete:
        print(f"{name}: completed evidence exists")
        return
    cmd = ["systemd-run", "--user", "--collect", "--unit=" + unit, "--working-directory=" + str(ROOT),
           f"--property=Nice={nice}", f"--setenv=OMP_NUM_THREADS={threads}", "--setenv=OPENBLAS_NUM_THREADS=2",
           "--setenv=TOKENIZERS_PARALLELISM=false"]
    if log:
        cmd.extend(["--property=StandardOutput=append:" + str(OUT / log), "--property=StandardError=inherit"])
    subprocess.run([*cmd, sys.executable, "-u", *arguments], check=True)


def resume():
    OUT.mkdir(parents=True, exist_ok=True)
    reports = OUT / "reports"
    start("sun397", ["reproduce.py", "prepare", "sun397"], (OUT/"assets/sun397/source.json").is_file(),
          log="sun397-download.log", nice=12)
    mustard = ["reproduce.py","multibench","--dataset","mustard","--profile","paper"]
    if (OUT/"provenance"/"sources"/(MUSTARD_SOURCE+".py")).exists():
        mustard.extend(["--source-sha256", MUSTARD_SOURCE])
    start("mustard", mustard,
          (reports/"mustard-paper-x-100-0_1_2.json").is_file(), log="mustard-paper.log")
    for phase, predecessor in (("benchmarks", None), ("ssl", "mustard"), ("public-tables", "benchmarks"), ("aligned", None)):
        args = ["-m", "reproduction.queue", "--phase", phase]
        if predecessor:
            args.extend(["--after-unit", "better-together-" + predecessor + ".service"])
        start(phase, args, phase_done(phase))
    start("neurons", ["reproduce.py","neurons","--device","cpu"], (OUT/"analyses/mustard-neurons/latest.json").is_file(),
          log="mustard-neurons.log", threads=3, nice=12)
    audio_done = all((OUT/"audio"/f"esc-{n}-{s}shot-pilot-0_1_2"/"summary.json").is_file()
                     for n in (19,27) for s in (1,2,4))
    start("audio", ["reproduce.py","audio","--device","cpu"], audio_done, log="esc-audio.log", nice=13)
    ratio_done = any(json.loads(p.read_text()).get("seeds") == [1,2,3]
                     for p in (OUT/"ratios/oxford_pets").glob("*/summary.json"))
    start("oxford-ratio", ["reproduce.py","ratio","--device","cpu"], ratio_done, log="oxford-ratio.log", threads=3, nice=12)
    start("projection", ["reproduce.py","projection-trial","--wait-for-features"],
          all((OUT/"projection"/ds/"summary.json").exists() for ds in DATASETS), log="projection-trial.log")
    start("sun-geometry", ["reproduce.py","geometry","--dataset","sun397","--wait-for-reports"],
          (OUT/"analyses/geometry/sun397/pilot/summary.json").exists(), log="sun397-geometry.log", threads=3, nice=12)
