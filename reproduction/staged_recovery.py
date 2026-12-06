"""Continue the existing GB10 experiments with one CPU worker and a serialized accelerator queue."""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .common import OUT, ROOT, run_lock, save_json, status
from .queue import PHASES
from .services import oxford_last_seed_service, oxford_readout_current, oxford_uml_service, phase_done, start


DIRECTORY = OUT / "queue/staged-recovery"
CPU_PHASES = ("audio-grid", "audio-primary", "audio-unaligned-grid")
OXFORD = OUT / "table1-paired/oxford_pets/lr-grid/summary.json"


def unit_active(name):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", "better-together-" + name + ".service"]).returncode == 0


def now():
    return datetime.now(timezone.utc).isoformat()


def execute(lane, name, arguments):
    folder = DIRECTORY / lane
    folder.mkdir(exist_ok=True, parents=True)
    state = folder / (name + ".json")
    log = folder / (name + ".log")
    command = [sys.executable, "-u", *arguments]
    evidence = dict(name=name, command=arguments, started=now(), log=str(log.relative_to(OUT)), state="running")
    save_json(state, evidence)
    status(f"{lane} started {name}")
    with log.open("a", buffering=1) as stream:
        print(f"\n{evidence['started']}  {' '.join(arguments)}", file=stream)
        code = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
    evidence.update(finished=now(), returncode=code, state="complete" if code == 0 else "failed")
    save_json(state, evidence)
    status(f"{lane} finished {name}, exit {code}")
    return code == 0


def command(lane, name, *args):
    return execute(lane, name, ["reproduce.py", *args])


def phase(lane, name):
    if not phase_done(name):
        return execute(lane, name, ["-m", "reproduction.queue", "--phase", name])
    return True


def cpu():
    from .shift_budget_inputs import DEST
    from .shift_budgets import completed
    while unit_active("staged-image-baselines"):
        time.sleep(45)
    if len(completed(DEST, "pilot")) < 12:
        command("cpu", "higher-shot-baselines", "shift-dino-budgets", "--profiles", "pilot", "--stage", "image-only")
    from .esc_dino_report import completed as esc_results, current_audit
    for k in (1, 2, 4):
        for n in (19, 27):
            for target in ("audio", "image"):
                cells = esc_results(OUT, "supplemental", "pilot")
                if (target, n, k) not in cells:
                    command("cpu", f"esc-{target}-{n}-{k}", "esc-dino", "--targets", target, "--subsets", str(n), "--shots", str(k))
                    cells = esc_results(OUT, "supplemental", "pilot")
                if (target, n, k) in cells and not current_audit(*cells[target, n, k]):
                    command("cpu", f"esc-replay-{target}-{n}-{k}", "audit-esc-dino", "--profiles", "pilot")
    command("cpu", "aligned-esc-grid", "esc-three-modal", "--targets", "image", "audio", "--profiles", "paper")
    command("cpu", "aligned-esc-replay", "audit-esc-three-modal")
    command("cpu", "aligned-esc-pairs", "esc-select-pairs")
    for name in CPU_PHASES:
        phase("cpu", name)
    command("cpu", "unaligned-esc-grid", "esc-dino", "--profile", "paper")
    command("cpu", "unaligned-esc-replay", "audit-esc-dino")
    command("cpu", "higher-shot-uml", "shift-dino-budgets", "--profiles", "pilot", "paper")


def accelerator():
    retried_oxford = False
    while not OXFORD.is_file():
        active = unit_active("oxford-ssl-grid")
        save_json(DIRECTORY / "accelerator-wait.json", dict(awaiting=str(OXFORD.relative_to(OUT)), checked=now(),
                  primary_active=active, retried=retried_oxford))
        if not active:
            if retried_oxford:
                save_json(DIRECTORY / "accelerator/oxford-grid.json", dict(name="oxford-grid", state="failed", checked=now(),
                          reason="The Oxford queue stopped twice before producing the paired result.",
                          evidence="queue/oxford-ssl-grid/status.json"))
                break
            start("oxford-ssl-grid", ["-m", "reproduction.queue", "--phase", "oxford-ssl-grid"], False)
            oxford_uml_service()
            retried_oxford = True
        time.sleep(45)
    if OXFORD.is_file():
        save_json(DIRECTORY / "accelerator/oxford-grid.json", dict(name="oxford-grid", state="complete", checked=now(),
                  evidence=str(OXFORD.relative_to(OUT))))
    if OXFORD.is_file() and not oxford_readout_current():
        command("accelerator", "oxford-selected-blend", "table1-readout", "--vision-profile", "lr-grid")
        command("accelerator", "oxford-selected-replay", "table1-readout", "--vision-profile", "lr-grid", "--audit-only")
    captions = command("accelerator", "imagenet-captions", "imagenet-llama-text")
    if captions:
        command("accelerator", "one-shot-dino-transfer", "shift-dino-study")
    # All three fixed MOSEI visual encoders have finished. Complete their paired comparison before the 180-fit grids.
    if not (OUT / "reports/mosei-pilot-x-100-0_1_2.json").is_file():
        command("accelerator", "mosei-table1-fixed", "multibench", "--dataset", "mosei", "--profile", "pilot")
    if (OUT / "reports/mosei-pilot-x-100-0_1_2.json").is_file():
        command("accelerator", "mosei-fixed-pair", "pair-affect-table1", "--datasets", "mosei", "--profiles", "pilot")
    for ds in ("mosi", "ur_funny", "mosei"):
        if not (OUT / f"reports/{ds}-paper-x-100-0_1_2.json").is_file():
            command("accelerator", ds + "-table1-grid", "multibench", "--dataset", ds, "--profile", "paper")
        command("accelerator", ds + "-paired", "pair-affect-table1", "--datasets", ds, "--profiles", "paper")
    phase("accelerator", "ssl")
    phase("accelerator", "ssl-grid")
    command("accelerator", "whole-domain-clip", "shift-study")
    for name, args in (
        ("imagenet-vit", ("imagenet-vit-table23", "--prepare-text", "--profiles", "pilot", "paper")),
        ("imagenet-rn50", ("imagenet-rn50-table22", "--prepare", "--profiles", "pilot", "paper")),
        ("bert-image", ("follow-bert-vision",)),
    ):
        command("accelerator", name, *args)
    already = {"oxford-ssl-grid", "ssl", "ssl-grid", *CPU_PHASES}
    preferred = ("benchmarks", "fewshot-grids", "clip-full-grid", "backbone-probes", "appendix-ratios", "public-tables")
    for name in dict.fromkeys((*preferred, *PHASES)):
        if name not in already:
            phase("accelerator", name)
    command("accelerator", "paper-checkpoints", "audit-paper-results")
    command("accelerator", "report", "report")


def supervise():
    with run_lock(DIRECTORY):
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(f) for f in (cpu, accelerator)]
            for future in futures:
                future.result()
        failures = []
        for receipt in DIRECTORY.glob("*/*.json"):
            record = json.loads(receipt.read_text())
            if record.get("state") == "failed":
                failures.append(str(receipt.relative_to(OUT)))
        if failures:
            raise RuntimeError("The staged run recorded failed commands in " + ", ".join(failures))


def restore():
    start("oxford-ssl-grid", ["-m", "reproduction.queue", "--phase", "oxford-ssl-grid"], phase_done("oxford-ssl-grid"))
    oxford_uml_service()
    oxford_last_seed_service()
    start("staged-recovery", ["reproduce.py", "staged-work"], False, log="staged-recovery.log", threads=2, nice=13)
