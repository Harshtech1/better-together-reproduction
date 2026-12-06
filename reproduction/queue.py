"""Continue the single-workstation benchmark queue and persist the outcome of each command."""
import json
import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .common import OUT, ROOT, file_hash, run_lock, save_json
from .coverage import LANGUAGE_ENCODERS, OTHER_BACKBONES, PUBLIC_VISION as DATASETS, complete_records


def paper_fewshot(dataset):
    return f"{dataset}-paper-fewshot", ["vision-suite", "--resume", "--datasets", dataset, "--profile", "paper"]


def additional_shots(dataset):
    return f"{dataset}-additional-shots", ["vision-suite", "--resume", "--datasets", dataset, "--shots", "8", "16", "-1"]


def recovered_grid(phase, name):
    if phase != "public-tables" or name not in ("mosi-paper", "ur_funny-paper", "mosei-paper"):
        return False
    path = OUT / "reports" / f"{name}-x-100-0_1_2.json"
    return complete_records(path, ("unimodal", "uml"), (0, 1, 2))


def current_result(phase, args):
    if phase=="backbone-probe-grid":
        ds,backbone,shot=args[2],args[4],int(args[6])
        path=OUT/"backbones"/backbone/ds/f"{shot}shot-paper-1_2_3"/"summary.json"
        if not path.is_file():
            return False
        run=json.loads(path.read_text())
        return (run["dataset"],run["backbone"],run["shots"],run["profile"],run["seeds"])==(ds,backbone,shot,"paper",[1,2,3])
    if phase=="text-tuning":
        from .text_tuning_report import completed
        return (args[2],args[4],int(args[6])) in completed(OUT)
    if phase!="appendix-ratios":
        return True
    from .ratio_reference import APPENDIX
    fig = int(args[-1])
    path = OUT/"ratio-appendix"/f"figure{fig}"/"summary.json"
    if not path.is_file():
        return False
    run = json.loads(path.read_text())
    return (run["max_captions"]==APPENDIX[fig][1] and run["coordinates"]==5*(1+APPENDIX[fig][1])
            and run["reference_sha256"]==file_hash(ROOT/"reproduction/ratio_appendix_reference.csv"))


def commands(phase):
    if phase == "backbone-probe-grid":
        # Revisit the supervised full-data Oxford Pets control first. Each cell reuses compatible fixed-setting fits.
        for ds in DATASETS:
            for shots in (-1,1,2,4,8,16):
                for backbone in OTHER_BACKBONES:
                    yield f"{ds}-{backbone}-{shots}shot", ["backbone-probes","--dataset",ds,"--backbone",backbone,
                                                           "--shots",str(shots),"--profile","paper"]
        return
    if phase == "text-tuning":
        for seed in (1,2,3):
            for ds in ("stanford_cars","sun397"):
                for method in ("frozen","unfrozen","unimodal"):
                    yield f"{ds}-{method}-{seed}", ["text-tuning","--datasets",ds,"--methods",method,"--seeds",str(seed)]
        return
    if phase == "appendix-ratios":
        for fig in (27,29,25,28,26,31,30,24,19,21,17,20,18,23,22,16):
            yield f"figure{fig}",["appendix-ratio","--figure",str(fig)]
        return
    if phase == "prompt-grid":
        for shots in (1,2,4,8,16):
            for study in ("granularity","counts"):
                yield f"{study}-{shots}shot", ["prompt-study","--study",study,"--shots",str(shots),"--device","cpu","--profile","paper"]
                yield f"{study}-{shots}shot-audit", ["audit-prompts","--studies",study,"--shots",str(shots),"--profile","paper"]
        return
    if phase == "backbone-tuning":
        for profile in ("pilot","paper"):
            for ds in DATASETS:
                for encoder in ("dino_b16","dinov2_b14","dino_b8"):
                    for method in ("unimodal","uml","uml_init"):
                        yield f"{encoder}-{ds}-{method}-{profile}", ["backbone-tuning","--dataset",ds,"--backbones",encoder,
                                                                    "--methods",method,"--profile",profile]
        return
    if phase == "clip-prototypes":
        yield "one-shot-transfer", ["clip-prototypes"]
        return
    if phase == "clip-fewshot-grid":
        pairs = [("clip_rn50",ds,2) for ds in ("oxford_pets","dtd","oxford_flowers")]
        all_cells = [(encoder,ds,shots) for ds in DATASETS for shots in (1,2,4,8,16)
                     for encoder in ("clip_rn50","clip_vit_b16")]
        for encoder,ds,shots in dict.fromkeys(pairs + all_cells):
            name = f"{encoder}-{ds}-{shots}shot"
            cell = ["--datasets",ds,"--encoders",encoder,"--shots",str(shots),"--profile","paper"]
            yield name, ["aligned-vision",*cell,"--device","cpu","--feature-device","cuda"]
            yield name+"-audit", ["audit-clip-fewshot",*cell]
        return
    if phase == "oxford-ssl-grid":
        yield "oxford-pets-search", ["ssl-vision","--dataset","oxford_pets","--profile","lr-grid"]
        yield "oxford-pets-replay", ["audit-ssl","--datasets","oxford_pets","--profile","lr-grid"]
        yield "oxford-pets-paired", ["pair-table1","--datasets","oxford_pets","--vision-profile","lr-grid"]
        return
    if phase == "audio-unaligned-grid":
        for subset in (27,19):
            for shot in (1,2,4):
                shared = ["--subsets",str(subset),"--shots",str(shot),"--profile","paper"]
                name = f"esc-{subset}-{shot}shot"
                yield name,["audio","--encoder","openllama",*shared,"--device","cpu","--text-device","cuda"]
                yield name+"-replay",["figure6",*shared]
        return
    if phase == "geometry-grid":
        yield "sun397-geometry", ["geometry", "--dataset", "sun397", "--shots", "1", "2", "4", "8", "16", "--profile", "paper", "--wait-for-reports"]
        yield "sun397-geometry-comparison", ["compare-geometry", "--profile", "paper"]
        return
    if phase == "clip-tuning":
        for profile in ("pilot", "paper"):
            for dataset in DATASETS:
                for method in ("unimodal", "uml", "uml_init"):
                    yield f"{dataset}-{method}-{profile}", ["clip-finetune", "--datasets", dataset, "--methods", method, "--profile", profile]
        return
    if phase == "audio-primary":
        shared = ["--subsets", "27", "--shots", "1", "--profile", "paper"]
        yield "esc-27-1shot", ["audio", *shared, "--device", "cpu"]
        yield "esc-27-1shot-audit", ["audit-audio", *shared]
        yield "esc-27-1shot-transfer", ["audio-prototypes", *shared]
        return
    if phase == "finetune-ratios":
        for ratio in ("1","0.25","0.5","2","4"):
            for method in ("uml","uml_init"):
                yield f"sun397-{method}-{ratio}", ["finetune-ratio","--ratios",ratio,"--methods",method]
        return
    if phase == "audio-grid":
        for subset in (19,27):
            for shots in (1,2,4):
                name = f"esc-{subset}-{shots}shot"
                shared = ["--subsets", str(subset), "--shots", str(shots), "--profile", "paper"]
                yield name, ["audio", *shared, "--device", "cpu"]
                yield name+"-audit", ["audit-audio", *shared]
        return
    if phase == "appendix-probe-grids":
        for shots in (8,16,-1):
            for ds in DATASETS:
                name = f"{ds}-{shots}shot"
                yield name, ["vision-suite", "--resume", "--datasets", ds, "--profile", "paper", "--shots", str(shots)]
                yield name + "-audit", ["audit-table2", "--datasets", ds, "--profile", "paper", "--shots", str(shots)]
        return
    if phase in ("language-encoders","language-grid"):
        profile = "pilot" if phase == "language-encoders" else "paper"
        for name in LANGUAGE_ENCODERS:
            yield name, ["language-encoders", "--encoder", name, "--profile", profile]
        return
    if phase in ("unrelated-text","unrelated-grid"):
        for shots in (1,2,4,8,16):
            name = f"sun397-{shots}shot"
            args = ["unrelated-text","--shots",str(shots)]
            if phase=="unrelated-grid":
                yield name, [*args,"--profile","paper"]
                yield name+"-audit", ["audit-unrelated","--shots",str(shots),"--profile","paper"]
            else:
                yield name,args
        return
    if phase in ("clip-full", "clip-full-grid"):
        for ds in DATASETS:
            args = ["aligned-vision", "--datasets", ds, "--encoders", "clip_rn50", "--shots", "-1",
                    "--device", "cpu", "--feature-device", "cuda"]
            if phase == "clip-full":
                yield f"{ds}-full", args
            else:
                yield f"{ds}-grid", [*args, "--profile", "paper"]
                yield f"{ds}-audit", ["audit-clip-full", "--datasets", ds, "--profile", "paper"]
        return
    if phase == "backbone-probes":
        for backbone in OTHER_BACKBONES:
            for ds in DATASETS:
                yield f"{backbone}-{ds}", ["backbone-probes", "--backbone", backbone, "--dataset", ds]
        return
    if phase == "prototype-paper":
        for ds in DATASETS:
            yield f"{ds}-prototype", ["prototype-trial", "--profile", "paper", "--datasets", ds]
        return
    if phase == "additional-shots":
        for ds in DATASETS:
            yield additional_shots(ds)
        return
    if phase in ("prompt-granularity", "prompt-counts"):
        study = phase.removeprefix("prompt-")
        for shots in (1,2,4,8,16):
            yield f"sun397-{shots}shot", ["prompt-study","--study",study,"--shots",str(shots),"--device","cpu"]
        return
    if phase == "batch-ratios":
        for shots in (4,2,1,8,16):
            yield f"sun397-{shots}shot", ["batch-ratio", "--shots", str(shots)]
        return
    if phase == "ratio-heads":
        for encoder in ("clip_rn50","dino"):
            yield f"oxford-pets-{encoder}-random-head", ["ratio", "--dataset", "oxford_pets", "--encoder", encoder,
                                                       "--head", "random", "--device", "cpu", "--feature-device", "cuda"]
        return
    if phase == "oxford-grid":
        yield "oxford-pets-paper-1shot", ["vision-suite", "--resume", "--profile", "paper",
                                          "--datasets", "oxford_pets", "--shots", "1"]
        return
    if phase == "fewshot-grids":
        for ds in ("dtd", *(ds for ds in DATASETS if ds != "dtd")):
            yield paper_fewshot(ds)
        return
    if phase == "ratios":
        for ds in DATASETS:
            if ds != "oxford_pets":
                yield f"{ds}-ratio", ["ratio", "--dataset", ds, "--device", "cpu"]
        return
    if phase == "clip-ratios":
        for ds in DATASETS:
            yield f"{ds}-clip-ratio", ["ratio", "--dataset", ds, "--encoder", "clip_rn50",
                                      "--device", "cpu", "--feature-device", "cuda"]
        return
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
    if phase == "ssl-grid":
        for ds in ("oxford_pets", "dtd", "ucf101"):
            yield f"{ds}-ssl-grid", ["ssl-vision", "--dataset", ds, "--profile", "lr-grid"]
            yield f"{ds}-ssl-replay", ["audit-ssl", "--datasets", ds, "--profile", "lr-grid"]
            yield f"{ds}-ssl-paired", ["pair-table1","--datasets",ds,"--vision-profile","lr-grid"]
        return
    if phase == "public-tables":
        for ds in ("mosi", "ur_funny", "mosei"):
            yield f"{ds}-paper", ["multibench", "--dataset", ds, "--profile", "paper"]
        for ds in DATASETS:
            yield paper_fewshot(ds)
            yield f"{ds}-full-tuning", ["finetune", "--dataset", ds, "--profile", "paper",
                                        "--methods", "unimodal", "uml", "uml_init"]
            yield additional_shots(ds)
        return
    yield "vision-pilots", ["vision-suite", "--prepare", "--resume", "--datasets", *DATASETS]
    yield "mosi-pilot", ["multibench", "--dataset", "mosi"]
    yield "oxford-pets-full-tuning", ["finetune", "--dataset", "oxford_pets"]
    yield "ur-funny-pilot", ["multibench", "--dataset", "ur_funny"]
    yield "mosei-pilot", ["multibench", "--dataset", "mosei"]
    yield from commands("oxford-grid")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def text_tuning_jobs(jobs, state, directory):
    """Schedule Table 29 within the GB10's shared RAM while keeping its protocol and candidate order per fit."""
    waiting = [(name,args) for name,args in jobs if not
               (state[name]["state"] == "complete" and state[name]["arguments"] == args and current_result("text-tuning",args))]
    last_wait = None
    while waiting:
        free = next(int(line.split()[1]) / 1024**2 for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:"))
        for index, (name,args) in enumerate(waiting):
            ds, method = args[2], args[4]
            diagnostic = OUT/"checks/text-tuning"/ds/"summary.json"
            # GB10 supplies CPU and GPU allocations from the same physical memory.
            # The diagnostic discarded AdamW moments. The actual fit retains two FP32 values per parameter.
            reference = json.loads(diagnostic.read_text()) if diagnostic.is_file() else {}
            weights_gib = reference.get("trainable_text_parameters", 3324073600) * 4 / 1024**3
            peak = reference.get("peak_allocated_gib") or 15.0
            additional = 2 * weights_gib if method == "unfrozen" else -weights_gib
            needed = max(1., peak + additional) + 6.0
            if free >= needed:
                waiting.pop(index)
                with (directory/"memory-scheduling.log").open("a") as log:
                    print(f"{timestamp()} {name} estimated {needed:.1f} GiB, available {free:.1f} GiB", file=log)
                last_wait = None
                yield name, args
                break
        else:
            if last_wait != len(waiting):
                with (directory/"memory-scheduling.log").open("a") as log:
                    print(f"{timestamp()} waiting for shared memory, {len(waiting)} fits pending, {free:.1f} GiB available",file=log)
                last_wait = len(waiting)
            time.sleep(45)


def run(phase="benchmarks", after_unit=None):
    directory = OUT / "queue" if phase == "benchmarks" else OUT / "queue" / phase
    with run_lock(directory):
        state_file = directory / "status.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        jobs = list(commands(phase))
        for name, args in jobs:
            entry = state.setdefault(name, {"state": "queued", "arguments": args})
            if entry["state"] == "failed" and entry["arguments"] == args and recovered_grid(phase, name):
                entry.update(state="complete", recovered_from_exit_code=entry.get("exit_code"), exit_code=0)
        save_json(state_file, state)
        if after_unit:
            while subprocess.run(["systemctl", "--user", "is-active", "--quiet", after_unit]).returncode == 0:
                time.sleep(30)
        if phase in ("clip-tuning","oxford-ssl-grid"):
            while not (OUT / "table1-paired/oxford_pets/summary.json").is_file():
                if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "better-together-table1-paired"]).returncode:
                    break
                time.sleep(30)
        failed = []
        if phase == "text-tuning":
            jobs = text_tuning_jobs(jobs, state, directory)
        for name, args in jobs:
            entry = state[name]
            if entry["state"] == "complete" and entry["arguments"] == args and current_result(phase,args):
                continue
            if phase == "ssl-grid" and args[2] == "oxford_pets":
                # The dedicated Oxford queue runs precisely these three commands and keeps the main GPU comparison moving.
                oxford = OUT/"queue/oxford-ssl-grid/status.json"
                while oxford.is_file():
                    prior = next((r for r in json.loads(oxford.read_text()).values() if r["arguments"] == args), None)
                    if prior and prior.get("state") == "complete":
                        entry.update(state="complete", exit_code=0, finished=prior["finished"], log=prior["log"],
                                     source_queue="oxford-ssl-grid")
                        save_json(state_file, state)
                        break
                    if subprocess.run(["systemctl","--user","is-active","--quiet","better-together-oxford-ssl-grid"]).returncode:
                        break
                    time.sleep(30)
                if entry["state"] == "complete":
                    continue
            if phase == "ratios":
                feature_dir = OUT / "features" / args[2]
                while not all((feature_dir / f"{kind}.json").is_file() for kind in ("image", "text")):
                    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "better-together-benchmarks"]).returncode:
                        break
                    time.sleep(30)
            if phase == "clip-ratios":
                feature_dir = OUT / "aligned" / "features" / args[2] / "clip_rn50"
                while not any(feature_dir.glob("*/manifest.json")):
                    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "better-together-aligned"]).returncode:
                        break
                    time.sleep(30)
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


PHASES = ("benchmarks", "ssl", "public-tables", "aligned", "ratios", "clip-ratios",
                                             "ratio-heads", "oxford-grid", "fewshot-grids", "batch-ratios",
                                             "prompt-granularity", "prompt-counts", "additional-shots", "prototype-paper",
                                             "backbone-probes", "clip-full", "clip-full-grid", "unrelated-text",
                                             "language-encoders", "language-grid", "appendix-probe-grids", "audio-grid", "finetune-ratios",
                                             "unrelated-grid", "audio-primary", "clip-tuning", "ssl-grid", "oxford-ssl-grid", "geometry-grid", "audio-unaligned-grid",
                                             "clip-fewshot-grid", "clip-prototypes", "backbone-tuning", "prompt-grid", "appendix-ratios","text-tuning","backbone-probe-grid")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, default="benchmarks")
    parser.add_argument("--after-unit", help="Share the GPU slot of a previously started local user service")
    args = parser.parse_args()
    run(args.phase, args.after_unit)
