"""Restore the local user services after a machine restart, preserving completed evidence."""
import json
import hashlib
import subprocess
import sys

from .common import OUT, ROOT, file_hash, fingerprint
from .queue import DATASETS, commands, current_result, recovered_grid
from .paper_checks import paper_jobs, prototype_audit_current, prototype_progress, ready_reports, verified_reports

MUSTARD_SOURCE = "c4df0f9d7d5702b526670d44ccd65926049658472d0ff356588346aaf7bca9c7"


def phase_done(phase):
    folder = OUT / "queue" if phase == "benchmarks" else OUT / "queue" / phase
    path = folder / "status.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    return all(state.get(name, {}).get("arguments") == args and current_result(phase,args) and
               (state[name]["state"] == "complete" or (state[name]["state"] == "failed" and recovered_grid(phase, name)))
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
    if (OUT/"imagenet-esc/inputs/summary.json").is_file():
        esc_image_services()
    if (OUT / "imagenet-esc/unaligned-dino/supplemental/inputs/summary.json").is_file():
        esc_dino_services()
    if (OUT / "imagenet-vitb16/inputs/summary.json").is_file():
        vit_table_service()
    if (OUT/"imagenet-esc/inputs/summary.json").is_file() and (OUT/"imagenet-vitb16/text/summary.json").is_file():
        rn50_table_service()
    if (OUT / "imagenet-vitb16/oxford-normalization/summary.json").is_file():
        native_normalization_service()
    if (OUT / "imagenet-shifts").is_dir() and (OUT / "imagenet-rn50/table22/pilot/1shot/summary.json").is_file():
        shift_service()
    if (OUT/"ssl/oxford_pets-pilot-100epochs-0_1_2.json").is_file():
        oxford_uml_service()
    if (OUT / "table1-readout/oxford_pets/summary.json").is_file():
        oxford_readout_service()
    if (reports/"mosi-pilot-x-100-0_1_2.json").is_file():
        affect_pair_service()
    if (OUT/"bert-vision/supplemental/inputs/summary.json").is_file():
        bert_vision_service()
    from .ssl_report import completed as ssl_results
    start("ssl-audit", ["reproduce.py","audit-ssl","--wait"],len(ssl_results(OUT))==6,
          log="ssl-audit.log",nice=13)
    paired = ("mustard", "oxford_pets", "dtd", "ucf101")
    start("table1-paired", ["reproduce.py", "pair-table1", "--datasets", *paired, "--wait"],
          all((OUT/"table1-paired"/ds/"summary.json").is_file() for ds in paired), log="table1-paired.log", nice=13)
    start("sun397", ["reproduce.py", "prepare", "sun397"], (OUT/"assets/sun397/source.json").is_file(),
          log="sun397-download.log", nice=12)
    mustard = ["reproduce.py","multibench","--dataset","mustard","--profile","paper"]
    if (OUT/"provenance"/"sources"/(MUSTARD_SOURCE+".py")).exists():
        mustard.extend(["--source-sha256", MUSTARD_SOURCE])
    start("mustard", mustard,
          (reports/"mustard-paper-x-100-0_1_2.json").is_file(), log="mustard-paper.log")
    start("clip-fewshot-grid", ["-m","reproduction.queue","--phase","clip-fewshot-grid","--after-unit","better-together-prompt-counts.service"],
          phase_done("clip-fewshot-grid"), threads=2, nice=14)
    start("appendix-ratios",["-m","reproduction.queue","--phase","appendix-ratios","--after-unit","better-together-prompt-audit.service"],
          phase_done("appendix-ratios"),threads=2,nice=14)
    from .clip_fewshot_report import completed as clip_fewshot_results
    start("clip-fewshot-audit",["reproduce.py","audit-clip-fewshot","--resume"],
          len(clip_fewshot_results(OUT,"pilot"))==90,log="clip-fewshot-audit.log",threads=2,nice=14)
    start("clip-prototypes", ["-m", "reproduction.queue", "--phase", "clip-prototypes",
                              "--after-unit", "better-together-clip-fewshot-audit.service"],
          (OUT/"clip-prototypes/decision.json").is_file(), threads=2, nice=13)
    for phase, predecessor in (("benchmarks", None), ("ssl", "mustard"), ("ssl-grid", "ssl"),
                               ("aligned", None), ("clip-full", "aligned"), ("ratios", None), ("clip-ratios", None), ("ratio-heads", None),
                               ("batch-ratios", "aligned"), ("public-tables", "batch-ratios"),
                               ("prompt-granularity", "clip-ratios"), ("prompt-counts", "ratios"),
                               ("additional-shots", None), ("backbone-probes", "additional-shots"), ("appendix-probe-grids", "additional-shots"),
                               ("unrelated-text", "prompt-granularity"), ("unrelated-grid","unrelated-text"), ("clip-full-grid", "clip-full"),
                               ("language-encoders", "prompt-granularity"), ("language-grid", "language-encoders"),
                               ("finetune-ratios", "benchmarks"), ("clip-tuning", None), ("oxford-ssl-grid", None),
                               ("backbone-tuning","oxford-ssl-grid"), ("prompt-grid","unrelated-grid"), ("text-tuning",None),
                               ("backbone-probe-grid","clip-full-grid")):
        args = ["-m", "reproduction.queue", "--phase", phase]
        if predecessor:
            args.extend(["--after-unit", "better-together-" + predecessor + ".service"])
        start(phase, args, phase_done(phase))
    public_state = OUT / "queue/public-tables/status.json"
    if public_state.is_file():
        jobs = json.loads(public_state.read_text())
        for ds in ("mosi", "ur_funny", "mosei"):
            name = f"{ds}-paper"
            if jobs.get(name, {}).get("state") == "failed":
                start(f"{ds}-retry", ["reproduce.py", "multibench", "--dataset", ds, "--profile", "paper"],
                      (reports / f"{ds}-paper-x-100-0_1_2.json").is_file(), log=f"{ds}-paper-retry.log", nice=13)
    start("neurons", ["reproduce.py","neurons","--device","cpu"], (OUT/"analyses/mustard-neurons/latest.json").is_file(),
          log="mustard-neurons.log", threads=3, nice=12)
    from .neuron_figure_report import completed as checked_neurons
    start("neuron-figures", ["reproduce.py", "neuron-figures"], bool(checked_neurons(OUT)),
          log="mustard-neuron-figures.log", threads=3, nice=12)
    from .coverage import CLIP_SHOTS, prompt_runs
    if all(len(prompt_runs(OUT,s))==5 for s in ("counts","granularity")):
        start("prompt-audit", ["reproduce.py","audit-prompts"],
              all((OUT/"checks/prompts/pilot"/s/f"{n}shot/summary.json").is_file()
                  for s in ("counts","granularity") for n in CLIP_SHOTS),log="sun397-prompt-audit.log",threads=2,nice=14)
    audio_done = all((OUT/"audio"/f"esc-{n}-{s}shot-pilot-0_1_2"/"summary.json").is_file()
                     for n in (19,27) for s in (1,2,4))
    start("audio", ["reproduce.py","audio","--device","cpu"], audio_done, log="esc-audio.log", nice=13)
    from .audio_table import completed as audited_audio
    start("audio-audit", ["reproduce.py","audit-audio"], len(audited_audio(OUT,"pilot")) == 12, log="esc-audio-audit.log", nice=12)
    start("audio-grid", ["-m","reproduction.queue","--phase","audio-grid","--after-unit","better-together-audio-audit.service"],
          phase_done("audio-grid"), threads=1, nice=16)
    start("audio-primary", ["-m", "reproduction.queue", "--phase", "audio-primary"],
          phase_done("audio-primary"), threads=1, nice=14)
    from .audio_prototypes import current as audio_transfer_current
    start("audio-transfer", ["reproduce.py", "audio-prototypes", "--profile", "paper", "--wait"],
          all(audio_transfer_current(n, s, "paper") for n in (19, 27) for s in (1, 2, 4)),
          log="esc-transfer.log", threads=2, nice=14)
    unaligned_done = all((OUT/"audio-unaligned"/f"esc-{n}-{s}shot-pilot-0_1_2"/"summary.json").is_file()
                         for n in (19,27) for s in (1,2,4))
    start("audio-unaligned", ["reproduce.py","audio","--encoder","openllama","--device","cpu","--text-device","cuda"],
          unaligned_done, log="esc-openllama.log", nice=13, threads=3)
    start("audio-unaligned-grid", ["-m","reproduction.queue","--phase","audio-unaligned-grid","--after-unit","better-together-audio-grid.service"],
          phase_done("audio-unaligned-grid"), nice=16, threads=3)
    ratio_runs = [json.loads(path.read_text()) for path in (OUT/"ratios/oxford_pets").glob("*/summary.json")
                  if (path.parent/"surface.png").is_file()]
    ratio_done = any(run.get("encoder","dino") == "dino" and run.get("head","text") == "text" and
                     run.get("seeds") == [1,2,3] for run in ratio_runs)
    start("oxford-ratio", ["reproduce.py","ratio","--device","cpu"], ratio_done, log="oxford-ratio.log", threads=3, nice=12)
    start("projection", ["reproduce.py","projection-trial","--wait-for-features"],
          all((OUT/"projection"/ds/"summary.json").exists() for ds in DATASETS), log="projection-trial.log")
    full_oxford = reports / "oxford_pets-1shot-paper-12800-unimodal_uml_uml_init_trimmed_capacity_control-1_2_3.json"
    start("oxford-grid", ["-m", "reproduction.queue", "--phase", "oxford-grid", "--after-unit",
                          "better-together-projection.service"], full_oxford.is_file() or phase_done("oxford-grid"))
    start("fewshot-grids", ["-m", "reproduction.queue", "--phase", "fewshot-grids", "--after-unit",
                            "better-together-oxford-grid.service"], phase_done("fewshot-grids"))
    start("geometry-grid", ["-m", "reproduction.queue", "--phase", "geometry-grid"], phase_done("geometry-grid"), threads=3, nice=14)
    start("sun-geometry", ["reproduce.py","geometry","--dataset","sun397","--wait-for-reports"],
          (OUT/"analyses/geometry/sun397/pilot/summary.json").exists(), log="sun397-geometry.log", threads=3, nice=12)
    key = dict(datasets=list(DATASETS), shots=[1,2,4], profile="pilot", seeds=[1,2,3])
    audit_summary = OUT/"checks/table2"/fingerprint(key)/"summary.json"
    audit_done = audit_summary.is_file() and json.loads(audit_summary.read_text())["success"]
    start("table2-audit", ["reproduce.py", "audit-table2", "--wait-for-reports"], audit_done, log="table2-audit.log", nice=12)
    appendix_key = dict(datasets=list(DATASETS), shots=[8,16,-1], profile="pilot", seeds=[1,2,3])
    appendix_audit = OUT / "checks" / "table2" / fingerprint(appendix_key) / "summary.json"
    start("appendix-probe-audit", ["reproduce.py", "audit-table2", "--shots", "8", "16", "-1", "--wait-for-reports"],
          appendix_audit.is_file() and json.loads(appendix_audit.read_text())["success"], log="appendix-probe-audit.log", nice=13)
    verified = ready_reports(OUT).keys() & verified_reports(OUT)
    start("paper-checks", ["reproduce.py", "audit-paper-results", "--wait"],
          len(verified) == sum(1 for _ in paper_jobs()), log="paper-checks.log", nice=13)
    _, scored = prototype_progress(OUT)
    start("prototype-paper", ["reproduce.py", "follow-prototypes", "--wait"],
          len(scored) == 3 * len(DATASETS) and prototype_audit_current(OUT, scored),
          log="prototype-paper.log", nice=13)
    from .holdout_report import verified_cells as holdout_cells
    start("prototype-holdout", ["reproduce.py", "prototype-holdout"], len(holdout_cells(OUT)) == len(DATASETS),
          log="prototype-holdout.log", nice=12)
    mustard_result = reports/"mustard-paper-x-100-0_1_2.json"
    if mustard_result.is_file():
        digest = hashlib.sha256(mustard_result.read_bytes()).hexdigest()
        start("mustard-curriculum", ["reproduce.py", "check-curriculum"],
              (OUT/"checks"/"mustard-curriculum"/digest/"summary.json").is_file(), log="mustard-curriculum.log", nice=15)


def esc_image_services():
    for target in ("image","audio"):
        complete = all((OUT/"imagenet-esc/three-modal"/p/f"{target}-{n}-{k}shot"/"summary.json").is_file()
                       for p in ("pilot","paper") for n in (19,27) for k in (1,2,4))
        start("esc-three-modal-"+target, ["reproduce.py","esc-three-modal","--targets",target,"--profiles","pilot","paper"],
              complete, log=f"esc-three-modal-{target}.log", threads=1, nice=12)
    complete = all((OUT/"imagenet-esc/checks"/p/f"{t}-{n}-{k}shot"/"summary.json").is_file()
                   for p in ("pilot","paper") for t in ("image","audio") for n in (19,27) for k in (1,2,4))
    start("esc-three-modal-audit", ["reproduce.py","audit-esc-three-modal","--wait"],complete,
          log="esc-three-modal-audit.log",threads=2,nice=13)
    if (OUT/"imagenet-esc/imagenetv2/inputs/summary.json").is_file():
        done = all((OUT/"imagenet-esc/imagenetv2"/p/f"image-{n}-{k}shot/summary.json").is_file()
                   for p in ("pilot","paper") for n in (19,27) for k in (1,2,4))
        start("esc-imagenetv2",["reproduce.py","esc-imagenetv2","--wait"],done,log="esc-imagenetv2.log",threads=1,nice=14)
    trial = OUT / "imagenet-esc/initialization-trial"
    if (trial / "summary.json").is_file():
        start("esc-initialization-grid", ["reproduce.py", "esc-initialization-grid"],
              (trial / "validation-grid/summary.json").is_file(), log="esc-initialization-grid.log", threads=1, nice=14)


def vit_table_service():
    folder = OUT / "imagenet-vitb16"
    complete = all((folder / "table23" / profile / f"{k}shot/summary.json").is_file()
                   for profile in ("pilot","paper") for k in (1,2,4,8,16))
    start("imagenet-vit-table23", ["reproduce.py","imagenet-vit-table23","--prepare-text","--profiles","pilot","paper"],
          complete, log="imagenet-vit-table23.log", threads=2, nice=14)


def oxford_uml_service():
    base=OUT/"ssl"
    fixed=json.loads((base/"oxford_pets-pilot-100epochs-0_1_2.json").read_text())
    matches=[r["config"] for r in fixed["records"] if r["method"]=="uml"]
    done=len(matches)==3 and all(any((base/"candidates"/fingerprint(dict(c,lr=lr))/part).is_file()
                                     for part in ("validation.json", "nonfinite.json")) for c in matches for lr in (.001,.01))
    start("oxford-uml-grid",["reproduce.py","oxford-grid-uml"],done,log="oxford-uml-grid.log",threads=2,nice=10)


def oxford_last_seed_service():
    base = OUT / "ssl"
    fixed = json.loads((base / "oxford_pets-pilot-100epochs-0_1_2.json").read_text())
    config = next(r["config"] for r in fixed["records"] if r["method"] == "uml" and r["seed"] == 2)
    folder = base / "candidates" / fingerprint(dict(config, lr=.01))
    complete = any((folder / p).is_file() for p in ("validation.json", "nonfinite.json"))
    # The two original workers converge on the same candidate lock once image-only fitting has finished.
    start("oxford-uml-last-seed", ["reproduce.py", "oxford-grid-uml", "--rates", ".01", "--seeds", "2", "--after-image-grid"],
          complete, log="oxford-uml-last-seed.log", threads=2, nice=10)


def oxford_readout_current():
    source = OUT / "table1-paired/oxford_pets/lr-grid"
    fixed = OUT / "table1-readout/oxford_pets"
    dest = fixed / "lr-grid"
    marker = dest / "summary.json"
    if not marker.is_file() or not (source / "summary.json").is_file():
        return False
    saved = json.loads(marker.read_text())
    paired = json.loads((source / "summary.json").read_text())
    return (saved["protocol_sha256"] == file_hash(ROOT / "reproduction/oxford_selected_readout_trial.json")
            and saved["inputs"]["fixed_readout_sha256"] == file_hash(fixed / "summary.json")
            and saved["inputs"]["original_audits"] == paired["sources"]
            and saved["results"]["earlier_predictions_sha256"] == file_hash(source / "predictions.csv")
            and all((dest / p).is_file() and file_hash(dest / p) == h for p, h in saved["files"].items()))


def oxford_readout_service():
    start("oxford-selected-readout", ["reproduce.py", "follow-oxford-readout"], oxford_readout_current(),
          log="oxford-selected-readout.log", threads=2, nice=14)


def follow_oxford_readout():
    import time
    while not (OUT / "table1-paired/oxford_pets/lr-grid/summary.json").is_file():
        time.sleep(45)
    if oxford_readout_current():
        return
    args = [sys.executable, "-u", "reproduce.py", "table1-readout", "--vision-profile", "lr-grid"]
    subprocess.run(args, cwd=ROOT, check=True)
    subprocess.run([*args, "--audit-only"], cwd=ROOT, check=True)


def shift_service():
    base=OUT/"imagenet-shifts/transfer"
    done=all((base/domain/encoder/"pilot"/f"{k}shot/summary.json").is_file()
             for domain in ("imagenetv2","imagenet_a","imagenet_r","imagenet_sketch")
             for encoder in ("clip_vit_b16","clip_rn50") for k in (1,2,4,8,16))
    start("imagenet-shifts",["reproduce.py","shift-study"],done,log="imagenet-shifts.log",threads=2,nice=14)
    start("imagenet-shift-grids",["reproduce.py","follow-shift-grids","--wait"],False,
          log="imagenet-shift-grids.log",threads=2,nice=16)
    if (OUT/"imagenet-shifts/dino/supplemental").is_dir():
        dino_shift_services()


def affect_pair_service():
    datasets = ("mosi","ur_funny","mosei")
    start("affect-paired", ["reproduce.py","pair-affect-table1","--datasets",*datasets,
                            "--profiles","pilot","paper","--wait"], False, log="affect-paired.log",nice=15)


def esc_dino_services():
    from .esc_dino_report import completed, current_audit
    root = OUT / "imagenet-esc/unaligned-dino/supplemental"
    cohorts = {p: completed(OUT, "supplemental", p) for p in ("pilot", "paper")}
    start("esc-dino-figures", ["reproduce.py", "esc-dino", "--source", "supplemental", "--device", "cpu"],
          len(cohorts["pilot"]) == 12, log="esc-dino-figures.log", threads=2, nice=13)
    if (root / "inputs/summary.json").is_file():
        start("esc-dino-validation", ["reproduce.py", "follow-esc-dino-validation"],
              len(cohorts["paper"]) == 12, log="esc-dino-validation.log", threads=2, nice=17)
        start("esc-dino-replay", ["reproduce.py", "audit-esc-dino", "--wait"],
              all(len(records) == 12 and all(current_audit(folder, result) for folder, result in records.values())
                  for records in cohorts.values()),
              log="esc-dino-replay.log", threads=2, nice=16)


def follow_esc_dino_audits(source, profiles):
    import time
    from .esc_dino_report import completed, current_audit
    while True:
        total = 0
        for profile in profiles:
            records = completed(OUT, source, profile)
            for folder, result in records.values():
                if not current_audit(folder, result):
                    subprocess.run([sys.executable, "-u", "reproduce.py", "audit-esc-dino", "--source", source,
                                    "--profiles", profile], cwd=ROOT, check=True)
                    break
                total += 1
        if total == 12 * len(profiles):
            return
        time.sleep(45)


def follow_esc_dino_validation():
    import time
    from .esc_dino_report import completed
    while len(completed(OUT, "supplemental", "pilot")) < 12:
        time.sleep(60)
    while True:
        done = completed(OUT, "supplemental", "paper")
        if len(done) == 12:
            return
        for k in (1, 2, 4):
            for n in (19, 27):
                for target in ("audio", "image"):
                    if (target, n, k) in done:
                        continue
                    if target == "audio" and not (OUT / "checks/figure6/paper" / f"esc-{n}-{k}shot/summary.json").is_file():
                        continue
                    subprocess.run([sys.executable, "-u", "reproduce.py", "esc-dino", "--source", "supplemental",
                                    "--targets", target, "--subsets", str(n), "--shots", str(k), "--profile", "paper"],
                                   cwd=ROOT, check=True)
        time.sleep(45)


def bert_vision_service():
    base = OUT/"bert-vision/supplemental"
    done = all((base/"runs"/m/f"seed-{s}"/r/"summary.json").is_file() for s in (1,2,3)
               for m in ("scratch","bert") for r in ("frozen","unfreeze_after_2000"))
    start("bert-vision",["reproduce.py","follow-bert-vision"],done,log="bert-vision.log",threads=2,nice=16)


def follow_bert_vision():
    """Give the two active Oxford grid fits priority, then run each full BERT comparison in its own process."""
    import time
    from pathlib import Path
    base = OUT/"bert-vision/supplemental"
    oxford = OUT/"ssl/oxford_pets-lr-grid-100epochs-0_1_2.json"
    while not oxford.is_file():
        check = subprocess.run(["systemctl","--user","show","better-together-oxford-ssl-grid.service",
                                "--property=ActiveState","--value"],capture_output=True,text=True)
        if check.stdout.strip() in ("inactive","failed") or "could not be found" in check.stderr:
            break
        time.sleep(45)
    for seed in (1,2,3):
        for regime in ("frozen","unfreeze_after_2000"):
            for method in ("scratch","bert"):
                marker = base/"runs"/method/f"seed-{seed}"/regime/"summary.json"
                if marker.is_file():
                    continue
                needed = 8 if regime=="frozen" else 14
                while True:
                    available = next(int(line.split()[1])/1024**2 for line in Path("/proc/meminfo").read_text().splitlines()
                                     if line.startswith("MemAvailable:"))
                    if available>=needed:
                        break
                    time.sleep(45)
                subprocess.run([sys.executable,"-u","reproduce.py","bert-vision","--source","supplemental",
                                "--initializations",method,"--regimes",regime,"--seeds",str(seed)],cwd=ROOT,check=True)


def follow_ssl_audits(datasets,methods,profile,epochs,device):
    import time
    from .ssl_report import completed,selection
    pending={(ds,m) for ds in datasets for m in methods}
    while pending:
        pending.difference_update(completed(OUT,profile,epochs))
        for ds,method in sorted(pending):
            if selection(OUT,ds,method,profile,epochs):
                subprocess.run([sys.executable,"-u","reproduce.py","audit-ssl","--datasets",ds,"--methods",method,
                                "--profile",profile,"--epochs",str(epochs),"--device",device],cwd=ROOT,check=True)
                pending.remove((ds,method))
        if pending:
            time.sleep(30)


def follow_table1_pairs(datasets,profile,device):
    import time
    from .ssl_report import completed
    pending=set(datasets)
    while pending:
        available=completed(OUT,profile)
        for ds in sorted(pending):
            dest=OUT/"table1-paired"/ds
            if ds=="mustard":
                source=OUT/"reports/mustard-paper-x-100-0_1_2.json"
                if not source.is_file() or not (OUT/"checks/mustard-pooling"/file_hash(source)/"summary.json").is_file():
                    continue
                original=OUT/"checks/multibench/mustard-paper-x-100-0_1_2/summary.json"
                if not original.is_file():
                    continue
                sources={"baseline_audit":file_hash(original)}
            else:
                if any((ds,arm) not in available for arm in ("unimodal","uml")):
                    continue
                sources={arm:file_hash(available[ds,arm][1]/"summary.json") for arm in ("unimodal","uml")}
                if profile!="pilot":
                    dest=dest/profile
            marker=dest/"summary.json"
            saved=json.loads(marker.read_text()) if marker.is_file() else {}
            if (any(saved.get("sources",{}).get(arm)!=sha for arm,sha in sources.items()) or
                    any(not (dest/p).is_file() or file_hash(dest/p)!=sha for p,sha in saved.get("evidence_sha256",{}).items())):
                subprocess.run([sys.executable,"-u","reproduce.py","pair-table1","--datasets",ds,
                                "--vision-profile",profile,"--device",device],cwd=ROOT,check=True)
            pending.remove(ds)
        if pending:
            time.sleep(30)


def follow_affect_pairs(datasets, profiles, device):
    """Keep the GPU and data arrays in a short-lived child only while scoring a completed cohort."""
    import time
    runner = ROOT/"reproduction/affect_pairs.py"
    pending = {(d,p) for d in datasets for p in profiles}
    while pending:
        for dataset, profile in sorted(pending):
            source = OUT/"reports"/f"{dataset}-{profile}-x-100-0_1_2.json"
            if not source.is_file():
                continue
            marker = OUT/"table1-paired"/dataset/profile/"source-items.json"
            evidence = json.loads(marker.read_text()) if marker.is_file() else {}
            if (evidence.get("report_sha256") != file_hash(source) or evidence.get("runner_sha256") != file_hash(runner)
                    or any(not (marker.parent / f).is_file() or file_hash(marker.parent / f) != h
                           for f,h in evidence.get("files",{}).items())):
                subprocess.run([sys.executable,"-u","reproduce.py","pair-affect-table1","--datasets",dataset,
                                "--profiles",profile,"--device",device],cwd=ROOT,check=True)
            pending.remove((dataset, profile))
        if pending:
            time.sleep(45)


def dino_shift_services():
    base=OUT/"imagenet-shifts/dino"
    start("imagenet-llama-text",["reproduce.py","imagenet-llama-text"],(base/"text/summary.json").is_file(),
          log="imagenet-llama-text.log",threads=2,nice=15)
    start("imagenet-dino-support",["reproduce.py","shift-dino-support","--source","supplemental","--download"],
          (base/"supplemental/summary.json").is_file(),log="imagenet-dino-support.log",threads=2,nice=15)
    targets=[base/"supplemental/transfer"/d/"pilot/1shot/summary.json" for d in ("imagenetv2","imagenet_a","imagenet_r","imagenet_sketch")]
    done=all(p.is_file() and len(json.loads(p.read_text())["identity"]["fits"])==3 for p in targets)
    start("imagenet-dino-transfer",["reproduce.py","shift-dino-study"],done,log="imagenet-dino-transfer.log",threads=2,nice=15)
    dino_budget_service()


def dino_budget_service():
    from .shift_budgets import service_complete
    start("imagenet-dino-budgets", ["reproduce.py", "shift-dino-budgets"], service_complete(),
          log="imagenet-dino-budgets.log", threads=2, nice=16)


def rn50_table_service():
    base = OUT / "imagenet-rn50"
    finished = all((base/"table22"/profile/f"{k}shot/summary.json").is_file()
                   for profile in ("pilot","paper") for k in (1,2,4,8,16))
    start("imagenet-rn50-table22", ["reproduce.py","imagenet-rn50-table22","--prepare","--profiles","pilot","paper","--device","cuda"],
          finished, log="imagenet-rn50-table22.log", threads=2, nice=15)


def native_normalization_service():
    from .native_clip_normalization import result_folder
    complete = all((result_folder(OUT,ds,enc,k)/"summary.json").is_file()
                   for ds in DATASETS for enc in ("clip_vit_b16","clip_rn50") for k in (1,2,4,8,16))
    start("native-clip-normalization", ["reproduce.py","native-clip-normalization"], complete,
          log="native-clip-normalization.log", threads=2, nice=15)
    if (OUT/"native-clip-normalization/design.json").is_file():
        folder = OUT/"native-clip-normalization/validation-grid"
        finished = all((folder/encoder/ds/f"{k}shot/summary.json").is_file()
                       for ds in DATASETS for encoder in ("clip_vit_b16","clip_rn50") for k in (1,2,4,8,16))
        start("native-normalization-grid", ["reproduce.py","follow-native-normalization-grids","--wait"], finished,
              log="native-normalization-grid.log", threads=1, nice=17)


def follow_native_normalization_grids(wait):
    import itertools
    import time
    import torch
    from .common import file_hash
    from .native_norm_grid import DEST, run_cell
    from .report import report

    torch.set_num_threads(1)
    processed = {}
    cells = list(itertools.product((1,2,4,8,16),DATASETS,("clip_vit_b16","clip_rn50")))
    while True:
        for k,ds,encoder in cells:
            source = OUT/"checks/clip-fewshot/paper"/encoder/ds/f"{k}shot/summary.json"
            if not source.is_file():
                continue
            target = DEST/encoder/ds/f"{k}shot/summary.json"
            identity = file_hash(source)
            if target.is_file() and processed.get((k,ds,encoder))==(identity,file_hash(target)):
                continue
            previous = file_hash(target) if target.is_file() else None
            run_cell(ds,encoder,k)
            result = file_hash(target)
            processed[k,ds,encoder] = (identity,result)
            if result != previous:
                report()
        if not wait or len(processed)==len(cells):
            return
        time.sleep(60)
