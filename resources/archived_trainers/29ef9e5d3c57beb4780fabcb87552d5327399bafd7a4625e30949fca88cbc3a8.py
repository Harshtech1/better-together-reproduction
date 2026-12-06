"""Replay Table 21 on distinct unseen files after auditing the official Table 3 rosters."""
import hashlib
import itertools
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from .appendix_inputs import retained_test
from .audit import predictions
from .common import OUT, file_hash, run_lock, save_json, save_tensor, status
from .coverage import PROBE_METHODS, PUBLIC_VISION
from .report import write_csv
from .table1_pairs import digest, read_csv


def verify_car_archive():
    base = OUT/"appendix-inputs/table3"
    evidence = json.loads((base/"summary.json").read_text())
    if file_hash(base/"stanford_cars.csv") != evidence["per_dataset_sha256"]["stanford_cars"]:
        raise ValueError("Stanford Cars file manifest differs from Table 3 audit")
    records = read_csv(base/"stanford_cars.csv")
    counts = Counter(r["sha256"] for r in records)
    duplicates = [r for r in records if counts[r["sha256"]]>1]
    details = json.loads((OUT/"assets/stanford_cars/source.json").read_text())
    archive = Path(details["archive"])
    if file_hash(archive) != details["sha256"]:
        raise ValueError("Stanford Cars source archive changed")
    with zipfile.ZipFile(archive) as z:
        source_files = {}
        for info in z.infolist():
            parts = PurePosixPath(info.filename).parts
            if len(parts)>=2 and parts[-2] in ("cars_train","cars_test") and not info.is_dir():
                key = "/".join(parts[-2:])
                if key in source_files:
                    raise ValueError(f"Ambiguous Stanford Cars archive path {key}")
                source_files[key] = info
        for row in duplicates:
            key = "/".join(PurePosixPath(row["path"]).parts[-2:])
            source = source_files[key]
            with z.open(source) as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=row["sha256"]:
                    raise ValueError(f"Local and original Stanford Cars JPEG differ at {key}")
            row["archive_member"] = source.filename
    dest = OUT/"appendix-inputs/duplicates"
    write_csv(dest/"stanford-cars-source-files.csv",duplicates,list(duplicates[0]) if duplicates else [*records[0],"archive_member"])
    save_json(dest/"stanford-cars-source.json",dict(archive_sha256=details["sha256"],duplicate_groups=sum(n>1 for n in counts.values()),
              verified_original_files=len(duplicates),duplicate_manifest_sha256=file_hash(dest/"stanford-cars-source-files.csv")))


def analyze(ds, profile, records):
    source = OUT/"aligned/clip_rn50"/ds/f"-1shot-{profile}-1_2_3"
    audit = OUT/"checks/clip-full"/profile/ds
    manifest = json.loads((source/"summary.json").read_text())
    original = json.loads((audit/"summary.json").read_text())
    if ((manifest["dataset"],manifest["profile"],manifest["shots"],manifest["seeds"])!=(ds,profile,-1,[1,2,3]) or
            original["source_sha256"]!=file_hash(source/"summary.json") or original["seed_report_sha256"]!=file_hash(source/"per-seed.csv")):
        raise ValueError(f"Table 21 reports have changed at {source}")
    cache = OUT/manifest["feature_manifest"]
    meta = json.loads((cache/"manifest.json").read_text())
    if (meta["config"]["dataset"]!=ds or meta["config"]["encoder"]!="clip_rn50" or
            file_hash(cache/"test.pt")!=meta["sha256"]["test"]):
        raise ValueError(f"Incorrect CLIP feature cache for {ds}")
    test = torch.load(cache/"test.pt",mmap=True,map_location="cpu",weights_only=True)
    keep = retained_test(records)
    roster = [r for r in records if r["split"]=="test"]
    if ([r["item"] for r in roster]!=test["paths"] or [r["label"] for r in roster]!=test["y"].tolist()
            or [r["index"] for r in roster]!=list(range(len(test["y"])))):
        raise ValueError(f"Raw file identities and CLIP features disagree for {ds}")
    refs = read_csv(audit/"per-checkpoint.csv")
    if len(refs)!=9 or {(r["method"],int(r["seed"])) for r in refs}!=set(itertools.product(PROBE_METHODS,(1,2,3))):
        raise ValueError("All nine independently audited Table 21 classifiers are required")
    dest = OUT/"appendix-inputs/duplicates"/profile/ds
    with run_lock(dest):
        by_seed, decisions = [], {}
        for ref in refs:
            ckpt = OUT/"aligned/candidates"/ref["candidate"]/"model.pt"
            if file_hash(ckpt)!=ref["checkpoint_sha256"]:
                raise ValueError(f"Changed Table 21 checkpoint {ckpt}")
            pred = predictions(test["x"],torch.load(ckpt,map_location="cpu",weights_only=True),torch.device("cpu"))
            correct = pred==test["y"]
            if digest(pred.numpy())!=ref["predictions_sha256"] or int(correct.sum())!=int(ref["correct"]):
                raise ValueError("Unfiltered Table 21 decisions failed to replay")
            name,seed = ref["method"],int(ref["seed"])
            decisions[f"{name}-{seed}"] = pred
            by_seed.append(dict(method=name,seed=seed,candidate=ref["candidate"],official_correct=int(correct.sum()),
                           official_items=len(correct),official_pct=100*float(correct.double().mean()),
                           distinct_correct=int(correct[keep].sum()),distinct_items=len(keep),
                           distinct_pct=100*float(correct[keep].double().mean()),checkpoint_sha256=ref["checkpoint_sha256"]))
        means = {m:{k:float(np.mean([r[k] for r in by_seed if r["method"]==m])) for k in ("official_pct","distinct_pct")}
                 for m in PROBE_METHODS}
        excluded = {str(r["index"]):r["test_sensitivity"] for r in roster if r["test_sensitivity"]!="retained"}
        write_csv(dest/"per-seed.csv",by_seed,list(by_seed[0]))
        save_tensor(dest/"decisions.pt",dict(paths=test["paths"],truth=test["y"],retained=torch.tensor(keep),predictions=decisions))
        output = dict(dataset=ds,profile=profile,total=len(test["y"]),retained=len(keep),excluded=excluded,means=means,
                      original_test_predictions=len(test["y"])*9,original_audit_sha256=file_hash(audit/"summary.json"),
                      manifest_sha256=file_hash(OUT/"appendix-inputs/table3"/(ds+".csv")),
                      official_uml_gain_pp=means["uml"]["official_pct"]-means["unimodal"]["official_pct"],
                      distinct_uml_gain_pp=means["uml"]["distinct_pct"]-means["unimodal"]["distinct_pct"],
                      official_init_gain_pp=means["uml_init"]["official_pct"]-means["unimodal"]["official_pct"],
                      distinct_init_gain_pp=means["uml_init"]["distinct_pct"]-means["unimodal"]["distinct_pct"],
                      implementation_sha256=file_hash(Path(__file__)),
                      per_seed_sha256=file_hash(dest/"per-seed.csv"),decisions_sha256=file_hash(dest/"decisions.pt"))
        save_json(dest/"summary.json",output)
        return output


def run(profiles):
    base = OUT/"appendix-inputs/table3"
    files = json.loads((base/"summary.json").read_text())["per_dataset_sha256"]
    verify_car_archive()
    for profile in profiles:
        summaries = []
        for ds in PUBLIC_VISION:
            if not (OUT/"checks/clip-full"/profile/ds/"summary.json").is_file():
                continue
            path = base/(ds+".csv")
            if file_hash(path)!=files[ds]:
                raise ValueError(f"Raw file manifest changed at {path}")
            records = [dict(index=int(r["index"]),label=int(r["label"]),item=r["path"],split=r["split"],
                            visual_sha256=r["sha256"]) for r in read_csv(path)]
            summaries.append(analyze(ds,profile,records))
        if summaries:
            dest = OUT/"appendix-inputs/duplicates"/profile
            rows = [{k:r[k] for k in ("dataset","total","retained","original_test_predictions","official_uml_gain_pp","distinct_uml_gain_pp",
                                      "official_init_gain_pp","distinct_init_gain_pp")} for r in summaries]
            write_csv(dest/"comparison.csv",rows,list(rows[0]))
            save_json(dest/"summary.json",dict(datasets=len(rows),original_test_predictions=sum(r["original_test_predictions"] for r in rows),
                      held_out=sum(r["total"] for r in rows),retained=sum(r["retained"] for r in rows),
                      max_uml_gain_change_pp=max(abs(r["official_uml_gain_pp"]-r["distinct_uml_gain_pp"]) for r in rows),
                      max_init_gain_change_pp=max(abs(r["official_init_gain_pp"]-r["distinct_init_gain_pp"]) for r in rows),
                      comparison_sha256=file_hash(dest/"comparison.csv")))
            status(f"Table 21 duplicate sensitivity replayed {sum(r['original_test_predictions'] for r in rows):,} {profile} decisions")
