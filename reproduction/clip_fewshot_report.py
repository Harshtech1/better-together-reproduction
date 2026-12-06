"""Show the two CLIP tables on a common set of datasets with replayed seed evidence."""
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from .common import file_hash
from .coverage import CLIP_ENCODERS, CLIP_SHOTS, PUBLIC_VISION


def completed(root, profile):
    cells = {}
    for path in (root/"checks/clip-fewshot"/profile).glob("*/*/*shot/summary.json"):
        run = json.loads(path.read_text())
        if "cpu_compared" not in run:
            continue
        ds,enc,shots = run["dataset"],run["encoder"],run["shots"]
        source = root/"aligned"/enc/ds/f"{shots}shot-{profile}-1_2_3"
        n = run["unique_test"]
        with (path.parent/"per-checkpoint.csv").open(newline="") as stream:
            native = list(csv.DictReader(stream))
        if (ds not in PUBLIC_VISION or enc not in CLIP_ENCODERS or shots not in CLIP_SHOTS or run["profile"]!=profile
                or run["checkpoints"]!=9 or run["seeds"]!=[1,2,3] or run["predictions"]!=9*n or n<1
                or len(native)!=9 or any(r["trained_device"]!=r["replay_device"] for r in native)
                or run["cpu_compared"]!=sum(int(r["n_test"]) for r in native if r["trained_device"]!="cpu")
                or run["validation_candidates"]!=(9 if profile=="pilot" else 378)
                or run["source_sha256"]!=file_hash(source/"summary.json") or run["seeds_sha256"]!=file_hash(source/"per-seed.csv")
                or run["table_reference_sha256"]!=file_hash(Path(__file__).with_name("clip_reference.csv"))
                or any(file_hash(path.parent/k)!=v for k,v in run["evidence_sha256"].items())):
            raise ValueError(f"CLIP few-shot source or replay evidence differs at {path}")
        cells[enc,shots,ds] = (run,path.parent)
    return cells


def report_lines(root):
    from .report import write_csv
    rows, summary, totals = [], [], []
    for profile in ("pilot","paper"):
        cells = completed(root,profile)
        if not cells:
            continue
        runs = [v[0] for v in cells.values()]
        totals.append(dict(profile=profile,cells=len(runs),**{k:sum(r[k] for r in runs) for k in
                           ("checkpoints","predictions","validation_candidates","validation_predictions","cpu_compared","cpu_differences")}))
        for (enc,shot,ds),(r,folder) in sorted(cells.items()):
            for method in ("unimodal","uml","uml_init"):
                local,paper = r["local_pct"],r["paper_pct"]
                rows.append(dict(profile=profile,encoder=enc,shots=shot,dataset=ds,method=method,local_pct=local[method],
                                 paper_pct=paper[method],local_gain_pp=local[method]-local["unimodal"],paper_gain_pp=paper[method]-paper["unimodal"],
                                 per_seed=(folder/"per-checkpoint.csv").relative_to(root).as_posix(),
                                 images=(folder/"predictions.csv.gz").relative_to(root).as_posix()))
        for enc in CLIP_ENCODERS:
            for shot in CLIP_SHOTS:
                group = [r for (e,s,_),(r,_) in sorted(cells.items()) if (e,s)==(enc,shot)]
                if not group:
                    continue
                for method in ("uml","uml_init"):
                    changes = np.array([r["local_pct"][method]-r["local_pct"]["unimodal"] for r in group])
                    local = statistics.mean(changes)
                    published = statistics.mean(r["paper_pct"][method]-r["paper_pct"]["unimodal"] for r in group)
                    lo,hi = (None,None)
                    if len(group)==len(PUBLIC_VISION):
                        sample = np.random.default_rng(2025).choice(changes,(20000,len(group)),replace=True)
                        lo,hi = np.quantile(sample.mean(axis=1),[.025,.975]).tolist()
                    summary.append(dict(profile=profile,encoder=enc,shots=shot,method=method,datasets=len(group),local_gain_pp=local,
                                        paper_gain_pp=published,lower_95_pp=lo,upper_95_pp=hi))
    if not rows:
        return []
    write_csv(root/"tables/clip-fewshot-replayed.csv",rows,list(rows[0]))
    write_csv(root/"tables/clip-fewshot-macro.csv",summary,list(summary[0]))
    write_csv(root/"tables/clip-fewshot-counts.csv",totals,list(totals[0]))
    lines = ["## Tables 22 and 23 on matched public datasets", "",
             "Every accuracy comes from the saved classifier, the released few-shot indices and the official held-out images. "
             "The paper column averages exactly the same datasets as the local column. Each dataset has equal weight after averaging its three seeds. "
             "Nine-dataset intervals use 20,000 paired resamples of datasets. "
             "[All three methods and per-image decisions](tables/clip-fewshot-replayed.csv) · [Paired dataset intervals](tables/clip-fewshot-macro.csv)", "",
             "| Settings | CLIP encoder | Shots | Datasets | Ordinary UML gain, local / paper (pp) | Text-initialized gain, local / paper (pp) |",
             "|---|---|---:|---:|---:|---:|"]
    for i in range(0,len(summary),2):
        r,t = summary[i:i+2]
        lines.append(f"| {r['profile']} | {r['encoder']} | {r['shots']} | {r['datasets']}/9 | {r['local_gain_pp']:+.2f} / {r['paper_gain_pp']:+.2f} "
                     f"| {t['local_gain_pp']:+.2f} / {t['paper_gain_pp']:+.2f} |")
    for t in totals:
        lines.extend(["",f"The {t['profile']} replay checked {t['validation_candidates']:,} validation fits and {t['predictions']:,} test decisions "
                       f"from {t['checkpoints']:,} selected checkpoints. Among {t['cpu_compared']:,} predictions compared on both the GB10 and CPU, "
                       f"{t['cpu_differences']:,} class choices differed. [Verified totals](tables/clip-fewshot-counts.csv)"])
    return lines+[""]
