"""Compare the gains from adding text on identical recordings in the two ESC setups."""
import csv
import gzip
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .audio_prototypes import bootstrap_classes
from .common import OUT, file_hash, run_lock, save_json, status
from .report import write_csv


def run(subsets, shots, profile):
    for n,s in itertools.product(subsets, shots):
        name = f"esc-{n}-{s}shot"
        aligned = OUT/"audio-prototypes"/profile/name
        unaligned = OUT/"checks/figure6"/profile/name
        dest = OUT/"audio-setup-comparison"/profile/name
        for folder in (aligned,unaligned):
            source = json.loads((folder/"summary.json").read_text())
            if (source["subset"],source["shots"],source["profile"])!=(n,s,profile) or file_hash(folder/"predictions.csv.gz")!=source["evidence_sha256"]["predictions.csv.gz"]:
                raise ValueError(f"ESC comparison requires matching verified prediction files at {folder}")
        with run_lock(dest), gzip.open(aligned/"predictions.csv.gz","rt",newline="") as af, gzip.open(unaligned/"predictions.csv.gz","rt",newline="") as uf:
            counts, terms, seen = Counter(), Counter(), defaultdict(set)
            for a,u in zip(csv.DictReader(af),csv.DictReader(uf),strict=True):
                keys = ("file","category","file_fold","train_fold","seed","label")
                if any(a[k]!=u[k] for k in keys) or a["file_fold"]==a["train_fold"]:
                    raise ValueError("The aligned and unaligned ESC evaluations contain different recordings or fold roles")
                c, name_id, label = a["category"], a["file"], a["label"]
                role = (a["train_fold"],a["seed"])
                if role in seen[c,name_id]:
                    raise ValueError(f"Duplicate condition or seed for {name_id}")
                seen[c,name_id].add(role)
                counts[c] += 1
                terms[c,"aligned"] += int(a["audio_text"]==label)-int(a["audio_only"]==label)
                for method in ("uml","uml_init"):
                    terms[c,method] += int(u[method]==label)-int(u["unimodal"]==label)
            if (len(seen)!=40*n or len(counts)!=n or set(counts.values())!={480} or any(len(v)!=12 for v in seen.values())):
                raise ValueError("The ESC setup contrast has incomplete or repeated observations")
            classes, summaries = [], []
            for c in sorted(counts):
                effects = {k:100*terms[c,k]/counts[c] for k in ("aligned","uml","uml_init")}
                classes.append(dict(category=c,**effects,aligned_minus_uml_pp=effects["aligned"]-effects["uml"],
                                    aligned_minus_uml_init_pp=effects["aligned"]-effects["uml_init"]))
            for method in ("uml","uml_init"):
                changes = [r[f"aligned_minus_{method}_pp"] for r in classes]
                ci = bootstrap_classes(changes)
                summaries.append(dict(unaligned_method=method,aligned_text_gain_pp=statistics.mean(r["aligned"] for r in classes),
                                      unaligned_text_gain_pp=statistics.mean(r[method] for r in classes),difference_pp=statistics.mean(changes),
                                      low_95_pp=ci[0],high_95_pp=ci[1],classes_higher=sum(g>0 for g in changes)))
            write_csv(dest/"per-class.csv",classes,list(classes[0]))
            save_json(dest/"summary.json",dict(subset=n,shots=s,profile=profile,unique_recordings=len(seen),observations=sum(counts.values()),
                      aligned_sha256=file_hash(aligned/"summary.json"),unaligned_sha256=file_hash(unaligned/"summary.json"),
                      per_class_sha256=file_hash(dest/"per-class.csv"),implementation_sha256=file_hash(Path(__file__)),contrasts=summaries))
            status(f"Verified {len(seen)} common recordings for the ESC-{n} {s}-shot {profile} between-setup comparison")


def report_lines(root):
    rows = []
    for path in sorted((root/"audio-setup-comparison").glob("*/esc-*/summary.json")):
        run = json.loads(path.read_text())
        name, profile = path.parent.name,run["profile"]
        if (file_hash(path.parent/"per-class.csv")!=run["per_class_sha256"] or run["observations"]!=480*run["subset"]
                or file_hash(root/"audio-prototypes"/profile/name/"summary.json")!=run["aligned_sha256"]
                or file_hash(root/"checks/figure6"/profile/name/"summary.json")!=run["unaligned_sha256"]):
            raise ValueError(f"The two-setup audio contrast is stale at {path}")
        for item in run["contrasts"]:
            rows.append(dict(subset=run["subset"],shots=run["shots"],profile=profile,**item,
                             classes=(path.parent/"per-class.csv").relative_to(root).as_posix()))
    if not rows:
        return []
    write_csv(root/"tables/audio-setup-contrasts.csv",rows,list(rows[0]))
    lines = ["## Does adding text help more in the aligned audio setup?", "",
             "Each entry subtracts the unaligned setup’s gain from the aligned setup’s gain on the same recordings, folds and seeds. "
             "Each gain uses that setup’s own audio-only baseline. The setups also differ in projection, optimization and text representations, "
             "so the between-setup contrast includes those differences. The table uses text initialization in both setups. The CSV also gives the "
             "random-initialized unaligned comparison and class-varying uncertainty. [All paired contrasts](tables/audio-setup-contrasts.csv)", "",
             "| ESC classes | Shots | Settings | Aligned gain in pp | Unaligned gain in pp | Difference in pp (95% class interval) |",
             "|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        if r["unaligned_method"]=="uml_init":
            lines.append(f"| {r['subset']} | {r['shots']} | {r['profile']} | {r['aligned_text_gain_pp']:+.2f} | {r['unaligned_text_gain_pp']:+.2f} "
                         f"| {r['difference_pp']:+.2f} ({r['low_95_pp']:+.2f}, {r['high_95_pp']:+.2f}) |")
    return lines+[""]
