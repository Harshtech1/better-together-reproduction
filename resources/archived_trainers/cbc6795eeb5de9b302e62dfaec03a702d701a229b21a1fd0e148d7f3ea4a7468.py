"""Figure 7 reference values and results from the matched BERT and random vision classifiers."""
import csv
import json
import statistics
from pathlib import Path

from .common import atomic_write, file_hash
from .report import write_csv


def paired(root,rows):
    import numpy as np
    from .shift_evaluation import paired_gain
    results = []
    for source,regime in sorted({(r["source"],r["regime"]) for r in rows}):
        compare={(r["initialization"],r["seed"]):r for r in rows if (r["source"],r["regime"])==(source,regime)}
        if not all((arm,s) in compare for arm in ("scratch","bert") for s in (1,2,3)):
            continue
        roster,truth=None,None
        predictions={}
        for seed in (1,2,3):
            starts=[]
            for arm in ("scratch","bert"):
                record=compare[arm,seed]
                path=root/record["predictions"]
                summary=json.loads((path.parent/"summary.json").read_text())
                starts.append((summary["identity"]["source_sha256"],summary["identity"]["image_start"]))
                with path.open(newline="") as stream:
                    decisions=list(csv.DictReader(stream))
                ids=[r["id"] for r in decisions]
                labels=np.array([int(r["label"]) for r in decisions])
                if roster is None:
                    roster,truth=ids,labels
                if ids!=roster or not np.array_equal(truth,labels) or len(set(ids))!=len(ids):
                    raise ValueError("BERT versus scratch requires the same held-out image in every row and seed")
                predictions[arm,seed]=np.array([int(r["prediction"]) for r in decisions])
            if starts[0]!=starts[1]:
                raise ValueError("Language and random initializations have different image weights or data rosters")
        baseline,treatment=(np.stack([predictions[arm,s] for s in (1,2,3)]) for arm in ("scratch","bert"))
        results.append(dict(source=source,regime=regime,seeds=3,images=len(truth),scratch_pct=100*(baseline==truth).mean(),
                            bert_pct=100*(treatment==truth).mean(),**paired_gain(truth,baseline,treatment)))
    return results


def report_lines(root):
    base = root/"bert-vision"
    if not base.is_dir():
        return []
    ref = Path(__file__).with_name("bert_vision_reference.csv")
    with ref.open(newline="") as stream:
        values = {(r["regime"],r["initialization"]):r for r in csv.DictReader(stream)}
    names = {"frozen":"Frozen transformer","unfreeze_after_2000":"Unfreeze after 2,000 updates"}
    lines = ["## Figure 7 transfer from a language model to image classification","",
             "Figure 7 compares random and pretrained BERT initialization of a vision transformer on ImageNet. "
             "Its four bar heights come from the vector PDF and match both printed relative gains. "
             "The local model projects 196 image patches of size 16 × 16, adds a learned class token and positions, "
             "and applies all 24 bidirectional layers of BERT-Large before a two-layer image classifier. "
             "[Paper, section B.4.4](https://arxiv.org/abs/2510.08492v1)","",
             "| Published training regime | Scratch | From BERT | Printed relative gain |","|---|---:|---:|---:|"]
    for regime,label in names.items():
        a,b = values[regime,"scratch"],values[regime,"bert"]
        lines.append(f"| {label} | {a['paper_pct_approx']}% | {b['paper_pct_approx']}% | +{b['printed_relative_gain_pct']}% |")
    rows = []
    for source in ("imagenet","supplemental"):
        path = base/source/"inputs/summary.json"
        if not path.is_file():
            continue
        info = json.loads(path.read_text())
        if info["roster_sha256"]!=file_hash(path.parent/"images.csv"):
            raise ValueError("Figure 7 image population changed")
        counts = info["counts"]
        source_name = "Original ImageNet" if source=="imagenet" else "Independent ImageNetV2 photos"
        lines += ["",f"**{source_name}.** The local split has {counts['train']:,} training, {counts['val']:,} validation, "
                  f"and {counts['test']:,} test images. "
                  + ("The supplementary sensitivity takes training photos from the authors’ Threshold0.7 and TopImages rosters. "
                     "The matched-frequency release is held out. The training split covers all 1,000 classes and validation covers 993. "
                     if source=="supplemental" else "")
                  +f"[Image identities and checksums](bert-vision/{source}/inputs/images.csv)"]
        checks = [json.loads(p.read_text()) for p in (base/source/"checks").glob("*/summary.json")]
        if checks:
            if len({(s["paired_image_start"],tuple(s["inputs"]),s["source"]) for s in checks})!=1:
                raise ValueError("Figure 7 diagnostics must share image weights and training photos")
            arms = ", ".join(sorted(c["initialization"] for c in checks))
            lines += ["",f"A real training update passed for {arms}. The independent patch construction and reference BERT "
                      "forward pass agree. The image projection received a gradient through the frozen encoder. "
                      f"[Update measurements](bert-vision/{source}/checks)"]
        for summary in (base/source/"runs").glob("*/seed-*/*/summary.json"):
            s = json.loads(summary.read_text())
            if (s["fit_sha256"]!=file_hash(summary.parent/"fit.json") or s["identity"]["source_sha256"]!=file_hash(path)
                    or any(file_hash(summary.parent/p)!=h for p,h in s["files"].items())):
                raise ValueError("Figure 7 held-out evidence changed")
            rows.append(dict(source=source,regime=s["regime"],initialization=s["identity"]["initialization"],
                             seed=s["identity"]["seed"],validation_pct=s["results"]["val"]["pct"],
                             test_pct=s["results"]["test"]["pct"],test_images=s["results"]["test"]["images"],
                             fit_sha256=s["fit_sha256"],predictions=str((summary.parent/"test.csv").relative_to(root))))
    lines += ["","The reconstruction uses an effective batch of 64, a peak AdamW learning rate of 0.00005, "
              "50 warmup updates and cosine decay through 3,000 updates. The two regimes for each initialization "
              "share the first 2,000 updates. The paper gives the unfreezing step and architecture. "
              "The final training budget, optimizer schedule and 1,024-unit GELU head are reconstruction choices.",""]
    if rows:
        rows.sort(key=lambda r:(r["source"],r["regime"],r["initialization"],r["seed"]))
        write_csv(base/"per-run.csv",rows,list(rows[0]))
        lines+=["| Training set | Regime | Initialization | Completed seeds | Three-seed test accuracy |",
                "|---|---|---|---:|---:|"]
        for source,regime,arm in sorted({(r["source"],r["regime"],r["initialization"]) for r in rows}):
            group=[r for r in rows if (r["source"],r["regime"],r["initialization"])==(source,regime,arm)]
            score=f"{statistics.mean(r['test_pct'] for r in group):.2f}%" if {r["seed"] for r in group}=={1,2,3} else "Pending"
            lines.append(f"| {source} | {names[regime]} | {arm} | {len(group)} | {score} |")
        lines+=["","[Per-run validation, test scores and prediction files](bert-vision/per-run.csv)",""]
        comparisons=paired(root,rows)
        if comparisons:
            write_csv(base/"paired.csv",comparisons,list(comparisons[0]))
            lines+=["| Training set | Regime | BERT gain over scratch, 95% interval (pp) |","|---|---|---:|"]
            for r in comparisons:
                lines.append(f"| {r['source']} | {names[r['regime']]} | {r['gain_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] |")
            lines+=["","The interval resamples whole test classes, keeping the three seeds and paired predictions together. "
                    "[Paired comparisons](bert-vision/paired.csv)",""]
    atomic_write(root/"bert-vision.md",lambda p:p.write_text("\n".join(lines)+"\n"))
    return lines
