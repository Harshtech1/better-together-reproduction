"""Compare the paired effect of unpaired text in the two published acoustic setups."""
import csv
import json
import math
import statistics
from pathlib import Path

from .common import file_hash
from .audio_table import PUBLISHED, SHOTS


def figure6_cells(root, profile):
    result = {}
    for path in (root/"checks/figure6"/profile).glob("esc-*/summary.json"):
        run = json.loads(path.read_text())
        n,s = run["subset"],run["shots"]
        source = root/"audio-unaligned"/f"esc-{n}-{s}shot-{profile}-0_1_2"
        if (n not in PUBLISHED or s not in SHOTS or run["profile"]!=profile or run["checkpoints"]!=45
                or run["candidates"]!=(45 if profile=="pilot" else 7560) or run["predictions"]!=3*480*n or run["unique_recordings"]!=40*n
                or file_hash(source/"summary.json")!=run["source_sha256"] or file_hash(source/"per-fold-seed.csv")!=run["folds_sha256"]
                or file_hash(Path(__file__).with_name("audio_figure_reference.csv"))!=run["reference_sha256"]
                or any(file_hash(path.parent/k)!=v for k,v in run["evidence_sha256"].items())):
            raise ValueError(f"Figure 6 original or replayed evidence differs at {path}")
        result[n,s] = (run,path.parent)
    return result


def audio_contrasts(root, profile):
    from .audio_prototype_report import completed
    from .audio_prototypes import bootstrap_classes
    result = []
    for (n,s), (run,folder) in sorted(figure6_cells(root,profile).items()):
        ref = run["published"]
        for method in ("uml","uml_init"):
            gain = run["gains"][method]
            result.append(dict(setup="Figure 6",subset=n,shots=s,method=method,profile=profile,
                               local_base=run["mean_test_pct"]["unimodal"],local_aux=run["mean_test_pct"][method],
                               local_gain_pp=gain["change_pp"],low=gain["class_bootstrap_95_pp"][0],high=gain["class_bootstrap_95_pp"][1],
                               paper_base=float(ref["audio_only_pct"]),paper_aux=float(ref["audio_text_pct"]),
                               paper_gain_relative_pct=float(ref["text_gain_relative_pct"]),local_gain_relative_pct=gain["relative_pct"],
                               predictions=(folder/"predictions.csv.gz").relative_to(root).as_posix()))
    for (n,s),run in sorted(completed(root,profile).items()):
        folder = root/"audio-prototypes"/profile/f"esc-{n}-{s}shot"
        with (folder/"per-class.csv").open(newline="") as stream:
            classes = list(csv.DictReader(stream))
        gains = [float(r["audio_text"])-float(r["audio_only"]) for r in classes]
        mean = run["mean_test_pct"]
        delta = statistics.mean(gains)
        if len(gains)!=n or not math.isclose(delta,mean["audio_text"]-mean["audio_only"],abs_tol=1e-9):
            raise ValueError(f"Table 25 class and overall gains disagree at {folder}")
        lo,hi = bootstrap_classes(gains)
        j = SHOTS.index(s)
        base,text = PUBLISHED[n]["audio_only"][j],PUBLISHED[n]["audio_text"][j]
        result.append(dict(setup="Table 25",subset=n,shots=s,method="audio_text",profile=profile,
                           local_base=mean["audio_only"],local_aux=mean["audio_text"],local_gain_pp=delta,low=lo,high=hi,
                           paper_base=base,paper_aux=text,paper_gain_relative_pct=100*(text/base-1),
                           local_gain_relative_pct=100*(mean["audio_text"]/mean["audio_only"]-1),
                           predictions=(folder/"predictions.csv.gz").relative_to(root).as_posix()))
    return result


def report_lines(root):
    from .report import write_csv
    all_rows = audio_contrasts(root,"pilot") + audio_contrasts(root,"paper")
    if not all_rows:
        return []
    output = root/"tables/audio-paired-comparison.csv"
    write_csv(output,all_rows,list(all_rows[0]))
    # Show the validation grid for a cell when ready. The CSV retains both selections.
    display = {(r["setup"],r["subset"],r["shots"],r["method"]):r for r in all_rows}
    lines = ["## Paired changes from adding text in the two ESC audio experiments", "",
             "Figure 6 uses unaligned OpenLLaMA descriptions and audio features. The plotted bar does not identify the head initialization, "
             "so both local UML initializations are shown. Figure 6 absolute scores were read from the vector bars at 0.01-point precision "
             "and checked against all twelve printed relative gains. Table 25 uses aligned AudioCLIP text features and reports absolute scores. "
             "Each local interval resamples sound classes and keeps the repeated predictions on each recording together. "
             "Cells show the validation-selected comparison when available. [All settings and recording-level evidence](tables/audio-paired-comparison.csv)", "",
             "| Source | Classes | Shots | Local method and settings | Paper, audio only → with text | Local, audio only → with text | Local gain in pp (95% interval) |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for key in sorted(display):
        r = display[key]
        method = "Text-initialized UML" if r["method"]=="uml_init" else "UML"
        lines.append(f"| {r['setup']} | {r['subset']} | {r['shots']} | {method}, {r['profile']} | {r['paper_base']:.2f} → {r['paper_aux']:.2f} "
                     f"| {r['local_base']:.2f} → {r['local_aux']:.2f} | {r['local_gain_pp']:+.2f} ({r['low']:+.2f}, {r['high']:+.2f}) |")
    capacity = root/"audio-capacity/esc-27-1shot/summary.json"
    if capacity.is_file():
        control = json.loads(capacity.read_text())
        if (control["matched_initializations"]!=15 or control["controls"]!=15 or control["unique_recordings"]!=1080
                or control["observations"]!=12960 or control["source_sha256"]!=file_hash(root/"checks/figure6/pilot/esc-27-1shot/summary.json")
                or control["protocol_sha256"]!=file_hash(Path(__file__).with_name("audio_capacity_trial.json"))
                or any(file_hash(capacity.parent/f)!=digest for f,digest in control["evidence_sha256"].items())):
            raise ValueError("The Figure 6 capacity diagnostic has different inputs or prediction evidence")
        means = control["mean_test_pct"]
        gain = control["uml_contrasts"]["capacity_control"]
        low,high = gain["class_bootstrap_95_pp"]
        lines += ["", "### Matching acoustic model capacity on one-shot ESC-27", "",
                  f"The ordinary audio-only classifier scored {means['unimodal']:.2f}%. An audio-only model with the same trainable "
                  f"projection, head, initial tensors and acoustic batches as random-initialized UML scored {means['capacity_control']:.2f}%. "
                  f"Adding unpaired OpenLLaMA text to that matched architecture gave {means['uml']:.2f}%, a paired change of "
                  f"{gain['change_pp']:+.2f} points (95% class interval {low:+.2f} to {high:+.2f}). The diagnostic was specified "
                  "after the original pilot comparison. [Diagnostic protocol](../../reproduction/audio_capacity_trial.json) · "
                  "[Fold and seed controls](audio-capacity/esc-27-1shot/per-fold-seed.csv) · "
                  "[Recording-level predictions](audio-capacity/esc-27-1shot/predictions.csv.gz)"]
    return lines+[""]
