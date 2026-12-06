"""Read the checked comparisons for MUStARD Figures 10, 11 and 40."""
import csv
import json
from pathlib import Path

from .common import file_hash


def completed(root):
    folder = root/"neuron-figures"
    path = folder/"summary.json"
    if not path.is_file():
        return None
    run = json.loads(path.read_text())
    if (run["archived_values"] != 83700 or run["curve_pairs"] != 899*3*4*2
            or [r["seed"] for r in run["sources"]] != [0,1,2]
            or run["reference_sha256"] != file_hash(Path(__file__).with_name("neuron_figure_reference.csv"))
            or run["protocol_sha256"] != file_hash(Path(__file__).with_name("neuron_control_protocol.json"))
            or any(file_hash(root/r["summary"]) != r["sha256"] for r in run["sources"])
            or any(file_hash(folder/k) != v for k,v in run["evidence_sha256"].items())):
        raise ValueError("The neuron comparison differs from its protocol or retained evidence")
    return run


def report_lines(root):
    run = completed(root)
    if not run:
        return []
    def rows(name):
        with (root/"neuron-figures"/name).open(newline="") as f:
            return list(csv.DictReader(f))
    endpoints = [r for r in rows("per-seed-split.csv") if r["split"]=="test"]
    checks = rows("within-label-control.csv")
    controls = {r["seed"]:r for r in checks if r["selection"]=="paper_ids"}
    ranked = [r for r in checks if r["selection"]=="validation_ranked"]
    align = {r["seed"]:r for r in rows("epoch-alignment.csv") if (r["split"],r["epoch_offset"],r["figure"])==("test","1","40")}
    lines = ["## MUStARD units shown in Figures 10, 11 and 40", "",
             "The published bars and curves identify ten units. The test split contains 138 paired clips. "
             "The release supplies 687 usable clips across training, validation and test. The paper leaves the evaluation split and seed unspecified. "
             "The per-epoch comparisons cover all three splits and their pooled clips, aligning the first plotted epoch with either initialization or the first trained epoch. "
             "The display uses the first trained epoch. Hidden-unit indices can change meaning when the initialization changes.", "",
             "| Seed | Initial → final mean absolute test correlation | Final signs matching the paper | Overlap with test top ten | Stronger absolute alignment on non-sarcastic clips | Figure 40 curve MAE | Within-label shuffled mean (95% range) |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for e in endpoints:
        seed = e["seed"]
        c = controls[seed]
        lines.append(f"| {seed} | {float(e['initial_mean_abs_r']):.3f} → {float(e['endpoint_mean_abs_r']):.3f} | "
                     f"{e['same_sign_as_paper']}/10 | {e['top10_overlap']}/10 | {e['non_sarcastic_larger']}/10 | "
                     f"{float(align[seed]['mean_absolute_r_error']):.3f} | {float(c['null_mean']):.3f} "
                     f"({float(c['null_lower']):.3f}, {float(c['null_upper']):.3f}) |")
    lines += ["",f"The published final mean absolute correlation across the ten units is {run['mean_abs_endpoint_paper']:.4f}. "
              "The reference retains 890 PDF vertices and interpolates nine interior points. The first non-sarcastic value for unit 90 is outside the drawn path. "
              "All 21 published bars agree with their independently calibrated curve endpoints within 0.0005. "
              "[Published reference](../../reproduction/neuron_figure_reference.csv) · [Figure 10 bars by seed](neuron-figures/figure10-bars.csv) · "
              "[All splits and initial maxima](neuron-figures/per-seed-split.csv) · [Both epoch alignments](neuron-figures/epoch-alignment.csv)", "",
              "Ranking each seed's own ten neurons on the independent validation set gives mean absolute held-out correlations of "
              + ", ".join(f"{float(r['observed']):.3f}" for r in ranked) + " for seeds 0, 1 and 2. "
              "The exploratory control permutes text among test clips with the same true label 2,000 times. The respective shuffled means are "
              + ", ".join(f"{float(r['null_mean']):.3f}" for r in ranked) + ". "
              "[Control protocol](../../reproduction/neuron_control_protocol.json) · [Individual controls](neuron-figures/within-label-control.csv) · "
              "[All shuffles](neuron-figures/shuffled-statistics.csv.gz) · [Per-epoch comparisons](neuron-figures/per-epoch.csv.gz) · "
              "[Raw activation manifests](neuron-figures/summary.json)", "",
              "![Published trajectories overlaid on the local seed zero test split](neuron-figures/published-and-heldout.png)", ""]
    return lines
