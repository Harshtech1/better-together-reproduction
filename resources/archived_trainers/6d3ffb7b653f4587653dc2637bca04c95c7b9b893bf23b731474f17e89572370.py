"""Validate Figure 32 seed results and display local and digitized accuracies."""
import csv
import json
import math
import os
import statistics
from pathlib import Path

from .common import atomic_write, file_hash
from .coverage import CLIP_SHOTS, LANGUAGE_ENCODERS


LABELS = {"image_only":"Image only", "openllama":"OpenLLaMA-3B", "bert":"BERT-Large",
          "roberta":"RoBERTa-Large", "gpt2":"GPT-2 Large"}


def completed(root, profile):
    cells = {}
    reference_file = Path(__file__).with_name("language_reference.csv")
    with reference_file.open(newline="") as stream:
        target = {(r["encoder"],int(r["shots"])):float(r["paper_plot_pct"]) for r in csv.DictReader(stream)}
    for encoder in LANGUAGE_ENCODERS:
        for shots in CLIP_SHOTS:
            folder = root / "language-encoders" / profile / encoder / f"{shots}shot"
            summary = folder / "summary.json"
            if not summary.is_file():
                continue
            run = json.loads(summary.read_text())
            p = run["protocol"]
            if ((p["encoder"],p["shots"],p["profile"],p["dataset"],p["seeds"]) != (encoder,shots,profile,"sun397",[1,2,3])
                    or p != json.loads((folder / "protocol.json").read_text())
                    or p["reference_sha256"] != file_hash(reference_file)
                    or p["base"]["image_sha256"] != json.loads((root / p["image_manifest"]).read_text())["sha256"]
                    or (p["text_manifest"] and p["text_manifest_sha256"] != file_hash(root / p["text_manifest"]))
                    or run["per_seed_sha256"] != file_hash(folder / "per-seed.csv")
                    or run["validation_sha256"] != file_hash(folder / "validation.csv")):
                raise ValueError(f"Invalid Figure 32 provenance at {folder}")
            with (folder / "per-seed.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            with (folder / "validation.csv").open(newline="") as f:
                candidates = list(csv.DictReader(f))
            expected_fits = 3 if profile == "pilot" else 3 * (24 if encoder == "image_only" else 240)
            winners = {r["candidate"] for r in candidates if r["selected"] == "True"}
            if (len(rows) != 3 or {int(r["seed"]) for r in rows} != {1,2,3}
                    or len(candidates) != run["fits"] or len(candidates) != expected_fits
                    or winners != {r["candidate"] for r in rows}
                    or sum(int(r["n_test"]) for r in rows) != run["predictions"]):
                raise ValueError(f"Incomplete Figure 32 grid or seed results at {folder}")
            values = [100 * int(r["correct"]) / int(r["n_test"]) for r in rows]
            for r, value in zip(rows, values):
                options = [c for c in candidates if c["seed"] == r["seed"]]
                chosen = max(options, key=lambda c: float(c["validation_pct"]))
                if (len(options) != expected_fits // 3 or len({c["candidate"] for c in options}) != len(options)
                        or any((c["encoder"],int(c["shots"])) != (encoder,shots) for c in options)
                        or chosen["candidate"] != r["candidate"] or chosen["selected"] != "True"
                        or not math.isclose(float(chosen["validation_pct"]), float(r["validation_pct"]), abs_tol=1e-9)
                        or not math.isclose(value, float(r["test_pct"]), abs_tol=1e-9)):
                    raise ValueError(f"Seed-level validation selection or test count disagrees at {folder}")
            if (not math.isclose(target[encoder,shots], run["paper_plot_pct"], abs_tol=1e-9)
                    or not math.isclose(run["local_pct"]-target[encoder,shots], run["gap_pp"],abs_tol=1e-9)
                    or not math.isclose(statistics.mean(values), run["local_pct"], abs_tol=1e-9)
                    or not math.isclose(statistics.stdev(values), run["sample_sd"], abs_tol=1e-9)):
                raise ValueError(f"Incorrect Figure 32 mean or standard deviation at {folder}")
            cells[encoder, shots] = dict(encoder=encoder, shots=shots, profile=profile, local_pct=run["local_pct"],
                                         sample_sd=run["sample_sd"], paper_plot_pct=run["paper_plot_pct"], gap_pp=run["gap_pp"],
                                         predictions=run["predictions"], per_seed=str((folder / "per-seed.csv").relative_to(root)))
    return cells


def plot(root, profile, cells):
    os.environ.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2, figsize=(10,4.6), sharey=True, layout="constrained")
    colors = ("#343a40","#187d68","#315da0","#b66618","#7f4f91")
    markers = ("o","s","^","D","v")
    for ax, (column, title) in zip(axes, (("local_pct","Local three-seed mean"),("paper_plot_pct","Paper Figure 32"))):
        for name, color, symbol in zip(LANGUAGE_ENCODERS, colors, markers):
            ax.plot(CLIP_SHOTS, [cells[name,s][column] for s in CLIP_SHOTS], color=color, marker=symbol,
                    label=LABELS[name], markersize=4, linewidth=1.6)
        ax.set(xlabel="Training images per class", xticks=CLIP_SHOTS, title=title)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Top-1 accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, frameon=False)
    path = root / "language-encoders" / f"figure32-{profile}.png"
    atomic_write(path, lambda p: fig.savefig(p, format="png", dpi=165))
    plt.close(fig)
    return path.relative_to(root)


def report_lines(root):
    from .report import write_csv
    lines = []
    for profile in ("pilot", "paper"):
        cells = completed(root, profile)
        if not cells:
            continue
        dataset = root / "language-encoders" / f"figure32-{profile}.csv"
        rows = list(cells.values())
        write_csv(dataset, rows, list(rows[0]))
        label = "fixed settings" if profile == "pilot" else "validation search"
        lines += [f"## SUN397 text encoders · {label}", "",
                  "Each entry gives local accuracy followed by the value read from Figure 32 of v1. All models use the same "
                  "frozen DINOv2-S/14 images and three official splits. The captioned classifiers use text initialization, "
                  "which matches the plotted OpenLLaMA series in Table 17. BERT and RoBERTa use the first token. GPT-2 and "
                  "OpenLLaMA average non-padding token embeddings. Each selected classifier has a held-out prediction replay.", "",
                  "| Training images per class | " + " | ".join(LABELS[n] for n in LANGUAGE_ENCODERS) + " |",
                  "|---:|" + "---:|" * len(LANGUAGE_ENCODERS)]
        for s in CLIP_SHOTS:
            values = []
            for n in LANGUAGE_ENCODERS:
                row = cells.get((n,s))
                values.append(f"{row['local_pct']:.2f}% / {row['paper_plot_pct']:.2f}%" if row else "—")
            lines.append(f"| {s} | " + " | ".join(values) + " |")
        if len(rows) == 25:
            lines += ["", f"![SUN397 accuracy by text encoder and training set size]({plot(root, profile, cells)})"]
        lines += ["", f"[Seed-level evidence and differences for every point]({dataset.relative_to(root)})", ""]
    return lines
