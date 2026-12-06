"""Compare the two transfer directions in Figures 6 and 36 across the six shared conditions."""
import json
from pathlib import Path

import numpy as np

from .common import atomic_write, file_hash, run_lock, save_json
from .esc_dino_report import current_audit, rows
from .esc_pair_selection import nested_interval
from .report import write_csv


def plot(dest, settings, estimates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    rows = [r for r in settings if r["auxiliary"] == "other sensor"]
    labels = [f"ESC-{r['subset']}  ·  {r['shots']} shot" for r in rows] + ["Six-setting mean"]
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.14, right=.985, top=.83, bottom=.22, wspace=.08)
    for ax, target, title in zip(axes, ("audio", "image"), ("Audio target, add images", "Image target, add audio"), strict=True):
        measure = target + "_target_gain_pp"
        avg = next(r for r in estimates if r["auxiliary"] == "other sensor" and r["outcome"] == measure)
        local = np.array([r[measure] for r in rows] + [avg["mean_pp"]])
        published = [r["paper_" + measure] for r in rows] + [avg["paper_mean_pp"]]
        low = [r[target + "_low_pp"] for r in rows] + [avg["low_pp"]]
        high = [r[target + "_high_pp"] for r in rows] + [avg["high_pp"]]
        ax.axvline(0, color="#52606d", linewidth=1)
        ax.axhline(.5, color="#c6ccd1", linewidth=.85)
        ax.errorbar(local, y+.11, xerr=[local-low, high-local], fmt="o", color="#12676b", markersize=5,
                    elinewidth=1.6, capsize=3)
        ax.scatter(published, y-.15, marker="D", s=28, facecolor="white", edgecolor="#98430e", linewidth=1.5, zorder=3)
        ax.set_title(title, fontsize=12, loc="left", pad=9)
        ax.set_yticks(y, labels, fontsize=9)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.set_ylim(-.6, y[0]+.65)
        ax.grid(axis="x", color="#dfe3e6", zorder=0, linewidth=.7)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].margins(x=.08)
    fig.suptitle("Effect of adding the other modality during training", y=.98, fontsize=15, fontweight="bold")
    fig.supxlabel("Held-out accuracy change (percentage points)", y=.105, fontsize=10)
    handles = [Line2D([],[],marker="o",color="#12676b",label="GB10 with 95% class interval"),
               Line2D([],[],marker="D",linestyle="none",markerfacecolor="white",markeredgecolor="#98430e",label="Paper")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .012), ncol=2, frameon=False, fontsize=9)
    atomic_write(dest / "other-sensor.png", lambda p: fig.savefig(p, format="png", dpi=165))
    plt.close(fig)


def summarize(root, source, profile, cells, paper):
    keys = [(target, n, k) for target in ("audio", "image") for n in (19, 27) for k in (1, 2, 4)]
    if any(key not in cells or not current_audit(*cells[key]) for key in keys):
        return []
    dest = root / "imagenet-esc/unaligned-dino" / source / "direction" / profile
    with run_lock(dest):
        identity = dict(implementation=file_hash(Path(__file__)), paper=dict(figure6=file_hash(Path(__file__).with_name("audio_figure_reference.csv")),
                        figure36=file_hash(root / "imagenet-esc/figures/figure36-accuracy.csv")),
                        audits={cells[key][0].name: file_hash(cells[key][0] / "audit/summary.json") for key in keys})
        marker = dest / "summary.json"
        if marker.is_file():
            record = json.loads(marker.read_text())
            if record["identity"] == identity and all(file_hash(dest / p) == h for p, h in record["files"].items()):
                return record["estimates"]
        per_class, settings, estimates = [], [], []
        for auxiliary in ("other sensor", "text"):
            strata = {19: {}, 27: {}}
            for n in (19, 27):
                for k in (1, 2, 4):
                    gains, published, intervals = {}, {}, {}
                    for target, sensor in (("audio", "image"), ("image", "audio")):
                        folder, result = cells[target, n, k]
                        baseline = target + "_only"
                        arm = target + "_" + (sensor if auxiliary == "other sensor" else "text")
                        values = rows(folder / "per-class.csv")
                        gains[target] = {int(r["imagenet_label"]): float(r[arm])-float(r[baseline]) for r in values}
                        published[target] = paper[target, n, k, arm] - paper[target, n, k, baseline]
                        effect = next(x for x in result["effects"] if x["arm"] == arm)
                        reported = effect["gain_pp"]
                        intervals[target+"_low_pp"] = effect["low_pp"]
                        intervals[target+"_high_pp"] = effect["high_pp"]
                        if len(gains[target]) != n or not np.isclose(np.mean(list(gains[target].values())), reported, atol=1e-9):
                            raise ValueError("Class gains disagree with the audited single-target experiment")
                    if gains["audio"].keys() != gains["image"].keys():
                        raise ValueError("The two transfer directions must have identical class IDs")
                    for c, audio in gains["audio"].items():
                        image = gains["image"][c]
                        values = [audio, image, image-audio]
                        strata[n].setdefault(c, []).append(values)
                        per_class.append(dict(auxiliary=auxiliary, subset=n, shots=k, imagenet_label=c,
                                              audio_target_gain_pp=audio, image_target_gain_pp=image, difference_pp=image-audio))
                    audio, image = (float(np.mean(list(gains[t].values()))) for t in ("audio", "image"))
                    settings.append(dict(auxiliary=auxiliary, subset=n, shots=k, audio_target_gain_pp=audio, image_target_gain_pp=image,
                                         difference_pp=image-audio, paper_audio_target_gain_pp=published["audio"],
                                         paper_image_target_gain_pp=published["image"], paper_difference_pp=published["image"]-published["audio"],
                                         **intervals))
            if any(len(s) != n or any(len(v) != 3 for v in s.values()) for n, s in strata.items()):
                raise ValueError("The six directional comparisons must include all three shot counts for every class")
            selected = [r for r in settings if r["auxiliary"] == auxiliary]
            for i, outcome in enumerate(("audio_target_gain_pp", "image_target_gain_pp", "difference_pp")):
                small, large = ({c: float(np.mean(v, axis=0)[i]) for c, v in strata[n].items()} for n in (19, 27))
                lo, hi = nested_interval(small, large)
                estimates.append(dict(auxiliary=auxiliary, outcome=outcome, settings=len(selected),
                                      mean_pp=float(np.mean([r[outcome] for r in selected])), low_pp=lo, high_pp=hi,
                                      positive_settings=sum(r[outcome] > 0 for r in selected),
                                      paper_mean_pp=float(np.mean([r["paper_"+outcome] for r in selected])),
                                      paper_positive_settings=sum(r["paper_"+outcome] > 0 for r in selected)))
        files = {}
        for name, records in (("per-class.csv", per_class), ("per-setting.csv", settings), ("comparison.csv", estimates)):
            write_csv(dest / name, records, list(records[0]))
            files[name] = file_hash(dest / name)
        plot(dest, settings, estimates)
        files["other-sensor.png"] = file_hash(dest / "other-sensor.png")
        save_json(marker, dict(identity=identity, estimates=estimates, files=files, bootstrap_draws=20000, bootstrap_seed=251008492))
        return estimates


def report_lines(root, source, profile, cells, reference):
    estimates = summarize(root, source, profile, cells, reference)
    if not estimates:
        return []
    dest = f"imagenet-esc/unaligned-dino/{source}/direction/{profile}"
    lines = ["**Transfer direction across all six settings**", "",
             "Each estimate averages the target’s accuracy change across one, two and four shots on both class sets. "
             "The difference subtracts the audio-target gain from the image-target gain within the same semantic class. "
             "Intervals resample the 19 shared classes and eight additional classes, keeping shot counts and target modalities together. "
             "The image and audio tasks have separate held-out examples and different baseline accuracies.", "",
             "| Added modality | Outcome | Paper mean gain (pp) | GB10 mean gain (95% interval, pp) | GB10 positive settings |",
             "|---|---|---:|---:|---:|"]
    labels = dict(audio_target_gain_pp="Audio target", image_target_gain_pp="Image target", difference_pp="Image gain minus audio gain")
    for r in estimates:
        lines.append(f"| {r['auxiliary']} | {labels[r['outcome']]} | {r['paper_mean_pp']:+.2f} | "
                     f"{r['mean_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] | {r['positive_settings']}/6 |")
    return lines + ["", f"[Figure of cross-modal gains]({dest}/other-sensor.png) · "
                    f"[Each paired setting]({dest}/per-setting.csv) · [Changes for each semantic class]({dest}/per-class.csv)", ""]
