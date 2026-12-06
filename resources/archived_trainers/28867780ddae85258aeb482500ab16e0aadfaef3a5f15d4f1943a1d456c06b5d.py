"""Compare the two transfer directions in Figures 6 and 36 across the six shared conditions."""
import json
from pathlib import Path

import numpy as np

from .common import file_hash, run_lock, save_json
from .esc_dino_report import current_audit, rows
from .esc_pair_selection import nested_interval
from .report import write_csv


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
                    gains, published = {}, {}
                    for target, sensor in (("audio", "image"), ("image", "audio")):
                        folder, result = cells[target, n, k]
                        baseline = target + "_only"
                        arm = target + "_" + (sensor if auxiliary == "other sensor" else "text")
                        values = rows(folder / "per-class.csv")
                        gains[target] = {int(r["imagenet_label"]): float(r[arm])-float(r[baseline]) for r in values}
                        published[target] = paper[target, n, k, arm] - paper[target, n, k, baseline]
                        reported = next(x["gain_pp"] for x in result["effects"] if x["arm"] == arm)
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
                                         paper_image_target_gain_pp=published["image"], paper_difference_pp=published["image"]-published["audio"]))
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
    return lines + ["", f"[Each paired setting]({dest}/per-setting.csv) · [Changes for each semantic class]({dest}/per-class.csv)", ""]
