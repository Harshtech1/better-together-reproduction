"""Absolute audio-target accuracies in v1 Table 25 and corresponding local evidence."""
import json
import statistics

from .common import file_hash


SHOTS = (1, 2, 4)
METHODS = ("audio_only", "audio_text")
PUBLISHED = {
    19: {"audio_only": (28.78,39.85,52.22), "audio_image": (34.59,44.13,50.00),
         "audio_text": (35.47,52.19,52.90), "audio_image_text": (44.46,51.48,56.57)},
    27: {"audio_only": (25.65,35.99,44.79), "audio_image": (37.15,42.86,51.15),
         "audio_text": (41.97,47.02,53.85), "audio_image_text": (44.68,48.03,54.16)},
}


def completed(root, profile):
    cells = {}
    for subset in PUBLISHED:
        for shots in SHOTS:
            directory = root / "checks/audio" / profile / f"esc-{subset}-{shots}shot"
            summary = directory / "summary.json"
            if not summary.is_file():
                continue
            source = root / "audio" / f"esc-{subset}-{shots}shot-{profile}-0_1_2"
            check = json.loads(summary.read_text())
            if ((check["subset"],check["shots"],check["profile"]) != (subset,shots,profile)
                    or check["source_sha256"] != file_hash(source / "summary.json")
                    or check["seed_sha256"] != file_hash(source / "per-fold-seed.csv")
                    or check["replay_sha256"] != file_hash(directory / "per-checkpoint.csv")
                    or check["grid_sha256"] != file_hash(directory / "validation.csv")
                    or check["checkpoints"] != 30 or check["predictions"] != 30*32*subset
                    or check["candidates"] != (30 if profile == "pilot" else 360)):
                raise ValueError(f"Table 25 replay identity differs in {directory}")
            run = json.loads((source / "summary.json").read_text())
            for arm in METHODS:
                local = statistics.mean(r[arm] for r in run["five_fold_means"])
                paper = PUBLISHED[subset][arm][SHOTS.index(shots)]
                cells[subset,shots,arm] = dict(subset=subset, shots=shots, method=arm, local_pct=local,
                                               paper_pct=paper, gap_pp=local-paper, profile=profile,
                                               folds=5, seeds=3, predictions=check["predictions"]//2,
                                               replay=str((directory / "per-checkpoint.csv").relative_to(root)))
    return cells


def report_lines(root):
    from .report import write_csv
    lines = []
    for profile in ("pilot","paper"):
        cells = completed(root, profile)
        if not cells:
            continue
        name = "tables/table25-audio-" + profile + ".csv"
        rows = list(cells.values())
        write_csv(root / name, rows, list(rows[0]))
        label = "fixed settings" if profile == "pilot" else "validation search"
        lines += [f"## Table 25 audio classification · {label}", "",
                  "Each recording is scored by filename on the four folds outside the training fold. The five test sets "
                  "overlap. Each reported mean weights the five folds equally within each of three training seeds. "
                  "The audio-only and audio-plus-text rows also match the relative gains in Figure 38. The other two "
                  "Table 25 rows use ImageNet photographs.", "",
                  "| ESC classes | Audio shots | Audio only, local / paper | Audio + text, local / paper | Local / paper gain in pp |",
                  "|---:|---:|---:|---:|---:|"]
        for subset, shots, arm in cells:
            if arm != "audio_only":
                continue
            base, text = cells[subset,shots,arm], cells[subset,shots,"audio_text"]
            lines.append(f"| {subset} | {shots} | {base['local_pct']:.2f}% / {base['paper_pct']:.2f}% | "
                         f"{text['local_pct']:.2f}% / {text['paper_pct']:.2f}% | "
                         f"{text['local_pct']-base['local_pct']:+.2f} / {text['paper_pct']-base['paper_pct']:+.2f} |")
        lines += ["", f"[Absolute accuracies and fold-level replays]({name})", ""]
    return lines
