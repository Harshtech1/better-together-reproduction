"""Collect complete three-seed comparisons for SUN397 full-backbone scheduling."""
import csv
import json
import math
import statistics

from .common import file_hash


def completed(root):
    from .finetune_ratio import PAPER, RATIOS
    output = {}
    for method in PAPER:
        for ratio in RATIOS:
            folder = root / "finetune-ratio" / method / f"ratio-{ratio:g}"
            if not (folder / "summary.json").is_file():
                continue
            run = json.loads((folder / "summary.json").read_text())
            with (folder / "per-seed.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if ((run["method"],run["ratio"],run["seeds"])!=(method,ratio,[1,2,3]) or run["protocol"]["max_steps"]!=12800
                    or run["per_seed_sha256"]!=file_hash(folder / "per-seed.csv") or len(rows)!=3
                    or {int(r["seed"]) for r in rows}!={1,2,3} or run["paper_pct"]!=PAPER[method][RATIOS.index(ratio)]):
                raise ValueError(f"Invalid Table 28 source in {folder}")
            for row in rows:
                checkpoint = root / "finetune-ratio/candidates" / row["candidate"]
                test = json.loads((checkpoint / "test.json").read_text())
                fit = json.loads((checkpoint / "validation.json").read_text())
                if (any(str(v)!=row[k] for k,v in test.items()) or row["checkpoint_sha256"]!=fit["checkpoint_sha256"]
                        or row["trajectory_sha256"]!=file_hash(checkpoint / "validation-trajectory.csv")
                        or fit["selected"]["step"] != int(row["image_updates"]) + int(row["text_updates"])):
                    raise ValueError(f"Invalid Table 28 checkpoint binding at {checkpoint}")
            mean = statistics.mean(100*int(row["correct"])/int(row["n_test"]) for row in rows)
            if not math.isclose(mean,run["local_pct"],abs_tol=1e-9):
                raise ValueError(f"Table 28 accuracy differs at {folder}")
            output[method,ratio] = (run,folder)
    return output


def report_lines(root):
    if not (root / "finetune-ratio").is_dir():
        return []
    cells = completed(root)
    if not cells:
        return []
    lines = ["## Table 28 full vision fine-tuning on SUN397", "",
             "One optimizer step consumes one modality. The ratio counts text batches per image batch. "
             "Each run trains the DINOv2-S/14 image encoder and shared head with frozen OpenLLaMA captions. "
             "The pilot fixes the learning rate at 0.00005, uses class-averaged captions, and selects the training step on validation.", "",
             "| Method | Text per image batch | Local | Published | Difference in pp | Three seeds |",
             "|---|---:|---:|---:|---:|---|"]
    for (method,ratio),(value,path) in cells.items():
        label = "Text-initialized UML" if method=="uml_init" else "UML"
        lines.append(f"| {label} | {ratio:g} | {value['local_pct']:.2f}% | {value['paper_pct']:.2f}% | "
                     f"{value['local_pct']-value['paper_pct']:+.2f} | [Per-seed results]({(path/'per-seed.csv').relative_to(root)}) |")
    return lines+[""]
