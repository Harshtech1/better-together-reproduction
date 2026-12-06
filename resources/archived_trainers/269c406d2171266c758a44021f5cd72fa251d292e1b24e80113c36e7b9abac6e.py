"""Paper and local accuracies for the DINOv2 ImageNet-ESC audio and image experiments."""
import csv
import json

from .common import atomic_write, file_hash


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def completed(root, source, profile):
    base = root / "imagenet-esc/unaligned-dino" / source
    found = {}
    for marker in (base / profile).glob("*/summary.json"):
        result = json.loads(marker.read_text())
        spec = result["identity"]
        if (result["total_runs"] != 75 or spec["image_manifest"] != file_hash(base / "inputs/summary.json")
                or spec["profile"] != profile or len(result["effects"]) != 5
                or any(file_hash(marker.parent / p) != h for p, h in result["files"].items())):
            raise ValueError(f"The DINOv2 ESC records disagree at {marker}")
        found[spec["target"], spec["subset"], spec["shots"]] = marker.parent, result
    return found


def paper_rows(root):
    from .audio_figure_audit import REFERENCE
    reference = {}
    for row in rows(REFERENCE):
        for arm in ("audio_only", "audio_image", "audio_text"):
            reference["audio", int(row["subset"]), int(row["shots"]), arm] = float(row[arm+"_pct"])
    folder = root / "imagenet-esc/figures"
    source = json.loads((folder / "source.json").read_text())
    csv_file = folder / "figure36-accuracy.csv"
    if source["figure36_accuracy_sha256"] != file_hash(csv_file):
        raise ValueError("Figure 36 numeric references differ from the original vector bars")
    for row in rows(csv_file):
        reference["image", int(row["subset"]), int(row["shots"]), row["arm"]] = float(row["paper_pct_approx"])
    if len(reference) != 36:
        raise ValueError("Expected eighteen bars in each unaligned ImageNet-ESC figure")
    return reference


def report_lines(root):
    figures = root / "imagenet-esc/figures/figure36-accuracy.csv"
    if not figures.is_file():
        return []
    from .report import write_csv
    reference = paper_rows(root)
    lines = ["## Image and audio classification in Figures 6 and 36", "",
             "The paper uses DINOv2-S/14 photos, AudioCLIP ES-ResNeXt recordings and OpenLLaMA-3B descriptions. "
             "The reference accuracies come from the bars and axis ticks in the v1 PDF. Their ratios reproduce the displayed "
             "relative gains. [Figure 6 values](../../reproduction/audio_figure_reference.csv) · "
             "[Figure 36 values and axis scales](imagenet-esc/figures/figure36-accuracy.csv)", ""]
    dest = root / "imagenet-esc/unaligned-dino"
    joined = []
    for source in ("supplemental", "imagenet"):
        inputs = dest / source / "inputs"
        if not (inputs / "summary.json").is_file():
            continue
        if source == "supplemental":
            splits = json.loads((inputs / "splits.json").read_text())
            bank = {r["id"]: r for r in rows(inputs / "images.csv")}
            lines += ["### Independent ImageNetV2 photo reconstruction", "",
                      "The acoustic target uses the original 40 recordings per class. One official fold supplies training and "
                      "validation, and the remaining four supply test recordings. The image target uses matched-frequency ImageNetV2 photos. Primary accuracies average "
                      "classes equally across five folds and three optimizer seeds. The intervals resample target classes. "
                      "The separate source splits use Threshold0.7 and TopImages first. The table counts any matched-frequency "
                      "photos required to fill a class in the 27-class experiment. Each reserved photo remains outside the test "
                      "set for every fold at that shot count. [Photo IDs, classes and hashes](imagenet-esc/unaligned-dino/supplemental/inputs/images.csv) · "
                      "[Every source split](imagenet-esc/unaligned-dino/supplemental/inputs/splits.json)", "",
                      "| Shots | Matched photos in training | Matched photos in validation | Matched photos held out |",
                      "|---:|---:|---:|---:|"]
            for shots in (1, 2, 4):
                counts = {tuple(sum(bank[i]["source"] == "matched" for i in splits[f"{shots}/{fold}"][p])
                                for p in ("train", "val", "test")) for fold in range(1, 6)}
                if len(counts) != 1:
                    raise ValueError("The number of reserved matched photos must agree across folds")
                train, val, test = counts.pop()
                lines.append(f"| {shots} | {train} | {val} | {test} |")
            lines.append("")
        else:
            lines += ["### Original ImageNet photographs", "",
                      "Training, validation and test use the exact named ILSVRC images in the authors’ released splits.", ""]
        for profile, title in (("pilot", "Fixed settings"), ("paper", "Validation search")):
            cells = completed(root, source, profile)
            if not cells:
                continue
            lines += [f"**{title}**", "", "The primary UML column uses random initialization. The last column initializes "
                      "from the auxiliary class means and keeps the same data. Each of the paper’s auxiliary bars gives a single result.", "",
                      "| Target | Classes | Shots | Added modality | Held-out items | Paper target → UML | GB10 target → UML | "
                      "Gain in points (95% class interval) | Auxiliary-initialized UML |", "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
            for (target, n, k), (folder, record) in sorted(cells.items()):
                effects = {r["arm"]: r for r in record["effects"]}
                base = target + "_only"
                for auxiliary in (("image" if target == "audio" else "audio"), "text"):
                    arm = target + "_" + auxiliary
                    row = effects[arm]
                    published, treatment = reference[target, n, k, base], reference[target, n, k, arm]
                    relative = (folder / "per-run.csv").relative_to(root)
                    lines.append(f"| {target} | {n} | {k} | {auxiliary} | {record['held_out_items']:,} | {published:.2f}% → {treatment:.2f}% "
                                 f"| {effects[base]['macro_pct']:.2f}% → {row['macro_pct']:.2f}% | "
                                 f"[{row['gain_pp']:+.2f} ({row['low_pp']:+.2f}, {row['high_pp']:+.2f})]({relative}) | {effects[arm+'_init']['macro_pct']:.2f}% |")
                    joined.append(dict(source=source, profile=profile, target=target, subset=n, shots=k, auxiliary=auxiliary,
                                       unique_items=record["held_out_items"], paper_target_pct=published, paper_uml_pct=treatment,
                                       local_target_pct=effects[base]["macro_pct"], local_uml_pct=row["macro_pct"],
                                       local_uml_item_weighted_pct=row["item_weighted_pct"], gain_pp=row["gain_pp"],
                                       low_pp=row["low_pp"], high_pp=row["high_pp"], initialized_pct=effects[arm+"_init"]["macro_pct"],
                                       per_run=str(relative), decisions=str((folder / "predictions.csv.gz").relative_to(root))))
            lines.append("")
    if joined:
        write_csv(dest / "comparison.csv", joined, list(joined[0]))
        lines += ["[All paper comparisons and per-item decision files](imagenet-esc/unaligned-dino/comparison.csv)", ""]
    atomic_write(root / "esc-dino.md", lambda p: p.write_text("\n".join(lines)))
    return lines
