"""ImageNet-ESC results with feature provenance and matched three-modality comparisons."""
import json

from .common import file_hash


def completed(root,profile):
    top = root/"imagenet-esc"
    results = {}
    for path in (top/"checks"/profile).glob("*/summary.json"):
        row = json.loads(path.read_text())
        source = top/"three-modal"/profile/path.parent.name/"summary.json"
        original = json.loads(source.read_text())
        if (row["selected_heads"]!=60 or row["validation_candidates"]!=(60 if profile=="pilot" else 720)
                or row["source_sha256"]!=file_hash(source) or row["profile"]!=profile
                or any(file_hash(path.parent/p)!=h for p,h in row["files"].items())):
            raise ValueError("ImageNet-ESC checkpoint evidence changed")
        results[row["target"],row["subset"],row["shots"]] = row,original,path.parent
    return results


def report_lines(root):
    base = root/"imagenet-esc"
    if not (base/"inputs/summary.json").is_file():
        return []
    source = json.loads((base/"inputs/summary.json").read_text())
    lines = ["", "## ImageNet-ESC image features and cross-modal transfer", "",
             f"Two RN50 feature releases matched all {source['matched_test_rows']:,} official ImageNet evaluation filenames. "
             f"The lowest matched cosine was {source['minimum_cosine']:.5f}. The EZPC class-name head classified "
             f"{source['full_test_correct']:,}/{source['full_test_total']:,} images correctly. Its labels matched just "
             f"{source['release_label_check']['train']['correct']}/4,096 sampled training features in the same check. "
             f"The training experiments use {source['support_source_images']:,} labeled ImageNet photographs from TARP. "
             f"All {source['repeated_support_top1']}/{source['repeated_support_pairs']} duplicate support checks matched by nearest image within the source class. "
             "[Release hashes and diagnostics](imagenet-esc/inputs/summary.json) · [Filename correspondence](imagenet-esc/inputs/test-matches.csv)", ""]
    transfer = base/"audio-to-image/summary.json"
    if transfer.is_file():
        measured = json.loads(transfer.read_text())
        if (measured["input_manifest_sha256"]==file_hash(base/"inputs/summary.json") and
                all(file_hash(transfer.parent/p)==h for p,h in measured["evidence_sha256"].items())):
            lines += ["The classifiers below learned from audio or audio and text. Audio validation selected their checkpoints. "
                      "They saw zero target images during training. Each row averages five audio folds and three training seeds on the same held-out photographs.", "",
                      "| ESC classes | Audio shots | Audio-trained head | Audio + text head | Class names alone |",
                      "|---:|---:|---:|---:|---:|"]
            for r in measured["comparison"]:
                lines.append(f"| {r['subset']} | {r['audio_shots']} | {r['audio_only']:.2f}% | {r['audio_text']:.2f}% | {r['class_name']:.2f}% |")
            lines += ["",f"The independent image release agreed on {measured['second_release_agreement']:,}/{measured['trained_head_decisions']:,} "
                      "decisions from the trained heads. [Every fold and checkpoint](imagenet-esc/audio-to-image/per-run.csv) · "
                      "[Per-image decisions](imagenet-esc/audio-to-image/predictions.csv.gz)", ""]
    lines += ["### Tables 25 and 26 using alternate ImageNet support", "",
              f"The public support cache contains {source['covered_support_occurrences']}/{source['benchmark_support_occurrences']} requested "
              "image occurrences across the official 1-, 2- and 4-shot splits. Each missing example is replaced within its original "
              "class and train or validation partition. Ten published augmented views are averaged per cached image. "
              "The image test uses all 950 or 1,350 official photographs. The audio test retains the original five folds. "
              "[Exact support overlap](imagenet-esc/inputs/official-support-overlap.csv)", "",
              "| Profile | Target | Classes | Shots | Target only | + other sensor | + text | All three | Paper all three | All three vs + text, pp [95%] |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    count = 0
    for profile in ("pilot","paper"):
        for (target,n,k),(audit,source,folder) in sorted(completed(root,profile).items()):
            arms = source["comparison"]
            contrast = next(r for r in audit["paired"] if r["before"]==target+"_text")
            link = (folder/"paired.csv").relative_to(root).as_posix()
            label = "Fixed" if profile=="pilot" else "Grid"
            lines.append(f"| {label} | {target} | {n} | {k} | "+" | ".join(f"{r['local_pct']:.2f}%" for r in arms)+
                         f" | {arms[-1]['paper_pct']:.2f}% | [{contrast['gain_pp']:+.2f} "
                         f"[{contrast['lower_pp']:+.2f}, {contrast['upper_pp']:+.2f}]]({link}) |")
            count += 1
    if not count:
        lines.append("| Awaiting the first complete 60-checkpoint replay | | | | | | | | | |")
    lines += ["", "Intervals resample classes after averaging the repeated evaluations within each class. "
              "The checkpoint replay includes a fixed target-support prototype control. [Fold-level evidence](imagenet-esc/checks) · "
              "[Published comparisons](https://arxiv.org/pdf/2510.08492v1#page=55)", ""]
    return lines
