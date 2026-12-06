"""The alternate ImageNet Table 23 row and its effect on the ten-dataset average."""
import json
import statistics

from .common import file_hash
from .coverage import PUBLIC_VISION


def report_lines(root):
    from .clip_fewshot_report import completed
    from .imagenet_vit_replay import recover
    from .report import write_csv
    folder = root / "imagenet-vitb16"
    marker = folder / "inputs/summary.json"
    if not marker.is_file():
        return []
    source = json.loads(marker.read_text())
    checks = [source["anchors"][s] for s in ("2","3")]
    matched = sum(r["agreements"] for r in checks)
    high = sum(r["high_confidence"] for r in checks)
    unfiltered = sum(r["all_agreements"] for r in checks)
    evaluation = source["test_correspondence"]
    lines = ["## Table 23 on all 1,000 ImageNet classes using released ViT-B/16 embeddings", "",
             f"The public image release omits training filenames. A candidate filename order assigns the "
             f"{source['distinct_requested_images']:,} distinct requested support images using their official class and partition. "
             f"Two held-aside TARP sampling seeds agreed on {matched:,}/{high:,} high-confidence nearest-image tests and "
             f"{unfiltered:,}/16,000 with all named probes included. The high-confidence check requires cosine similarity above "
             "0.90 and a lead greater than 0.02 over the second-closest image. The first sampling seed informed that check. "
             "[All 24,000 named probes](imagenet-vitb16/inputs/anchors.csv)", "",
             f"Every one of the {evaluation['matched_labels']:,} secondary test labels matches the official numerical filename order. "
             f"Across the two evaluation releases, {evaluation['mutual_within_class']:,}/50,000 named images were mutual nearest "
             f"neighbors within class. The median cosine similarity was {evaluation['median_cosine']:.4f}. "
             "The training release starts from 256-pixel crops. Its embeddings and the local text features are unit-normalized. "
             "[Feature extraction code](https://huggingface.co/datasets/AbstractPhil/imagenet-clip-features/blob/3fe3838dda2c367f6f622c09c4746854ce83e2c5/preparer.py) · "
             "[Independent evaluation features](https://github.com/tjx321/TARP)", ""]
    means, initialization = [], []
    for profile in ("pilot","paper"):
        ready = sorted((folder / "table23" / profile).glob("*shot/summary.json"))
        native = completed(root,profile) if ready else {}
        for file in ready:
            cell = json.loads(file.read_text())
            if (cell["runs"]!=9 or cell["seeds"]!=[1,2,3] or cell["evidence"]["image"]!=file_hash(marker)
                    or cell["validation_candidates"]!=(9 if profile=="pilot" else 378)
                    or cell["evidence"]["text"]!=file_hash(folder/"text/summary.json")
                    or any(file_hash(file.parent/p)!=h for p,h in cell["files"].items())):
                raise ValueError("The ImageNet Table 23 cohort differs from its supporting evidence")
            k = cell["shots"]
            paired = recover(root, file.parent)
            prior = next(row for row in paired["comparisons"] if row["before_release"]=="test" and row["before_method"]=="text_prior")
            initialization.append((profile, k, prior, (file.parent/"paired").relative_to(root).as_posix()))
            group = [native["clip_vit_b16",k,d][0] for d in PUBLIC_VISION if ("clip_vit_b16",k,d) in native]
            for r in cell["comparison"]:
                method = r["method"]
                ten, published = None, None
                if len(group)==9:
                    ten = statistics.mean([r["local_pct"]]+[g["local_pct"][method] for g in group])
                    published = statistics.mean([r["paper_pct"]]+[g["paper_pct"][method] for g in group])
                means.append(dict(profile=profile,shots=k,method=method,imagenet=r["local_pct"],imagenet_paper=r["paper_pct"],
                                  second_release=r["second_test_pct"],ten_datasets=ten,paper_ten_datasets=published,
                                  runs=(file.parent/"per-run.csv").relative_to(root).as_posix()))
    if means:
        output = folder / "table23" / "all-ten.csv"
        write_csv(output,means,list(means[0]))
        lines += ["| Settings | Shots | Method | ImageNet local / paper | Second release | Ten-dataset local / paper |",
                  "|---|---:|---|---:|---:|---:|"]
        for r in sorted(means,key=lambda row:(row["profile"],row["shots"],row["method"])):
            macro = "Pending other dataset replays" if r["ten_datasets"] is None else f"{r['ten_datasets']:.2f} / {r['paper_ten_datasets']:.2f}"
            lines.append(f"| {r['profile']} | {r['shots']} | {r['method']} | [{r['imagenet']:.2f} / {r['imagenet_paper']:.2f}]({r['runs']}) "
                         f"| {r['second_release']:.2f} | {macro} |")
        lines += ["","This ten-dataset average combines unit-normalized ImageNet features with the original unnormalized "
                  "features on nine datasets. Each dataset has equal weight. "
                  "[Per-condition evidence and ten-dataset means](imagenet-vitb16/table23/all-ten.csv)",""]
        lines += ["The caption-only control scores each selected classifier’s initial weights before its first image or text update. "
                  "Intervals resample the same 1,000 ImageNet classes across all three trained seeds.", "",
                  "| Settings | Shots | Initial weights | Fitted text-initialized UML | Gain, pp [95%] |",
                  "|---|---:|---:|---:|---:|"]
        for profile, k, r, path in initialization:
            lines.append(f"| {profile} | {k} | {r['before_pct']:.2f}% | {r['after_pct']:.2f}% | "
                         f"[{r['gain_pp']:+.2f} [{r['lower_pp']:+.2f}, {r['upper_pp']:+.2f}]]({path}/comparison.csv) |")
        lines.append("")
    normal = folder / "oxford-normalization"
    if (normal / "summary.json").is_file():
        trial = json.loads((normal / "summary.json").read_text())
        if (trial["original_matching_fits"] != 9 or any(file_hash(normal/p)!=h for p,h in trial["files"].items())
                or trial["source_sha256"] != file_hash(root / "checks/clip-fewshot/pilot/clip_vit_b16/oxford_pets/1shot/summary.json")):
            raise ValueError("The native Oxford normalization control changed")
        lines += ["### Effect of unit-normalizing the native Oxford Pets embeddings", "",
                  "This one-shot Table 23 sensitivity test isolates the public archive’s unit-norm convention. "
                  "The three original seeds use the same images, captions, training updates and validation rule. "
                  "All nine raw-feature refits exactly reproduced their archived weights. Intervals resample test photographs.", "",
                  "| Method | Raw features | Unit-normalized | Change, pp [95%] | Paper |",
                  "|---|---:|---:|---:|---:|"]
        for r in trial["comparisons"]:
            lines.append(f"| {r['method']} | {r['raw_pct']:.2f}% | {r['unit_pct']:.2f}% | {r['gain_pp']:+.2f} "
                         f"[{r['lower_pp']:+.2f}, {r['upper_pp']:+.2f}] | {r['paper_pct']:.2f}% |")
        lines += ["", "[Paired comparisons](imagenet-vitb16/oxford-normalization/comparison.csv) · "
                  "[All eighteen fitted classifiers](imagenet-vitb16/oxford-normalization/per-run.csv)",""]
        if (normal / "audit/summary.json").is_file():
            audit = json.loads((normal / "audit/summary.json").read_text())
            if (audit["source_sha256"]!=file_hash(normal/"summary.json") or audit["breed_sha256"]!=file_hash(normal/"audit/per-class.csv")
                    or audit["ties_sha256"]!=file_hash(normal/"audit/near-ties.csv")
                    or audit["comparisons_sha256"]!=file_hash(normal/"audit/comparisons.csv")):
                raise ValueError("The independent native Oxford normalization audit changed")
            lines += [f"A separate double-precision replay matched {audit['float64_agreements']:,}/{audit['decisions']:,} "
                      f"predictions. {audit['changed_correctness']} near-tied prediction changed correctness. "
                      "[Double-precision gains and intervals](imagenet-vitb16/oxford-normalization/audit/comparisons.csv) · "
                      "[Near ties](imagenet-vitb16/oxford-normalization/audit/near-ties.csv) · "
                      "[Per-breed accuracy changes](imagenet-vitb16/oxford-normalization/audit/per-class.csv)",""]
        part = normal / "components"
        if (part / "summary.json").is_file():
            result = json.loads((part/"summary.json").read_text())
            if (result["source_sha256"] != file_hash(normal/"summary.json") or
                    result["identity"]["registration"] != file_hash(part/"design.json") or
                    any(file_hash(part/p)!=h for p,h in result["files"].items())):
                raise ValueError("The Oxford image and caption normalization results changed")
            accuracy = {(r["method"],r["normalization"]):r["test_pct"] for r in result["comparisons"]}
            lines += ["A follow-up varied image and caption normalization independently on the same Oxford Pets splits. "
                      "Each of the two intermediate settings adds six newly fitted heads across the two methods and three seeds.", "",
                      "| Method | Raw inputs | Unit images only | Unit captions only | Both unit |",
                      "|---|---:|---:|---:|---:|"]
            for arm,label in (("uml","Ordinary UML"),("uml_init","Text-initialized UML")):
                values = [accuracy[arm,m] for m in ("raw","image","caption","unit")]
                lines.append(f"| {label} | " + " | ".join(f"{pct:.2f}%" for pct in values)+" |")
            lines += ["",f"Changing image scale only during evaluation changed {result['test_scale_changes']:,} of "
                      f"{result['test_scale_decisions']:,} decisions across the frozen heads. "
                      "[Per-run outcomes](imagenet-vitb16/oxford-normalization/components/per-run.csv) · "
                      "[Paired effects and interactions](imagenet-vitb16/oxford-normalization/components/contrasts.csv)",""]
    return lines
