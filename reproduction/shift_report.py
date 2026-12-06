"""Report whole-domain transfer with the paper's DINO figures alongside the CLIP sensitivity."""
import csv
import json
from pathlib import Path

from .common import atomic_write, file_hash
from .report import write_csv


NAMES={"imagenet":"ImageNet","imagenetv2":"ImageNetV2","imagenet_sketch":"ImageNet-Sketch",
       "imagenet_a":"ImageNet-A","imagenet_r":"ImageNet-R"}
ENCODERS={"clip_rn50":"CLIP RN50","clip_vit_b16":"CLIP ViT-B/16"}


def report_lines(root):
    from .shift_budget_report import measure, report_lines as higher_shot_results
    base=root/"imagenet-shifts"
    if not base.exists():
        return []
    source=Path(__file__).with_name("shift_figure_reference.csv")
    if not source.exists():
        return []
    dest=base/"paper-figures.csv"
    atomic_write(dest,lambda p:p.write_bytes(source.read_bytes()))
    with source.open(newline="") as stream:
        refs={(int(r["shots"]),r["domain"],r["method"]):r for r in csv.DictReader(stream)}
    if len(refs)!=70:
        raise ValueError("The five robustness figures have seventy labeled bars")
    lines=["## ImageNet robustness under four distribution shifts","",
           "The published DINOv2 ViT-S/14 and OpenLLaMA-3B comparison trains on ImageNet. "
           "Figures 12–15 show image-only, UML and text-initialized UML at 1, 2, 4 and 8 shots. "
           "Figure 5 shows image-only and UML at 16 shots. Accuracy was digitized from the vector bars and axis ticks. "
           "All 45 printed relative gains agree to their displayed precision. "
           "[Published values by figure, domain and method](imagenet-shifts/paper-figures.csv) · "
           "[Paper](https://arxiv.org/abs/2510.08492v1)","",
           "| Domain | Figure 5 image only | Figure 5 UML | Gain in points | Printed relative gain |",
           "|---|---:|---:|---:|---:|"]
    for domain,name in NAMES.items():
        b=float(refs[16,domain,"unimodal"]["paper_pct_approx"])
        u=refs[16,domain,"uml"]
        a=float(u["paper_pct_approx"])
        lines.append(f"| {name} | {b:.1f}% | {a:.1f}% | {a-b:+.1f} | +{u['printed_relative_gain_pct']}% |")
    lines+=["","Figure 5 places the 16-shot source UML bar at 69.2%. Table 17 lists 68.70% for ordinary UML and "
            "69.44% for initialized UML on the same source benchmark. The figure values above follow its plotted bars and legend."]
    lines+=["","The full-class CLIP sensitivity uses the previously selected Table 22 and 23 classifiers and the original "
            "checkpoint for each image encoder. ViT-B/16 uses inferred ImageNet training filenames. RN50 uses named examples "
            "from the same original partition and class where the requested examples were unavailable. "
            "External labels are used only for evaluation. ImageNet-A and ImageNet-R restrict predictions to the "
            "200 represented classes. The per-run files also give unrestricted 1,000-class accuracy. "
            "[ImageNetV2](https://github.com/modestyachts/ImageNetV2) · "
            "[ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch) · "
            "[ImageNet-A](https://github.com/hendrycks/natural-adv-examples) · [ImageNet-R](https://github.com/hendrycks/imagenet-r)",""]
    mask=base/"target-labels/summary.json"
    if mask.is_file():
        checked=json.loads(mask.read_text())
        if checked["classes_sha256"]!=file_hash(mask.parent/"classes.csv"):
            raise ValueError("External label-map evidence changed")
        lines+=["The ordered indices for all 200 ImageNet-A and 200 ImageNet-R classes agree with the original dataset "
                "authors' evaluation scripts and the folders in each archive. [Ordered indices and image counts](imagenet-shifts/target-labels/classes.csv)",""]
    aggregate=[]
    for path in (base/"transfer").glob("*/*/*/*shot/summary.json"):
        meta=json.loads(path.read_text())
        domain,encoder,k,profile=(meta[key] for key in ("domain","encoder","shots","profile"))
        features=base/"features"/domain/encoder/"summary.json"
        if (meta["checkpoints"]!=9 or meta["identity"]["inputs"]!=json.loads(features.read_text())["files"]
                or any(file_hash(path.parent/n)!=h for n,h in meta["files"].items())):
            raise ValueError("Shift results differ from their verified inputs or predictions")
        for r in meta["comparison"]:
            ref=refs.get((k,domain,r["method"]),{})
            aggregate.append(dict(domain=domain,encoder=encoder,shots=k,profile=profile,images=meta["images"],**r,
                                  paper_dino_pct_approx=ref.get("paper_pct_approx",""),
                                  per_run=(path.parent/"per-run.csv").relative_to(root).as_posix()))
    if aggregate:
        aggregate.sort(key=lambda r:(r["profile"],r["encoder"],r["shots"],r["domain"],r["label_space"],r["method"]))
        write_csv(base/"comparison.csv",aggregate,list(aggregate[0]))
        lines+=["| Encoder | Settings | Shots | Domain | Images | Image only | UML | Text-initialized UML | UML gain, 95% interval |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|"]
        grouped={}
        for r in aggregate:
            if r["label_space"]=="domain":
                grouped.setdefault((r["encoder"],r["profile"],r["shots"],r["domain"]),{})[r["method"]]=r
        for (enc,profile,k,domain),methods in grouped.items():
            b,m,i=(methods[n] for n in ("unimodal","uml","uml_init"))
            lines.append(f"| {ENCODERS[enc]} | {'Fixed' if profile=='pilot' else 'Validation grid'} | {k} | "
                         f"[{NAMES[domain]}]({m['per_run']}) | {m['images']:,} | {b['mean_pct']:.2f}% | "
                         f"{m['mean_pct']:.2f}% | {i['mean_pct']:.2f}% | {m['gain_pp']:+.2f} "
                         f"[{m['low_pp']:+.2f}, {m['high_pp']:+.2f}] |")
        lines+=["","Each mean covers three paired training seeds. Intervals resample target classes together across seeds "
                "and retain their observed image counts. Per-image predictions use float64 scores and are checked against "
                "the trained PyTorch classifier. [All label spaces, training-seed ranges and macro gains](imagenet-shifts/comparison.csv)",""]
    priors=[]
    for path in sorted((base/"caption-prior").glob("*/*/summary.json")):
        meta=json.loads(path.read_text())
        if any(file_hash(path.parent/p)!=h for p,h in meta["files"].items()):
            raise ValueError("The frozen caption control changed")
        for r in meta["comparisons"]:
            if r["label_space"]=="domain" and r["shots"]==1:
                priors.append((r,(path.parent/"per-seed.csv").relative_to(root)))
    if priors:
        lines+=["### Accuracy before any caption-initialized training updates","",
                "The zero-update head uses the class means of all 30,000 original CuPL caption vectors. "
                "The comparison holds the external image features and eligible classes fixed.","",
                "| Encoder | Domain | Caption prior | One-shot fitted head | Changed decisions over three seeds |",
                "|---|---|---:|---:|---:|"]
        for r,link in priors:
            lines.append(f"| {ENCODERS[r['encoder']]} | {NAMES[r['domain']]} | {r['initial_pct']:.2f}% | {r['fitted_pct']:.2f}% | "
                         f"[{r['changed_across_seeds']:,}/{r['decisions']:,}]({link}) |")
        lines.append("")
    support=base/"dino/supplemental"
    if (support/"summary.json").is_file():
        inputs=json.loads((support/"summary.json").read_text())
        d=inputs["details"]
        lines+=["### DINOv2 with independent source photographs","",
                f"The Threshold0.7 and TopImages releases supplied {d['eligible']:,} eligible photographs after removing matched-frequency "
                f"candidates, published near-duplicate groups, blacklisted photos and identical file contents across the four targets. "
                f"Each of three seeds uses one training photo in every ImageNet class and a separate validation photo in {d['val_classes']} classes. "
                f"The union of training and validation across seeds contains {inputs['unique_images']:,} photographs. "
                "This uses the paper's DINOv2-S/14 backbone with a different source collection. Exact original support can be loaded by passing "
                "the local ILSVRC image directory to `shift-dino-support --source imagenet --imagenet-root`. "
                "[Source image manifest](imagenet-shifts/dino/supplemental/images.csv) · [Three training and validation rosters](imagenet-shifts/dino/supplemental/splits.json)",""]
        rows=[]
        for path in sorted((support/"transfer").glob("*/*/*shot/summary.json")):
            meta=json.loads(path.read_text())
            feature_file = base / "features" / meta["domain"] / "dinov2_small/summary.json"
            fit_root = support / "fits" / meta["profile"] / f"{meta['shots']}shot"
            if (meta["identity"]["features"] != file_hash(feature_file) or
                    any(file_hash(fit_root / arm / "summary.json") != sha for arm, sha in meta["identity"]["fits"].items()) or
                    any(file_hash(path.parent/p)!=h for p,h in meta["files"].items())):
                raise ValueError("The DINOv2 transfer cohort differs from its records")
            for r in meta["comparison"]:
                if r["label_space"]=="domain":
                    rows.append((meta,r,(path.parent/"per-run.csv").relative_to(root)))
        if rows:
            lines+=["| Domain | Method | Test images | Paper | GB10, by image | GB10, by class | GB10 minus paper | Seed range | Gain over image only |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
            numeric = []
            for m,r,link in rows:
                ref = refs[m["shots"], m["domain"], r["method"]]
                paper = float(ref["paper_pct_approx"])
                gap = r["mean_pct"] - paper
                folder = (root / link).parent
                macro = measure(folder)[r["method"]]["macro_pct"]
                class_link = (folder / "class-scores/per-class.csv").relative_to(root).as_posix()
                lines.append(f"| {NAMES[m['domain']]} | {r['method']} | {m['images']:,} | {paper:.1f}% | [{r['mean_pct']:.2f}%]({link}) "
                             f"| [{macro:.2f}%]({class_link}) | {gap:+.2f} | {r['seed_min_pct']:.2f}–{r['seed_max_pct']:.2f}% | {r['gain_pp']:+.2f} |")
                numeric.append(dict(domain=m["domain"], figure=ref["figure"], shots=m["shots"], profile=m["profile"], images=m["images"],
                                    paper_pct=paper, difference_from_paper_pp=gap, macro_pct=macro, **r, per_run=link.as_posix(), per_class=class_link))
            write_csv(support / "figure-comparison.csv", numeric, list(numeric[0]))
            lines += ["", "[Published bars, local scores and seed ranges](imagenet-shifts/dino/supplemental/figure-comparison.csv)", ""]
    lines += higher_shot_results(root, refs, NAMES)
    from .shift_common_test import report_lines as matched_budgets
    lines += matched_budgets(root, NAMES)
    checked = []
    for p in sorted((base / "features/imagenetv2").glob("*/checkpoint-audit/summary.json")):
        receipt = json.loads(p.read_text())
        if (receipt["reference_sha256"] != file_hash(p.parents[1] / "summary.json") or
                receipt["measurements_sha256"] != file_hash(p.parent / "per-image.csv")):
            raise ValueError("The archived image-coordinate replay disagrees with its feature source")
        link = (p.parent / "per-image.csv").relative_to(root).as_posix()
        checked.append(f"[{receipt['encoder']}]({link})")
    if checked:
        lines += ["The restart check re-encodes the same native ImageNetV2 images and compares every feature coordinate with "
                  "the original GPU run. It then restores the saved batches without model inference. "
                  + " · ".join(checked), ""]
    more=root/"imagenet-esc/initialization-trial/additional-domains"
    if (more/"summary.json").is_file():
        meta=json.loads((more/"summary.json").read_text())
        if (meta["design_sha256"]!=file_hash(more/"design.json")
                or any(file_hash(more/p)!=v for p,v in meta["files"].items())
                or any(meta["evidence"][d+"_decisions"]!=file_hash(more/d/"decisions.pt") for d in ("imagenet_a","imagenet_r"))):
            raise ValueError("The additional initialization endpoints differ from their recorded design or evidence")
        effects={(r["domain"],r["profile"],r["control"]):r for r in meta["comparisons"] if r["label_space"]=="esc27"}
        lines+=["### Transfer of the controlled initialization change","",
                "Two additional domains each contain four of the 27 ESC-matched ImageNet classes. "
                "The original 27-way heads retain all logits. Each method uses the same fifteen fold and seed combinations "
                "as the registered Sketch trial. The domain extension was specified after the Sketch outcome. "
                "The 95% intervals enumerate all 256 class-bootstrap samples and condition on the fitted classifiers.","",
                "| Domain | Settings | Images | Original UML | Text-initialized UML | Image + text | Macro gain, 95% interval | Image-weighted gain |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
        for domain in ("imagenet_a","imagenet_r"):
            for profile in ("fixed","validation_grid"):
                r=effects[domain,profile,"baseline"]
                pair=effects[domain,profile,"text_pair"]
                lines.append(f"| {NAMES[domain]} | {'Fixed' if profile=='fixed' else 'Validation grid'} | {r['images']} | "
                             f"{r['control_pct']:.2f}% | {r['treatment_pct']:.2f}% | {pair['control_pct']:.2f}% | "
                             f"{r['gain_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] | {r['micro_gain_pp']:+.2f} |")
        lines+=["","ImageNet-A places 99 of its 146 overlapping photographs in the insect class, where initialization lowered "
                "accuracy. ImageNet-R improves in all four classes at both settings. "
                "[Class-level scores](imagenet-esc/initialization-trial/additional-domains/per-class.csv) · "
                "[Per-run counts and checkpoints](imagenet-esc/initialization-trial/additional-domains/per-run.csv) · "
                "[Paired controls and four-class sensitivity](imagenet-esc/initialization-trial/additional-domains/comparison.csv)",""]
        if (more/"audit/summary.json").is_file():
            audit=json.loads((more/"audit/summary.json").read_text())
            if audit["source_sha256"]!=file_hash(more/"summary.json") or audit["matched_fp64"]!=audit["decisions"]:
                raise ValueError("Independent replay of the additional domains is incomplete")
            lines+=[f"An independent float64 replay matched {audit['decisions']:,} decisions across both settings and label spaces. "
                    "[Five-domain figure](imagenet-esc/initialization-trial/additional-domains/audit/five-domains.png) · "
                    "[Figure data](imagenet-esc/initialization-trial/additional-domains/audit/five-domains.csv)",""]
    atomic_write(root/"imagenet-shifts.md",lambda p:p.write_text("\n".join(lines)+"\n"))
    return lines
