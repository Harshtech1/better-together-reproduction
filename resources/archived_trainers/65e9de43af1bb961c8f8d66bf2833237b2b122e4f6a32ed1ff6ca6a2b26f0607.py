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
    lines+=["","The full-class CLIP sensitivity uses the previously selected Table 22 and 23 classifiers and the original "
            "checkpoint for each image encoder. ViT-B/16 uses inferred ImageNet training filenames. RN50 uses named examples "
            "from the same original partition and class where the requested examples were unavailable. "
            "External labels are used only for evaluation. ImageNet-A and ImageNet-R restrict predictions to the "
            "200 represented classes. The per-run files also give unrestricted 1,000-class accuracy. "
            "[ImageNetV2](https://github.com/modestyachts/ImageNetV2) · "
            "[ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch) · "
            "[ImageNet-A](https://github.com/hendrycks/natural-adv-examples) · [ImageNet-R](https://github.com/hendrycks/imagenet-r)",""]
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
    atomic_write(root/"imagenet-shifts.md",lambda p:p.write_text("\n".join(lines)+"\n"))
    return lines
