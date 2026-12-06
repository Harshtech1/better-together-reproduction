"""ImageNet-ESC results with feature provenance and matched three-modality comparisons."""
import csv
import json
import os
from pathlib import Path

from .common import atomic_write, file_hash, fingerprint, save_json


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


def paired_plot(root, profile, cells):
    if len(cells)!=12:
        return
    dest = root/"imagenet-esc"/"three-modal"/profile
    data = []
    for (target,n,k),(check,source,folder) in sorted(cells.items()):
        pair = next(r for r in check["paired"] if r["before"]==target+"_text")
        paper = {a["method"]:a["paper_pct"] for a in source["comparison"]}
        data.append(dict(target=target,subset=n,shots=k,local=pair["gain_pp"],lo=pair["lower_pp"],hi=pair["upper_pp"],
                         paper=paper[pair["after"]]-paper[pair["before"]],evidence=(folder/"paired.csv").relative_to(root).as_posix()))
    identity = fingerprint(dict(data=data,code=file_hash(Path(__file__))))
    output, record = dest/"text-pair-to-three.png",dest/"text-pair-to-three.json"
    if record.is_file() and output.is_file():
        previous = json.loads(record.read_text())
        if previous["identity"]==identity and previous["plot_sha256"]==file_hash(output):
            return
    os.environ.setdefault("MPLCONFIGDIR",str(root/"matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig=Figure(figsize=(9.4,4.4),layout="constrained")
    FigureCanvasAgg(fig)
    axes=fig.subplots(1,2,sharex=True,sharey=True)
    for ax,target,title in zip(axes,("audio","image"),("Audio classification","Image classification"),strict=True):
        ax.axvline(0,color="#70787c",lw=.9)
        for i,r in enumerate(v for v in data if v["target"]==target):
            ax.hlines(i,r["lo"],r["hi"],color="#166b73",lw=1.8)
            ax.scatter(r["local"],i,s=28,color="#166b73",label="GB10" if i==0 else None,zorder=3)
            ax.scatter(r["paper"],i+.16,s=25,marker="D",facecolor="white",edgecolor="#413a46",zorder=3,label="Paper" if i==0 else None)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_title(title,fontsize=12)
        ax.set_xlabel("Accuracy change (percentage points)")
        ax.grid(axis="x",alpha=.15)
    axes[0].set_yticks(range(6),[f"ESC-{n} · {k}-shot" for n in (19,27) for k in (1,2,4)])
    axes[0].set_ylim(5.6,-.6)
    axes[1].legend(loc="lower right",frameon=False,fontsize=9)
    fig.suptitle("Adding the third modality to a target-plus-text classifier",fontsize=14)
    fig.supxlabel("Intervals resample ESC classes. Local training uses alternate ImageNet support.",fontsize=9)
    atomic_write(output,lambda p:fig.savefig(p,format="png",dpi=150))
    coverage={}
    for target in ("audio","image"):
        members=[(a,s) for (t,n,k),(a,s,f) in cells.items() if t==target]
        contrasts=[r for r in data if r["target"]==target]
        coverage[target]=dict(conditions=len(members),selected_heads=sum(a["selected_heads"] for a,s in members),
                         heldout_decisions=sum(a["heldout_decisions"] for a,s in members),
                         validation_candidates=sum(a["validation_candidates"] for a,s in members),
                         above_target_only=sum(s["comparison"][-1]["local_pct"]>s["comparison"][0]["local_pct"] for a,s in members),
                         above_text_pair=sum(r["local"]>0 for r in contrasts),
                         above_both_pairs=sum(s["comparison"][-1]["local_pct"]>max(r["local_pct"] for r in s["comparison"][1:3])
                                              for a,s in members))
    save_json(record,dict(identity=identity,plot_sha256=file_hash(output),coverage=coverage,conditions=data))


def report_lines(root):
    base = root/"imagenet-esc"
    if not (base/"inputs/summary.json").is_file():
        return []
    source = json.loads((base/"inputs/summary.json").read_text())
    lines = ["", "## ImageNet-ESC image features and cross-modal transfer", "",
             f"Two RN50 feature releases matched all {source['matched_test_rows']:,} official ImageNet evaluation filenames. "
             f"The lowest matched cosine was {source['minimum_cosine']:.5f}. The EZPC class-name head classified "
             f"{source['full_test_correct']:,}/{source['full_test_total']:,} images correctly. Its labels matched just "
             f"{source['release_label_check']['train']['correct']}/4,096 sampled training features in a separate check. "
             f"The training experiments use {source['support_source_images']:,} labeled ImageNet photographs from TARP. "
             f"All {source['repeated_support_top1']}/{source['repeated_support_pairs']} duplicate support checks matched by nearest image within the source class. "
             "[Release hashes and diagnostics](imagenet-esc/inputs/summary.json) · [Filename correspondence](imagenet-esc/inputs/test-matches.csv)", ""]
    correspondence = base / "rn50-correspondence"
    if (correspondence / "summary.json").is_file():
        check = json.loads((correspondence / "summary.json").read_text())
        design = json.loads((correspondence / "design.json").read_text())
        if (check["registration"] != file_hash(correspondence / "design.json") or
                design["rn_source"] != file_hash(base / "inputs/summary.json") or
                design["vit_source"] != file_hash(root / "imagenet-vitb16/inputs/summary.json") or
                any(file_hash(correspondence/p) != h for p,h in check["files"].items())):
            raise ValueError("The training correspondence diagnostic differs from its registered sources")
        lines += [f"A separate search of all {check['gallery']:,} shuffled RN50 training vectors tested whether a second "
                  "encoder could identify the original few-shot photographs. Its proposed row agreed with a direct RN50 "
                  f"match for {check['agreed_all']:,}/{check['anchors']:,} named training images, including "
                  f"{check['agreed_both']:,}/{check['both_confident']:,} when both searches met their confidence thresholds. "
                  f"Of {check['requested']:,} originally requested image occurrences, {check['confident_unique_occurrences']:,} "
                  "passed the threshold and mapped to a row unique to that filename. These proposed identities remain separate "
                  "from the labeled TARP training sets used in Tables 25 and 26. "
                  "[Named training checks](imagenet-esc/rn50-correspondence/anchors.csv) · "
                  "[Every requested image](imagenet-esc/rn50-correspondence/requested.csv)", ""]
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
        cells = completed(root,profile)
        paired_plot(root,profile,cells)
        for (target,n,k),(audit,source,folder) in sorted(cells.items()):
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
    from .esc_figure_comparison import comparisons
    figure_rows = comparisons(root)
    if figure_rows:
        lines += ["", "The paired bars in Figures 37 and 38 repeat the relative gains from the aligned tables. "
                  "Figure 36 uses DINOv2 and OpenLLaMA. The archive records its twelve printed gains. "
                  "[Numerical figure comparisons](imagenet-esc/figures/comparison.csv) · "
                  "[Vector measurements for all three figures](imagenet-esc/figures/paper.csv)"]
        if (root / "imagenet-esc/figures/figure36-accuracy.csv").is_file():
            lines.append("The original chart axes also yield [all 18 Figure 36 accuracies](imagenet-esc/figures/figure36-accuracy.csv).")
    for profile,label in (("pilot","Fixed settings"),("paper","Validation grid")):
        relative = f"imagenet-esc/three-modal/{profile}/text-pair-to-three.png"
        if (root/relative).is_file():
            lines += ["",f"[{label} · change from adding a third modality]({relative})"]
    lines += ["", "Intervals resample classes after averaging the repeated evaluations within each class. "
              "The checkpoint replay includes a fixed target-support prototype control. [Fold-level evidence](imagenet-esc/checks) · "
              "[Published comparisons](https://arxiv.org/pdf/2510.08492v1#page=55)", ""]
    v2 = sorted((base/"imagenetv2").glob("*/image-*/summary.json"))
    if v2:
        lines += ["### Independent ImageNetV2 test of the frozen image heads", "",
                  "The matched-frequency release supplies ten new photographs per class. Training and validation used "
                  "the original ImageNet partitions. This transfer experiment uses RN50 and the 19 or 27 ESC classes. "
                  "Figure 5 uses DINOv2 trained on all 1,000 ImageNet classes. [ImageNetV2 release](https://huggingface.co/datasets/vaishaal/ImageNetV2)", "",
                  "| Profile | Classes | Shots | Image only | Image + audio | Image + text | All three | All three vs image + text, pp [95%] |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for p in v2:
            r = json.loads(p.read_text())
            if (r["checkpoints"]!=60 or r["test_images"]!=10*r["subset"] or
                    r["cohort_sha256"]!=file_hash(base/"three-modal"/r["profile"]/p.parent.name/"summary.json") or
                    r["input_sha256"]!=file_hash(base/"imagenetv2/inputs/summary.json") or
                    any(file_hash(p.parent/f)!=h for f,h in r["files"].items())):
                raise ValueError("The independent photograph evaluation changed")
            scores=r["imagenetv2_pct"]
            lo,hi=r["class_interval_pp"]
            link=(p.parent/"per-run.csv").relative_to(root).as_posix()
            lines.append(f"| {r['profile']} | {r['subset']} | {r['shots']} | "+
                         " | ".join(f"{scores[m]:.2f}%" for m in ("image_only","image_audio","image_text","image_audio_text"))+
                         f" | [{r['third_modality_gain_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]]({link}) |")
        lines.append("")
    trial=base/"initialization-trial"
    if (trial/"summary.json").is_file():
        result=json.loads((trial/"summary.json").read_text())
        if (result["registration_sha256"]!=file_hash(trial/"registration.json") or
                result["training_sha256"]!=file_hash(trial/"training.json") or
                result["sketch_manifest_sha256"]!=file_hash(base/"sketch/summary.json") or
                any(file_hash(trial/p)!=h for p,h in result["evidence_sha256"].items())):
            raise ValueError("Registered initialization trial evidence changed")
        lines+=["### Controlled initialization change for the one-shot ESC-27 three-modality head","",
                "The treatment changes only the initial classifier weights. Both arms train on the same image, audio and text minibatches. "
                "The original optimizer run independently reproduced all fifteen selected baseline weight tensors exactly. "
                "The baseline results on ImageNet and ImageNetV2 informed the design. ImageNet-Sketch was the registered primary test.", "",
                "| Test | Images | Image + text | Original all three | Text-initialized all three | Paired gain, pp [95%] |",
                "|---|---:|---:|---:|---:|---:|"]
        for r in result["comparison"]:
            lines.append(f"| {r['dataset']} | {r['images']:,} | {r['text_pair']:.2f}% | {r['baseline']:.2f}% | "
                         f"{r['treatment']:.2f}% | {r['gain_pp']:+.2f} [{r['lower_pp']:+.2f}, {r['upper_pp']:+.2f}] |")
        conclusion="met" if result["criterion_met"] else "did not meet"
        lines+=["",f"The sketch result {conclusion} the registered criterion of a one-point gain and a positive lower class-bootstrap bound. "
                "Classes receive equal weight. The CSV also reports accuracy pooled over images. "
                "[Registration](imagenet-esc/initialization-trial/registration.json) · [Per-seed and fold results](imagenet-esc/initialization-trial/per-run.csv) · "
                "[Class and image-weighted accuracy](imagenet-esc/initialization-trial/comparison.csv)", ""]
        audit = trial / "audit"
        if (audit / "summary.json").is_file():
            replay = json.loads((audit / "summary.json").read_text())
            if (replay["source_sha256"] != file_hash(trial / "summary.json") or
                    replay["contrasts_sha256"] != file_hash(audit / "contrasts.csv") or
                    replay["untrained_sha256"] != file_hash(audit / "untrained-per-run.csv")):
                raise ValueError("The independent initialization replay differs from the recorded result")
            with (audit / "contrasts.csv").open(newline="") as stream:
                sketches = {(r["cohort"], r["control"]): r for r in csv.DictReader(stream)
                            if r["dataset"] == "sketch"}
            unique = sketches["one_per_unambiguous_payload", "baseline"]
            pair = sketches["all", "text_pair"]
            prior = sketches["all", "initial_text"]
            checked = sum(r["decisions"] for r in replay["independent_replay"])
            agreements = sum(r["float64_agreements"] for r in replay["independent_replay"])
            lines += [f"A separate NumPy float64 implementation agreed on {agreements:,}/{checked:,} fitted predictions. "
                      f"Keeping one sketch per distinct file content with an unambiguous label gave {int(unique['images']):,} "
                      f"sketches and a gain of {float(unique['gain_pp']):+.2f} pp. The fitted treatment differed from the "
                      f"image-plus-text head by {float(pair['gain_pp']):+.2f} pp "
                      f"(95% interval {float(pair['low_pp']):+.2f} to {float(pair['high_pp']):+.2f}). "
                      f"Using the class names alone before any training gave {float(prior['baseline_pct']):.2f}% on sketches. "
                      "[Post hoc controls and duplicate check](imagenet-esc/initialization-trial/audit/contrasts.csv)", ""]
            if "plot_sha256" in replay:
                if replay["plot_sha256"] != file_hash(audit / "comparison.png"):
                    raise ValueError("The plotted initialization comparison changed")
                lines += ["[Initialization results across three test sets](imagenet-esc/initialization-trial/audit/comparison.png)", ""]
        grid = trial / "validation-grid"
        if (grid / "summary.json").is_file():
            selected = json.loads((grid / "summary.json").read_text())
            if (selected["treatment_candidates"] != 180 or selected["cohorts"] != 15 or
                    selected["source_sha256"] != file_hash(base / "three-modal/paper/image-27-1shot/summary.json") or
                    selected["audit_sha256"] != file_hash(base / "checks/paper/image-27-1shot/summary.json") or
                    any(file_hash(grid / p) != h for p, h in selected["files"].items())):
                raise ValueError("Full-grid initialization evidence changed")
            lines += ["### Optimizer sensitivity of the initialization change", "",
                      "Each fold, seed and method selects its own settings from twelve candidates on image validation. "
                      "The same three test sets were already scored in the fixed-settings experiment.", "",
                      "| Test | Original all three | Text-initialized all three | Paired gain, pp [95%] |",
                      "|---|---:|---:|---:|"]
            for r in selected["comparison"]:
                if r["control"] == "baseline":
                    lines.append(f"| {r['dataset']} | {r['baseline_pct']:.2f}% | {r['alternative_pct']:.2f}% | "
                                 f"{r['gain_pp']:+.2f} [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] |")
            lines += ["", "[Selected checkpoints](imagenet-esc/initialization-trial/validation-grid/models.csv) · "
                      "[All treatment candidates](imagenet-esc/initialization-trial/validation-grid/validation.csv) · "
                      "[Image-plus-text comparisons](imagenet-esc/initialization-trial/validation-grid/comparison.csv)", ""]
            if (grid/"audit/summary.json").is_file():
                verify=json.loads((grid/"audit/summary.json").read_text())
                if (verify["source_sha256"]!=file_hash(grid/"summary.json") or
                        verify["fixed_contrasts_sha256"]!=file_hash(trial/"audit/contrasts.csv") or
                        any(file_hash(grid/"audit"/p)!=h for p,h in verify["files"].items())):
                    raise ValueError("The independent optimizer sensitivity replay changed")
                effect=next(r for r in verify["comparison"] if r["cohort"]=="one_per_unambiguous_payload" and r["control"]=="baseline")
                lines += [f"Double-precision classification agreed on {verify['float64_agreements']:,}/{verify['decisions']:,} decisions. "
                          f"Among {effect['images']:,} distinct, unambiguously labeled sketches, the validation-selected gain was "
                          f"{effect['gain_pp']:+.2f} pp [{effect['low_pp']:+.2f}, {effect['high_pp']:+.2f}]. "
                          "[Independent intervals and controls](imagenet-esc/initialization-trial/validation-grid/audit/comparison.csv)", "",
                          "![Initialization gains under fixed and validation-selected settings](imagenet-esc/initialization-trial/validation-grid/audit/comparison.png)", ""]
        elif (grid / "design.json").is_file():
            lines += ["The optimizer sensitivity analysis uses twelve validation settings per fold, seed and method. "
                      "[Full-grid design](imagenet-esc/initialization-trial/validation-grid/design.json)", ""]
    return lines
