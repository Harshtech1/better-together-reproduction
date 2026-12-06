"""ImageNet-ESC results with feature provenance and matched three-modality comparisons."""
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
    save_json(record,dict(identity=identity,plot_sha256=file_hash(output),conditions=data))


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
                  "Figure 36 uses DINOv2 and OpenLLaMA. The archive records its twelve printed gains separately. "
                  "[Numerical figure comparisons](imagenet-esc/figures/comparison.csv) · "
                  "[Vector measurements for all three figures](imagenet-esc/figures/paper.csv)"]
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
    return lines
