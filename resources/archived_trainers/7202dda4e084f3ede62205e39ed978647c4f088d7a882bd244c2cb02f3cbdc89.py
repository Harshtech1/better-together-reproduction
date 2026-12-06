"""Figure-level evidence for the exact three appendix photographs and their class pairs."""
import csv
import json
import os
from pathlib import Path

from .common import VISION, atomic_write, file_hash, fingerprint, save_json


def completed(root,profile):
    results = {}
    for p in (root/"decision-figures"/profile).glob("*/summary.json"):
        r = json.loads(p.read_text())
        if (r["jpeg_reference_sha256"]!=file_hash(Path(__file__).with_name("decision_figure_reference.csv"))
                or r["protocol_sha256"]!=file_hash(Path(__file__).with_name("decision_support_protocol.json"))
                or r["replayed_pair_predictions"]!=8*r["pair_images"] or r["closest_seed"]!=1
                or any(file_hash(p.parent/k)!=v for k,v in r["evidence_sha256"].items())):
            raise ValueError(f"Exact-photo evidence differs at {p}")
        original = root/"checks/clip-fewshot"/profile/"clip_rn50"/r["dataset"]/"2shot/summary.json"
        if (not original.is_file()) or file_hash(original)!=r["baseline_audit_sha256"]:
            continue
        with (p.parent/"per-seed.csv").open(newline="") as f:
            scores = list(csv.DictReader(f))
        matched = {s["method"]:s for s in scores if s["support"]=="pictured"}
        if len(scores)!=8 or set(matched)!={"unimodal","uml"} or {s["seed"] for s in matched.values()}!={"1"}:
            raise ValueError(f"Incomplete matched-support decisions at {p}")
        results[r["figure"]] = (r,matched,p.parent)
    return results


def name(s):
    return s.replace("_"," ").title()


def plot(root,profile,results):
    from PIL import Image
    os.environ.setdefault("MPLCONFIGDIR",str(root/"matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    folder = root/"decision-figures"/profile
    dest,record = folder/"pictured-decisions.png",folder/"plot.json"
    identity = fingerprint([file_hash(Path(__file__)),*[file_hash(p/"summary.json") for _,_,p in results.values()]])
    if record.is_file() and dest.is_file():
        saved = json.loads(record.read_text())
        if saved["inputs"]==identity and saved["sha256"]==file_hash(dest):
            return dest
    fig = Figure(figsize=(10.6,5.7),layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(3,3,width_ratios=[1.15,3.5,3.1])
    graph = fig.add_subplot(grid[:,2])
    graph.axvline(0,color="#64696e",lw=.85)
    graph.set_yticks([])
    graph.set_ylim(2.55,-.55)
    graph.set_xlabel("UML gain (percentage points)")
    graph.set_title("All held-out images of the two classes",fontsize=11)
    graph.spines[["top","right","left"]].set_visible(False)
    graph.grid(axis="x",alpha=.18)
    for i,(figure,(r,matched,_)) in enumerate(sorted(results.items())):
        test = r["paper_test"]
        photo,desc = fig.add_subplot(grid[i,0]),fig.add_subplot(grid[i,1])
        with Image.open(VISION/"data"/test["file"]) as im:
            im.thumbnail((440,440))
            photo.imshow(im.convert("RGB"))
        photo.set_axis_off()
        desc.set_axis_off()
        desc.text(.02,.80,f"Figure {figure} · {name(test['classname'])}",fontsize=12,weight="bold",va="center")
        desc.text(.02,.55,f"Paper   {name(test['paper_image_only'])} → {name(test['paper_uml'])}",fontsize=10,va="center")
        desc.text(.02,.33,f"Local    {name(matched['unimodal']['pictured_pair'])} → {name(matched['uml']['pictured_pair'])}",fontsize=10,va="center")
        low,hi = r["item_bootstrap_95_pp"]
        graph.hlines(i,low,hi,color="#166d71",lw=2.3)
        graph.scatter(r["gain_pp"],i,color="#166d71",s=43)
        graph.annotate(f"{r['gain_pp']:+.2f} pp · {r['pair_images']} images",(r["gain_pp"],i),xytext=(0,12),
                       textcoords="offset points",ha="center",fontsize=9)
    graph.margins(x=.18)
    fig.suptitle("Two-shot CLIP RN50 decision boundaries",fontsize=15)
    fig.supxlabel("Each photo shows the image-only and UML decisions with its four pictured training examples.\n"
                  "Error bars give paired 95% image-bootstrap intervals for the three-seed gain on official splits.",fontsize=9)
    atomic_write(dest,lambda p:fig.savefig(p,format="png",dpi=150))
    save_json(record,dict(inputs=identity,sha256=file_hash(dest)))
    return dest


def report_lines(root):
    from .report import write_csv
    rows,plots = [],[]
    for profile in ("pilot","paper"):
        results = completed(root,profile)
        for fig,(r,matched,folder) in sorted(results.items()):
            p = r["paper_test"]
            rows.append(dict(figure=fig,profile=profile,dataset=r["dataset"],test_photo=p["file"],label=p["classname"],
                             paper_only=p["paper_image_only"],paper_uml=p["paper_uml"],local_only=matched["unimodal"]["pictured_pair"],
                             local_uml=matched["uml"]["pictured_pair"],original_supports_of_four=r["official_support_overlap"]["1"],
                             pair_images=r["pair_images"],official_only_pct=r["official_pair_pct"]["unimodal"],
                             official_uml_pct=r["official_pair_pct"]["uml"],gain_pp=r["gain_pp"],low=r["item_bootstrap_95_pp"][0],
                             high=r["item_bootstrap_95_pp"][1],runs=(folder/"per-seed.csv").relative_to(root).as_posix()))
        if len(results)==3:
            plots.append((profile,plot(root,profile,results).relative_to(root).as_posix()))
    if not rows:
        return []
    write_csv(root/"tables/decision-figures.csv",rows,list(rows[0]))
    lines = ["## Figures 41–43 on the exact photographed examples", "",
             "All fifteen embedded JPEGs match files in the official image splits byte for byte. The two paper decisions for each test "
             "photo come from the colored regions at the center of its red border. Seed 1 supplied all four pictured training images "
             "for DTD and Flowers and three for Pets. The Pets reconstruction substitutes the remaining pictured Abyssinian at the same "
             "support position and fits both heads again on the original device. Other classes keep their official seed-1 supports. "
             "[JPEG hashes and paper regions](../../reproduction/decision_figure_reference.csv) · [Support reconstruction protocol](../../reproduction/decision_support_protocol.json)", "",
             "| Figure | Settings | True class of pictured item | Paper, image only → UML | Local, matched support | Official pair accuracy, image only → UML | Gain in pp (95% interval) |",
             "|---:|---|---|---|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['figure']} | {r['profile']} | {name(r['label'])} | {name(r['paper_only'])} → {name(r['paper_uml'])} | "
                     f"{name(r['local_only'])} → {name(r['local_uml'])} | {r['official_only_pct']:.2f}% → {r['official_uml_pct']:.2f}% "
                     f"| {r['gain_pp']:+.2f} ({r['low']:+.2f}, {r['high']:+.2f}) |")
    lines += ["","The pair accuracy uses every held-out image of the two named classes and all three official seeds. "
              "Intervals retain the six predictions for each resampled image. The per-image files also include the full multiclass decision. "
              "[All figures and per-run evidence](tables/decision-figures.csv)"]
    flowers = root/"aligned/clip_rn50/oxford_flowers/2shot-pilot-1_2_3/summary.json"
    if flowers.is_file() and json.loads(flowers.read_text()).get("missing_text_classes")==["ball moss"]:
        lines += ["","All 102 Oxford Flowers classes supplied images. The released description file matched 101 of their names. "
                  "The illustrated ball moss class contributed two labeled support images and zero class-labeled captions. "
                  "[Class coverage and selected heads](aligned/clip_rn50/oxford_flowers/2shot-pilot-1_2_3/summary.json)"]
    for profile,path in plots:
        lines += ["",f"![{profile} comparison of published and replayed decisions]({path})"]
    return lines+[""]
