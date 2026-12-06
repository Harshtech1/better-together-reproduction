"""Report the held-aside native benchmark test of feature normalization."""
import itertools
import json

import numpy as np

from .common import atomic_write, file_hash
from .coverage import CLIP_ENCODERS, CLIP_SHOTS, PUBLIC_VISION
from .native_clip_normalization import result_folder
from .report import write_csv


def report_lines(root):
    top = root / "native-clip-normalization"
    design = top / "design.json"
    if not design.is_file():
        return []
    registration = file_hash(design)
    rows = []
    for k, encoder, ds in itertools.product(CLIP_SHOTS, CLIP_ENCODERS, PUBLIC_VISION):
        folder = result_folder(root,ds,encoder,k)
        marker = folder/"summary.json"
        if not marker.is_file():
            continue
        result = json.loads(marker.read_text())
        if any(file_hash(folder/p)!=h for p,h in result["files"].items()):
            raise ValueError("The native feature normalization evidence changed")
        if (ds,encoder,k) == ("oxford_pets","clip_vit_b16",1):
            if file_hash(marker) != json.loads(design.read_text())["development_sha256"]:
                raise ValueError("The normalization development result changed")
        else:
            source = root / "checks/clip-fewshot/pilot" / encoder / ds / f"{k}shot/summary.json"
            if result["identity"]["registration"]!=registration or result["identity"]["native"]!=file_hash(source):
                raise ValueError("The native normalization study references a different audited cohort")
        for r in result["comparisons"]:
            rows.append(dict(dataset=ds,encoder=encoder,shots=k,method=r["method"],raw_pct=r["raw_pct"],unit_pct=r["unit_pct"],
                             paper_pct=r["paper_pct"],gain_pp=r["gain_pp"],lower_pp=r["lower_pp"],upper_pp=r["upper_pp"],
                             raw_gap=abs(r["raw_pct"]-r["paper_pct"]),unit_gap=abs(r["unit_pct"]-r["paper_pct"]),
                             evidence=(folder/"per-run.csv").relative_to(root).as_posix()))
    if not rows:
        return []
    write_csv(top/"comparison.csv",rows,list(rows[0]))
    primary = []
    lines = ["## Native Tables 22 and 23 with unit-normalized embeddings", "",
             "The one-shot Oxford Pets ViT-B/16 result informed this analysis. Its primary comparison uses the other "
             "eight datasets and ordinary UML. Each dataset contributes one absolute gap between its three-seed accuracy "
             "and the published result, in percentage points. The unreduced file retains every method, dataset, shot count and sign. "
             "[Design](native-clip-normalization/design.json) · [All completed settings](native-clip-normalization/comparison.csv)","",
             "| Encoder | Held-aside datasets | Mean absolute gap, raw | Mean absolute gap, unit norm | Reduction, pp [95%] |",
             "|---|---:|---:|---:|---:|"]
    for enc in CLIP_ENCODERS:
        group = [r for r in rows if r["shots"]==1 and r["encoder"]==enc and r["dataset"]!="oxford_pets" and r["method"]=="uml"]
        if len(group)!=8:
            lines.append(f"| {enc} | {len(group)}/8 | Pending | Pending | Pending |")
            continue
        raw, unit = (np.array([r[key] for r in group]) for key in ("raw_gap","unit_gap"))
        reduction = raw-unit
        sampled = np.random.default_rng(2025).choice(reduction,(20000,8),replace=True).mean(1)
        lo,hi = np.quantile(sampled,[.025,.975])
        primary.append(dict(encoder=enc,datasets=8,raw_gap=float(raw.mean()),unit_gap=float(unit.mean()),
                            reduction_pp=float(reduction.mean()),lower_pp=float(lo),upper_pp=float(hi),closer=int((reduction>0).sum())))
        lines.append(f"| {enc} | 8/8 | {raw.mean():.2f} | {unit.mean():.2f} | {reduction.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    if primary:
        write_csv(top/"primary.csv",primary,list(primary[0]))
        lines += ["","[Paired intervals resampling datasets](native-clip-normalization/primary.csv)"]
    lines += ["", f"Completed {len(rows)//3}/90 native conditions. Each condition includes image only, ordinary UML and "
              "text-initialized UML for the original three seeds.",""]
    comparable = []
    for k in CLIP_SHOTS:
        image_file = root / "imagenet-vitb16/table23/pilot" / f"{k}shot/summary.json"
        if not image_file.is_file():
            continue
        image = json.loads(image_file.read_text())
        if any(file_hash(image_file.parent/p)!=h for p,h in image["files"].items()):
            raise ValueError("The 1,000-class ImageNet row changed")
        for ir in image["comparison"]:
            group = [r for r in rows if r["shots"]==k and r["encoder"]=="clip_vit_b16" and r["method"]==ir["method"]]
            if len(group)==9:
                comparable.append(dict(shots=k,method=ir["method"],datasets=10,
                         unit_pct=float(np.mean([r["unit_pct"] for r in group]+[ir["local_pct"]])),
                         paper_pct=float(np.mean([r["paper_pct"] for r in group]+[ir["paper_pct"]]))))
    if comparable:
        write_csv(top/"ten-datasets.csv",comparable,list(comparable[0]))
        lines+=["All ten datasets in the following mean use unit-normalized features. The ImageNet training crop and inferred "
                "filename order are described in the Table 23 comparison. [Ten-dataset comparison](native-clip-normalization/ten-datasets.csv)",""]
    atomic_write(root/"native-clip-normalization.md",lambda p:p.write_text("\n".join(lines)+"\n"))
    return lines
