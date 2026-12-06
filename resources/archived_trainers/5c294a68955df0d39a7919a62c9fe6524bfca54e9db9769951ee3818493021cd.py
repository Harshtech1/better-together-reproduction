"""Read the paired bars in Figures 36–38 and compare aligned conditions to Tables 25 and 26."""
import itertools
import json
from pathlib import Path

from .appendix_inputs import PDF, PDF_SHA
from .audio_figure_reference import rectangles
from .common import OUT, file_hash, save_json
from .esc_three_audit import paper_reference
from .report import write_csv


ANNOTATIONS = {
    36: [(10.3,10.3),(5.5,9.7),(2.9,5.5),(2.8,6.6),(1.1,6.3),(3.5,6.9)],
    37: [(7.2,47.4),(2.8,21.1),(8.,17.),(8.,56.1),(8.1,35.5),(.4,15.8)],
    38: [(20.2,23.2),(10.7,31.),(-4.3,1.3),(44.8,63.6),(19.1,30.6),(14.2,20.2)],
}


def run():
    if file_hash(PDF)!=PDF_SHA:
        raise ValueError("Expected the v1 PDF")
    ref = paper_reference()
    output = OUT/"imagenet-esc/figures"
    pages = {p:list(rectangles(PDF,p)) for p in (57,58)}
    from .shift_reference import glyphs, scale_from_ticks
    ticks = glyphs(PDF, 57)
    # Tick increments and approximate axis readings from the six Figure 36 panels.
    # Vector distances between repeated tick glyphs determine each actual scale.
    tick_readings = {(19,1):(5,69), (19,2):(5,80), (19,4):(5,86),
                     (27,1):(2.5,61.5), (27,2):(2.5,75), (27,4):(5,79)}
    rows, absolute = [], []
    for number,page,lo,hi in ((36,57,212,280),(37,57,410,485),(38,58,76,145)):
        shapes = pages[page]
        panels = sorted((r for r in shapes if r[0].startswith("rgb(65.490") and
                         13 < r[3]-r[1] < 16 and lo<r[2]<hi),key=lambda r:r[1])
        target = "audio" if number==38 else "image"
        other = "image" if target=="audio" else "audio"
        for base,(n,k),printed in zip(panels,itertools.product((19,27),(1,2,4)),ANNOTATIONS[number],strict=True):
            # The PDF clips the visible axes. Full rectangle heights retain the true zero origin.
            aux = sorted((a for a in shapes if a[0]=="none" and base[1]+5<a[1]<base[1]+41 and
                          abs(a[4]-base[4])<.08 and abs((a[3]-a[1])-(base[3]-base[1]))<.03),key=lambda r:r[1])
            if number == 36:
                factor = scale_from_ticks(ticks, base, *tick_readings[n,k])
                for bar, arm, shown in zip([base, *aux], ("image_only", "image_audio", "image_text"), (0., *printed), strict=True):
                    absolute.append(dict(figure=36, subset=n, shots=k, arm=arm, paper_pct_approx=round((bar[4]-bar[2])*factor, 2),
                                         printed_relative_pct=shown, bar_height_pt=bar[4]-bar[2], pct_per_pt=factor))
            for r,shown,modality in zip(aux,printed,(other,"text"),strict=True):
                gain = 100*((r[4]-r[2])/(base[4]-base[2])-1)
                if abs(gain-shown)>.065:
                    raise ValueError("Vector bar ratio differs from its printed figure annotation")
                table_gain = None
                if number!=36:
                    j = (1,2,4).index(k)
                    baseline = ref[target,n,target+"_only"][j]
                    table_gain = 100*(ref[target,n,target+"_"+modality][j]/baseline-1)
                    if abs(table_gain-shown)>.065:
                        raise ValueError("The aligned figure and corresponding printed table disagree")
                rows.append(dict(figure=number,target=target,subset=n,shots=k,auxiliary=modality,
                                 printed_relative_pct=shown,vector_relative_pct=gain,table_relative_pct=table_gain))
    write_csv(output/"paper.csv",rows,list(rows[0]))
    write_csv(output/"figure36-accuracy.csv",absolute,list(absolute[0]))
    save_json(output/"source.json",dict(pdf_sha256=PDF_SHA,implementation_sha256=file_hash(Path(__file__)),
              rectangle_reader_sha256=file_hash(Path(__file__).with_name("audio_figure_reference.py")),rows=len(rows),
              figure36_accuracy_sha256=file_hash(output/"figure36-accuracy.csv"),
              tick_reader_sha256=file_hash(Path(__file__).with_name("shift_reference.py")),
              aligned_rows_with_table=sum(r["table_relative_pct"] is not None for r in rows),
              source_sha256=file_hash(output/"paper.csv")))


def comparisons(root):
    import csv
    from .esc_image_report import completed
    folder = root/"imagenet-esc/figures"
    if not (folder/"source.json").is_file():
        return []
    source = json.loads((folder/"source.json").read_text())
    if source["pdf_sha256"]!=PDF_SHA or source["source_sha256"]!=file_hash(folder/"paper.csv"):
        raise ValueError("ImageNet-ESC figure reference identity changed")
    with (folder/"paper.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    local = []
    for profile in ("pilot","paper"):
        cells = completed(root,profile)
        for row in rows:
            target,n,k = row["target"],int(row["subset"]),int(row["shots"])
            if row["figure"]=="36" or (target,n,k) not in cells:
                continue
            _, original, evidence = cells[target,n,k]
            arms = {r["method"]:r["local_pct"] for r in original["comparison"]}
            relative = 100*(arms[target+"_"+row["auxiliary"]]/arms[target+"_only"]-1)
            local.append(dict(**row,profile=profile,local_relative_pct=relative,
                              difference_from_printed=relative-float(row["printed_relative_pct"]),
                              per_run=(evidence/"per-run.csv").relative_to(root).as_posix()))
    if local:
        write_csv(folder/"comparison.csv",local,list(local[0]))
    return local
