"""Read Figure 6 bar heights from page 10 of the supplied v1 vector PDF."""
import argparse
import csv
import itertools
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def rectangles(pdf, page_number=10):
    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp) / "page.svg"
        subprocess.run(["pdftocairo","-f",str(page_number),"-l",str(page_number),"-svg",str(pdf),str(svg)],check=True)
        paths = list(ET.parse(svg).iter("{http://www.w3.org/2000/svg}path"))
    for p in paths:
        d = p.get("d", "")
        if not re.fullmatch(r"\s*M [-\d. ]+(?:L [-\d. ]+){3}Z(?: M [-\d. ]+)?\s*",d):
            continue
        xy = list(map(float,re.findall(r"-?\d+(?:\.\d+)?",d)))[:8]
        a,b,c,g,e,h = list(map(float,re.findall(r"-?\d+(?:\.\d+)?",p.get("transform","")))) or [1,0,0,1,0,0]
        points = [(a*x+c*y+e, b*x+g*y+h) for x,y in zip(xy[::2],xy[1::2])]
        yield (p.get("fill", ""),min(x for x,_ in points),min(y for _,y in points),max(x for x,_ in points),max(y for _,y in points))


def extract(pdf, output):
    shapes = list(rectangles(pdf))
    panels = sorted(r for r in shapes if r[0].startswith("rgb(100%, 100%, 100%)") and 59<r[3]-r[1]<60 and 67<r[4]-r[2]<69)
    if len(panels)!=6:
        raise ValueError("Expected six Figure 6 plot panels")
    # Limits from the labelled ticks and spacing in the six panels, ordered left to right.
    bounds = [(28,36),(39,46),(53,59),(26,31),(33,42),(48,52)]
    annotations = [(15.6,11.5),(8.3,9.8),(2.8,6.6),(5.,8.4),(8.1,15.9),(1.8,2.4)]
    rows = []
    for panel,(lo,hi),shown,(subset,shots) in zip(panels,bounds,annotations,itertools.product((19,27),(1,2,4)),strict=True):
        _,left,top,right,bottom = panel
        bars = sorted([r for r in shapes if left<r[1]<r[3]<right and top<r[2]<bottom and 15<r[3]-r[1]<16
                       and r[0].startswith(("rgb(65.490", "url(#pattern"))],key=lambda r:r[1])
        if len(bars)!=3 or not bars[0][0].startswith("rgb(65.490") or not all(r[0].startswith("url(") for r in bars[1:]):
            raise ValueError("Could not identify the audio, image-auxiliary and text-auxiliary bars")
        values = [lo+(bottom-r[2])*(hi-lo)/(bottom-top) for r in bars]
        zero_y = bottom+lo*(bottom-top)/(hi-lo)
        if abs(bars[0][4]-zero_y)>.2 or tuple(round(100*(v/values[0]-1),1) for v in values[1:])!=shown:
            raise ValueError("Figure 6 bar values disagree with the zero origin or the printed relative gains")
        rows.append((subset, shots, *(f"{v:.2f}" for v in values), *(f"{v:.1f}" for v in shown)))
    with output.open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(("subset","shots","audio_only_pct","audio_image_pct","audio_text_pct","image_gain_relative_pct","text_gain_relative_pct"))
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    extract(args.pdf,args.output)
