"""Digitize Figures 5 and 12–15 from the supplied v1 PDF using the bars and axis ticks."""
import argparse
import csv
import re
import statistics
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from .audio_figure_reference import rectangles


DOMAINS = ("imagenet", "imagenetv2", "imagenet_sketch", "imagenet_a", "imagenet_r")
COLORS = ("rgb(65.490", "rgb(42.744", "rgb(92.156")
# The annotations printed over the bars, the tick interval, and a coarse location for
# the first bar. Only vector distances between repeated tick digits determine the scale.
PANELS = {
    1: (12,46,(490,600), [(5.2,16.7),(6.8,18.3),(13.5,36.5),(24.3,55.9),(11.6,37.5)],
        (2,2,2,2,2), (36.5,31.1,17,11.1,26.7)),
    2: (13,47,(550,660), [(1.6,7.1),(1.9,8.7),(4.8,16.7),(6.0,24.7),(3.7,15.7)],
        (2,1,2,2,2), (50.4,42.7,25.1,16.5,37.5)),
    4: (14,48,(160,280), [(1.2,4.4),(2.0,5.4),(5.0,13.0),(5.5,22.0),(4.2,12.2)],
        (1,1,1,1,2), (58.7,49.6,29.9,18.2,42.7)),
    8: (15,48,(505,610), [(0.9,2.9),(1.5,3.8),(4.3,10.8),(6.0,19.4),(4.4,8.7)],
        (1,1,2,2,1), (64.5,54.9,32.5,20.1,45.8)),
    16:(5,9,(390,490), [(1.6,),(3.1,),(5.1,),(15.2,),(6.3,)],
        (1,1,1,1,2), (68.1,58,35.2,21.1,47.4)),
}


def glyphs(pdf, page):
    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp)/"page.svg"
        subprocess.run(["pdftocairo","-f",str(page),"-l",str(page),"-svg",str(pdf),str(svg)],check=True)
        paths = ET.parse(svg).iter("{http://www.w3.org/2000/svg}path")
        boxes = []
        for p in paths:
            if not p.get("fill","").startswith("rgb(14.901") or p.get("transform"):
                continue
            d = p.get("d","")
            xy = list(map(float,re.findall(r"-?\d+(?:\.\d+)?",d)))
            if not xy or len(xy)%2:
                continue
            xs,ys = xy[::2],xy[1::2]
            w,h = max(xs)-min(xs),max(ys)-min(ys)
            if 2<w<5.2 and 4<h<7.5:
                boxes.append((min(xs), min(ys), w, h, "".join(re.findall("[A-Z]",d))))
    return boxes


def scale_from_ticks(boxes, green, tick_step, rough_pct):
    _,bar_left,bar_top,_,zero = green
    rough_spacing = (zero-bar_top) * tick_step/rough_pct
    # Same tens digit on adjacent or more distant labeled ticks has identical shape.
    digits = [g for g in boxes if 12<bar_left-g[0]<19 and abs(g[1]-bar_top)<72]
    estimates=[]
    for i,(x,y,w,h,path) in enumerate(digits):
        for x2,y2,w2,h2,path2 in digits[i+1:]:
            distance = abs(y-y2)
            multiple = round(distance/rough_spacing)
            if (path==path2 and abs(x-x2)<.08 and abs(w-w2)<.04 and abs(h-h2)<.04
                    and 1<=multiple<=8 and abs(distance/multiple/rough_spacing-1)<.025):
                estimates.append(distance/multiple)
    if not estimates:
        raise ValueError(f"No matching tick digits for bar at {bar_left:.2f}, {bar_top:.2f}")
    spacing=statistics.median(estimates)
    if any(abs(e/spacing-1)>.002 for e in estimates):
        raise ValueError("Contradictory vector tick spacings")
    return tick_step/spacing


def extract(pdf):
    rows=[]
    for shots,(figure,page,band,annotations,steps,roughs) in PANELS.items():
        boxes=glyphs(pdf,page)
        bars=[r for r in rectangles(pdf,page) if band[0]<r[2]<band[1] and r[0].startswith(COLORS) and r[4]-r[2]>100]
        for domain,shown,step,rough in zip(DOMAINS,annotations,steps,roughs,strict=True):
            matches=[]
            for green in (bar for bar in bars if bar[0].startswith(COLORS[0])):
                adjacent=sorted((bar for bar in bars if bar[1]>=green[1] and bar[1]-green[1]<65 and abs(bar[4]-green[4])<.02),
                                key=lambda b:b[1])
                if len(adjacent)!=len(shown)+1 or not all(bar[0].startswith(col) for bar,col in zip(adjacent,COLORS)):
                    continue
                heights=[bar[4]-bar[2] for bar in adjacent]
                gains=[100*(h/heights[0]-1) for h in heights[1:]]
                if all(abs(a-b)<.051 for a,b in zip(gains,shown,strict=True)):
                    matches.append((green,heights))
            # Source and target positions disambiguate rounded relative gains.
            lower,upper = ((92,130),(175,213),(270,303),(360,394),(452,486))[DOMAINS.index(domain)]
            matches=[m for m in matches if lower<m[0][1]<upper]
            if len(matches)!=1:
                raise ValueError(f"Ambiguous Figure {figure} panel for {domain}")
            green,heights=matches[0]
            factor=scale_from_ticks(boxes,green,step,rough)
            for method,height,relative in zip(("unimodal","uml","uml_init")[:len(heights)],heights,(0,*shown),strict=True):
                rows.append(dict(figure=figure,page=page,shots=shots,domain=domain,method=method,
                                 paper_pct_approx=f"{height*factor:.2f}",printed_relative_gain_pct=f"{relative:.1f}"))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=extract(args.pdf)
    with args.output.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
