"""Calibrate the vector curves and bars in the v1 MUStARD neuron figures."""
import argparse
import csv
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .gaussian_reference import coordinates


PANEL_TICKS = {90:(0,.2,.4,.6),50:(0,.2,.4,.6),144:(.2,.4,.6),46:(0,.2,.4,.6),
               140:(-.2,0,.2,.4,.6),124:(-.5,0,.5),16:(0,.2,.4,.6),136:(-.8,-.6,-.4,-.2,0),
               89:(-.6,-.4,-.2,0),114:(-.8,-.6,-.4,-.2)}
GROUPS = ("all","sarcastic","non_sarcastic")
NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def calibrated_points(paths, neurons):
    panels = defaultdict(list)
    for p in paths:
        if p.get("stroke-width")=="2.5" and len(coordinates(p))>=25:
            panels[p.attrib["transform"]].append(p)
    transform = lambda s: tuple(map(float,NUM.findall(s)))
    panels = sorted(panels.items(),key=lambda v:transform(v[0])[-2:][::-1])
    if len(panels)!=len(neurons):
        raise ValueError("Unexpected number of neuron panels")
    rows = []
    for unit,(mapping,curves) in zip(neurons,panels,strict=True):
        grid = [coordinates(p) for p in paths if p.get("stroke-width")=="0.5" and p.get("transform")==mapping]
        xs = sorted((p[0][0]+p[1][0])/2 for p in grid if len(p)==2 and abs(p[0][0]-p[1][0])<.02)
        ys = sorted((p[0][1]+p[1][1])/2 for p in grid if len(p)==2 and abs(p[0][1]-p[1][1])<.02)
        ticks = PANEL_TICKS[unit]
        if len(xs)!=6 or len(ys)!=len(ticks) or len(curves)!=3:
            raise ValueError(f"Unexpected axis ticks or legend for neuron {unit}")
        xfit = np.polyfit(xs,range(0,30,5),1)
        yfit = np.polyfit(ys,ticks,1)
        if max(abs(np.polyval(xfit,xs)-np.arange(0,30,5)))>.003 or max(abs(np.polyval(yfit,ys)-ticks))>.0001:
            raise ValueError(f"Nonlinear axes for neuron {unit}")
        for curve,group,prefix in zip(curves,GROUPS,("rgb(65.","rgb(42.","rgb(92."),strict=True):
            if not curve.get("stroke","").startswith(prefix):
                raise ValueError("Published group colors differ from the legend")
            x,y = np.array(coordinates(curve)).T
            calibrated = np.polyval(xfit,x)
            vertex = np.rint(calibrated).astype(int)
            if not 0<=vertex[0]<=1 or vertex[-1]!=29 or not np.all(np.diff(vertex)>0) or max(abs(vertex-calibrated))>.004:
                raise ValueError(f"Off-grid curve sample for neuron {unit}")
            dense = np.interp(np.arange(30),vertex,np.polyval(yfit,y))
            rows.extend((11 if unit==90 else 40,unit,t,group,f"{r:.4f}" if t>=vertex[0] else "",int(t in vertex))
                        for t,r in enumerate(dense))
    return rows


def bars(pdf, tmp, paths):
    # The repeated zero glyph at the start of the four ordinate labels gives four independent tick centers.
    image = tmp/"figure10-y-ticks"
    subprocess.run(["pdftoppm","-f","11","-l","11","-r","576","-singlefile","-gray","-x","672","-y","2584",
                    "-W","116","-H","605",str(pdf),str(image)],check=True)
    with Image.open(image.with_suffix(".pgm")) as im:
        occupied = np.where((np.asarray(im)[:,10:35]<120).any(axis=1))[0]
    blocks = np.split(occupied,np.where(np.diff(occupied)>1)[0]+1)
    centers = [(b[0]+b[-1])/16+323 for b in blocks if len(b)]
    if len(centers)!=4 or np.ptp(np.diff(centers))>.09:
        raise ValueError("The four Figure 10 y-axis labels are not equally spaced")
    slope = .6/(centers[-1]-centers[0])
    fills = ("rgb(65.490","rgb(42.744446%, 78.823","rgb(92.156")
    columns = defaultdict(list)
    for p in paths:
        match = next((i for i,k in enumerate(fills) if p.get("fill","").startswith(k)),None)
        if match is None:
            continue
        values = list(map(float,NUM.findall(p.get("d","").split("Z")[0])))
        points = np.array(values).reshape(-1,2)
        if "transform" in p.attrib:
            a,b,c,d,x,y = map(float,NUM.findall(p.attrib["transform"]))
            points = points@np.array([[a,b],[c,d]])+[x,y]
        if abs(max(points[:,1])-centers[-1])<.15:
            columns[match].append((float(points[:,0].min()),float(np.ptp(points[:,1]))))
    rows = []
    for i,group in enumerate(GROUPS):
        for unit,(_,height) in zip((90,50,144,46,140,124,16),sorted(columns[i]),strict=True):
            rows.append((10,unit,"endpoint",group,f"{height*slope:.4f}",1))
    dashed, = [p for p in paths if p.get("stroke-width")=="2" and p.get("stroke-dasharray") and len(coordinates(p))==2]
    y = coordinates(dashed)[0][1]
    _,_,_,d,_,y0 = map(float,NUM.findall(dashed.attrib["transform"]))
    frame = [coordinates(p) for p in paths if p.get("stroke-width")=="1.875" and p.get("transform")==dashed.attrib["transform"]]
    base = max(y0+d*yy for edge in frame for _,yy in edge)
    # Every bar shares the same zero ordinate in page coordinates.
    bottoms = []
    for p in paths:
        if p.get("fill","").startswith(fills) and "transform" not in p.attrib:
            vals = list(map(float,NUM.findall(p.attrib["d"].split("Z")[0])))
            bottom = max(vals[1::2])
            if abs(bottom-centers[-1])<.15:
                bottoms.append(bottom)
    if not bottoms or np.ptp(bottoms)>.015 or abs(base-np.mean(bottoms))>.02:
        raise ValueError("The Figure 10 bars have inconsistent zero coordinates")
    rows.append((10,"","baseline","all",f"{(np.mean(bottoms)-(d*y+y0))*slope:.4f}",1))
    return rows


def extract(pdf,output):
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for pg,units in ((11,(90,)),(60,(50,144,46,140,124,16,136,89,114))):
            svg = tmp/f"page{pg}.svg"
            subprocess.run(["pdftocairo","-f",str(pg),"-l",str(pg),"-svg",str(pdf),str(svg)],check=True)
            paths = list(ET.parse(svg).iter("{http://www.w3.org/2000/svg}path"))
            if pg==11:
                rows.extend(bars(pdf,tmp,paths))
            rows.extend(calibrated_points(paths,units))
    with output.open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(("figure","neuron","epoch","group","correlation","retained_vertex"))
        w.writerows(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    extract(args.pdf,args.output)
