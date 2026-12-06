"""Read the displayed Figure 39 curves from the vector plot on v1 PDF page 59."""
import argparse
import csv
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from bisect import bisect_left
from pathlib import Path


def coordinates(path):
    drawing = path.get("d", "")
    if not re.fullmatch(r"\s*M [-\d. ]+(?:L [-\d. ]+)+\s*", drawing):
        return []
    values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", drawing)]
    return list(zip(values[::2], values[1::2]))


def curves(pdf):
    with tempfile.TemporaryDirectory() as directory:
        svg = Path(directory) / "figure39.svg"
        subprocess.run(["pdftocairo","-f","59","-l","59","-svg",str(pdf),str(svg)],check=True)
        paths = [p for p in ET.parse(svg).iter("{http://www.w3.org/2000/svg}path") if p.get("stroke")]
    data = [p for p in paths if p.get("stroke-width")=="3" and len(coordinates(p))>100]
    if len(data)!=2 or data[0].get("transform")!=data[1].get("transform"):
        raise ValueError("Expected two colored curves in Figure 39's coordinate system")
    plotted = [p for p in paths if p.get("transform")==data[0].get("transform")]
    ticks = [coordinates(p) for p in plotted if p.get("stroke-dasharray")]
    xs = sorted(a[0][0] for a in ticks if len(a)==2 and a[0][0]==a[1][0])
    ys = sorted(a[0][1] for a in ticks if len(a)==2 and a[0][1]==a[1][1])
    if len(xs)!=3 or len(ys)!=6:
        raise ValueError("Expected x ticks 0, 200, 400 and y ticks 1, 1.5, …, 3.5")
    def step(x):
        return (x-xs[0])*400/(xs[-1]-xs[0])
    def mse(y):
        return 1+(y-ys[0])*2.5/(ys[-1]-ys[0])
    if abs(step(xs[1])-200)>.02 or max(abs(mse(y)-(1+i/2)) for i,y in enumerate(ys))>.001:
        raise ValueError("Figure 39 labelled grid calibration disagrees")
    # The upper legend entry is unpaired X+Y, the lower is X only. SVG y increases toward the top before transformation.
    legend = sorted((p for p in plotted if p.get("stroke-width")=="4.5" and len(coordinates(p))==2),
                    key=lambda p:coordinates(p)[0][1],reverse=True)
    if len(legend)!=2 or {p.get("stroke") for p in legend}!={p.get("stroke") for p in data}:
        raise ValueError("The legend does not identify both Figure 39 curves")
    methods = dict(zip((p.get("stroke") for p in legend),("uml","unimodal")))
    records = {}
    for path in data:
        points = coordinates(path)
        steps = [round(step(x)) for x,_ in points]
        if (steps[0]!=0 or steps[-1]!=499 or any(a>=b for a,b in zip(steps,steps[1:]))
                or max(abs(step(x)-s) for (x,_),s in zip(points,steps))>.025):
            raise ValueError("A Figure 39 vector vertex does not align to an integer training step")
        values = [mse(y) for _,y in points]
        series = []
        for i in range(500):
            right = bisect_left(steps,i)
            vertex = steps[right]==i
            if vertex:
                value = values[right]
            else:
                left = right-1
                value = values[left]+(values[right]-values[left])*(i-steps[left])/(steps[right]-steps[left])
            series.append((value,vertex))
        records[methods[path.get("stroke")]] = series
    return records


def extract(pdf, output):
    results = curves(pdf)
    with output.open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(("step","unimodal_mse","uml_mse","unimodal_vertex","uml_vertex"))
        for step in range(500):
            image,other = results["unimodal"][step],results["uml"][step]
            writer.writerow((step,f"{image[0]:.4f}",f"{other[0]:.4f}",int(image[1]),int(other[1])))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    extract(args.pdf,args.output)
