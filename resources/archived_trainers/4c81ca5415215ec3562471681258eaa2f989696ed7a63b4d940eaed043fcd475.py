"""Recover the four Figure 7 bar heights from the v1 vector PDF and its two tick scales."""
import csv
import statistics
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from .audio_figure_reference import rectangles


def extract(pdf):
    with tempfile.TemporaryDirectory() as directory:
        bbox = Path(directory)/"labels.html"
        subprocess.run(["pdftotext","-f","10","-l","10","-bbox",str(pdf),str(bbox)],check=True)
        words = list(ET.parse(bbox).iter("{http://www.w3.org/1999/xhtml}word"))
    rects = list(rectangles(pdf,10))
    rows = []
    for regime,left,right,axis,ticks,expected in (
            ("unfreeze_after_2000",340,414,320,(10.,12.5,15.,17.5,20.),42.7),
            ("frozen",446,520,433,(55.,56.,57.,58.,59.,60.),1.4)):
        marked = {}
        for word in words:
            if abs(float(word.get("xMin"))-axis)<1. and 285<float(word.get("yMin"))<379.:
                try:
                    marked[float(word.text)] = float(word.get("yMin"))
                except ValueError:
                    pass
        slopes = [(b-a)/(marked[a]-marked[b]) for a,b in zip(ticks,ticks[1:])]
        scale = statistics.mean(slopes)
        if max(slopes)-min(slopes)>1e-6:
            raise ValueError("Inconsistent Figure 7 tick spacing")
        bars = sorted((x,(bottom-top)*scale) for color,x,top,x2,bottom in rects
                      if left<x<x2<right and 29<x2-x<31 and 295<top<360 and
                      color.startswith(("rgb(42.744","rgb(92.155")))
        if len(bars)!=2:
            raise ValueError("Expected two Figure 7 source bars for each training regime")
        gain = 100*(bars[1][1]/bars[0][1]-1)
        if round(gain,1)!=expected:
            raise ValueError("Figure 7 vector heights differ from the printed relative gain")
        rows.extend(dict(regime=regime,initialization=method,paper_pct_approx=round(val,2),
                         printed_relative_gain_pct=expected if method=="bert" else "")
                    for method,(_,val) in zip(("scratch","bert"),bars,strict=True))
    return rows


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    data=extract(args.pdf)
    with args.output.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
