"""Read the 30×30 ordinal color levels from the v1 Figure 47 embedded heatmap."""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def colored_runs(line):
    ix = np.flatnonzero(np.ptp(line.astype(int), axis=1) > 10)
    return [(int(run[0]), int(run[-1])+1) for run in np.split(ix, np.flatnonzero(np.diff(ix)>1)+1) if len(run)>50]


def extract(pdf, output):
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "page63"
        subprocess.run(["pdfimages","-f","63","-l","63","-png",str(pdf),str(prefix)],check=True)
        data = np.asarray(Image.open(prefix.with_name("page63-000.png")).convert("RGB"))
    if data.shape != (3600,5400,3):
        raise ValueError("Unexpected embedded Figure 47 raster dimensions")
    horizontal = [colored_runs(data[y]) for y in (300,850,1800,2850)]
    if len(horizontal[0])!=2 or any(r!=horizontal[0] for r in horizontal):
        raise ValueError("Expected a contiguous heatmap and a separate colorbar")
    (left,right),(bar_left,bar_right) = horizontal[0]
    middle = (bar_left+bar_right)//2
    vertical = colored_runs(data[:,middle])
    if len(vertical)!=1 or colored_runs(data[:,(left+right)//2])!=vertical:
        raise ValueError("Figure 47 colorbar and heatmap bounds differ")
    top, bottom = vertical[0]
    palette = list(dict.fromkeys(map(tuple,data[top:bottom,middle][::-1])))
    if len(palette)!=256:
        raise ValueError("Expected the 256 distinct printed colorbar levels")
    index = {color:i for i,color in enumerate(palette)}
    xs = (left + (np.arange(30)+.5)*(right-left)/30).astype(int)
    ys = (top + (np.arange(30)+.5)*(bottom-top)/30).astype(int)
    with output.open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["row_class", *[f"class{i}" for i in range(30)]])
        for i,y in enumerate(ys):
            if any(not np.all(data[y-3:y+4,x-3:x+4] == data[y,x]) for x in xs):
                raise ValueError("A center sample crosses a heatmap cell boundary")
            writer.writerow([i,*[index[tuple(data[y,x])] for x in xs]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    extract(args.pdf,args.output)
