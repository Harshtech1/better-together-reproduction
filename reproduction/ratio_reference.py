"""Read the displayed Oxford Pets accuracy bands from the two v1 image–caption surfaces."""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


# Color bar tick labels read from page 11, in percentage points.
PANELS = {8: (0, "clip_rn50", [39,43,47,50,54,58,61,65,69]),
          9: (2, "dino", [67,69,72,74,77,79,82,84,87])}

# Each appendix tuple gives the dataset, largest plotted caption count and bottom-to-top ticks.
APPENDIX = {
    16: ("sun397",15,[35,38,41,44,46,49,52,55,58,61]),
    17: ("caltech101",15,[78,79,81,83,85,87,89,91,93,95]),
    18: ("stanford_cars",15,[14,17,21,24,28,32,35,39,43,46]),
    19: ("dtd",15,[37,40,43,46,49,52,55,58,61,64]),
    20: ("fgvc_aircraft",15,[14,17,20,24,27,30,33,36,39]),
    21: ("oxford_flowers",15,[91,92,93,94,95,95,96,97,98,99]),
    22: ("food101",15,[36,39,42,46,49,53,56,59,63,66]),
    23: ("ucf101",15,[47,50,53,56,58,61,64,67,69,72]),
    24: ("sun397",16,[40,42,44,47,49,51,54,56,59,61]),
    25: ("caltech101",16,[71,73,75,77,79,81,83,85,87,89]),
    26: ("stanford_cars",16,[29,32,35,39,42,45,48,52,55,58]),
    27: ("dtd",16,[36,39,41,43,46,48,51,53,55,58]),
    28: ("fgvc_aircraft",16,[15,16,18,19,20,21,22,24,25,26]),
    29: ("oxford_flowers",16,[62,65,68,71,74,78,81,84,87,90]),
    30: ("food101",16,[38,41,44,48,51,55,58,62,65]),
    31: ("ucf101",16,[44,47,50,52,55,58,61,63,66,69])}


def appendix_samples(array, figure):
    from .heatmap_reference import colored_runs
    dataset, maximum, ticks = APPENDIX[figure]
    if array.shape!=(1800,2400,3):
        raise ValueError(f"Unexpected raster for Figure {figure}")
    # The two layouts place the bars at different x positions. The rightmost saturated run belongs to the legend.
    bar_start,bar_end = colored_runs(array[823])[-1]
    bar = array[:,(bar_start+bar_end)//2]
    (top,bottom), = colored_runs(bar)
    nlevels = len(ticks)-1
    palette = [bar[round(bottom-(i+.5)*(bottom-top)/nlevels)] for i in range(nlevels)]
    distinct,freq = np.unique(bar[top:bottom],axis=0,return_counts=True)
    if set(map(tuple,distinct[freq>50]))!=set(map(tuple,palette)) or len(set(map(tuple,palette)))!=nlevels:
        raise ValueError(f"The labeled intervals differ from the color count in Figure {figure}")
    _,xs = np.nonzero(np.ptp(array[top:bottom:17,:bar_start-10].astype(np.int16),axis=2)>15)
    left,right = int(xs.min()),int(xs.max())
    if not (170<left<250 and 1890<right<1930 and 55<=top<=80 and 1560<bottom<1600):
        raise ValueError(f"Unexpected plot coordinates in Figure {figure}")
    # All appendix vertical axes label steps of two. Measure the numeral centers separately
    # from the plot and legend, including layouts where the highest tick sits below the top.
    digits = array[top-30:bottom+31,left-85:left-18].max(axis=2)<90
    occupied = np.flatnonzero(digits.sum(axis=1)>2)
    glyphs = [g for g in np.split(occupied,np.flatnonzero(np.diff(occupied)>2)+1) if len(g)>6]
    centers = np.array([float(g[0]+g[-1])/2+top-30 for g in glyphs])
    step = np.median(np.diff(centers))
    measured_max = 2*(centers[-1]-top)/step
    if (len(glyphs)!=maximum//2+1 or abs(measured_max-maximum)>.09 or max(abs(np.diff(centers)-step))>2.1):
        raise ValueError(f"The y-axis numerals in Figure {figure} imply a different caption range: {measured_max}")
    for m in range(maximum+1):
        y = int(np.clip(round(bottom-1-m*(bottom-1-top)/maximum),top+5,bottom-6))
        for n in range(1,6):
            x = int(np.clip(round(left+(n-1)*(right-left)/4),left+5,right-5))
            # Expand only when an overprinted contour or label obscures the nearest pixels.
            for radius in (4,9,15,25):
                patch = array[max(top,y-radius):min(bottom,y+radius+1),max(left,x-radius):min(right+1,x+radius+1)]
                counts = [int((patch==c).all(axis=2).sum()) for c in palette]
                relevant = np.flatnonzero(counts)
                if sum(counts)>=12:
                    break
            if sum(counts)<12 or int(relevant[-1])-int(relevant[0])>1:
                raise ValueError(f"Ambiguous printed contour in Figure {figure} at ({n}, {m})")
            low,high = int(relevant[0]),int(relevant[-1])
            yield dict(figure=figure,dataset=dataset,encoder="dino" if figure<24 else "clip_rn50",
                       max_captions=maximum,images_per_class=n,captions_per_class=m,
                       tick_low_pct=ticks[low],tick_high_pct=ticks[high+1],lowest_band=low,highest_band=high,
                       x_pixel=x,y_pixel=y,radius=radius,matching_pixels=sum(counts))


def samples(array, figure):
    _, encoder, ticks = PANELS[figure]
    if array.shape != (1800,2400,3):
        raise ValueError("Unexpected size for a v1 Oxford Pets contour panel")
    # Plot spines are x=189,1920 and y=62,1595. Both eight-band legends share these y bounds.
    bar = array[:,2065]
    palette = [bar[round(1594-(i+.5)*1531/8)] for i in range(8)]
    if len(set(map(tuple,palette)))!=8:
        raise ValueError("The Oxford Pets color bar must contain eight distinct bands")
    for m in range(6):
        y = int(np.clip(round(1595-m*1533/5),68,1589))
        for n in range(1,6):
            x = int(np.clip(round(189+(n-1)*1731/4),195,1914))
            patch = array[y-4:y+5,x-4:x+5]
            counts = [int((patch==c).all(axis=2).sum()) for c in palette]
            if sum(counts)<50 or sum(v>0 for v in counts)!=1:
                raise ValueError(f"Indeterminate printed band in Figure {figure} at {n} images and {m} captions")
            band = int(np.argmax(counts))
            yield dict(figure=figure,encoder=encoder,images_per_class=n,captions_per_class=m,
                       tick_low_pct=ticks[band],tick_high_pct=ticks[band+1],band=band,
                       x_pixel=x,y_pixel=y,matching_pixels=counts[band])


def extract(pdf, output, appendix=False):
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp)/"panel"
        first,last = ("49","51") if appendix else ("11","11")
        subprocess.run(["pdfimages","-f",first,"-l",last,"-png",str(pdf),str(prefix)],check=True)
        rows = []
        for fig in (APPENDIX if appendix else PANELS):
            index = 2*(fig-16) if appendix else PANELS[fig][0]
            with Image.open(prefix.with_name(f"panel-{index:03}.png")) as im:
                collect = appendix_samples if appendix else samples
                rows.extend(collect(np.asarray(im.convert("RGB")),fig))
    from .common import atomic_write
    def write(target):
        with target.open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    atomic_write(output,write)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--appendix",action="store_true",help="Extract Figures 16–31 on pages 49–51")
    args = parser.parse_args()
    extract(args.pdf,args.output,args.appendix)
