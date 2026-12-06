"""Identify the 15 displayed JPEGs and the colored test regions in v1 Figures 41–43."""
import argparse
import base64
import csv
import hashlib
import json
import math
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from .common import VISION, file_hash


FIGURES = {41:("oxford_pets","images",("Russian Blue","Abyssinian")),
           42:("dtd","images",("knitted","cobwebbed")),
           43:("oxford_flowers","jpg",("ball moss","passion flower"))}
LINK = "{http://www.w3.org/1999/xlink}href"
NUMBERS = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
COLORS = ((155,217,227),(246,163,196))


def coordinates(element, points):
    a,b,c,d,x0,y0 = map(float,NUMBERS.findall(element.attrib["transform"]))
    return [(a*x+c*y+x0,b*x+d*y+y0) for x,y in points]


def reference_page(pdf, page, tmp):
    svg = tmp/f"page-{page}.svg"
    subprocess.run(["pdftocairo","-f",str(page),"-l",str(page),"-svg",str(pdf),str(svg)],check=True)
    root = ET.parse(svg)
    images, locations, boxes = {}, [], []
    for node in root.iter():
        link = node.get(LINK,"")
        if node.tag.endswith("}image") and link.startswith("data:image/jpeg;base64,"):
            images[node.attrib["id"]] = (hashlib.sha256(base64.b64decode(link.partition(",")[2])).hexdigest(),
                                         int(node.attrib["width"]),int(node.attrib["height"]))
        if node.tag.endswith("}use") and link[1:] in images:
            sha,width,height = images[link[1:]]
            bounds = coordinates(node,[(0,0),(width,height)])
            locations.append((sha,*bounds[0],*bounds[1]))
        if node.get("stroke","").startswith("rgb(93.333") and node.tag.endswith("}path"):
            values = list(map(float,NUMBERS.findall(node.attrib["d"].split("Z")[0])))
            points = coordinates(node,zip(values[::2],values[1::2]))
            xs,ys = zip(*points)
            if max(xs)-min(xs)>30 and max(ys)-min(ys)>30:
                boxes.append(((max(xs)+min(xs))/2,(max(ys)+min(ys))/2))
    # Render the vector backgrounds with only photography removed, leaving borders and legends intact.
    vector = tmp/f"vector-{page}.pdf"
    raster = tmp/f"regions-{page}"
    subprocess.run(["gs","-q","-dBATCH","-dNOPAUSE","-sDEVICE=pdfwrite","-dFILTERIMAGE",
                    f"-dFirstPage={page}",f"-dLastPage={page}",f"-sOutputFile={vector}",str(pdf)],check=True)
    subprocess.run(["pdftoppm","-r","144","-png","-singlefile",str(vector),str(raster)],check=True)
    with Image.open(raster.with_suffix(".png")) as image:
        backdrop = image.convert("RGB")
    page_width = float(root.getroot().attrib["width"].removesuffix("pt"))
    scale = backdrop.width/page_width
    observations = {}
    for x,y in boxes:
        inside = [sha for sha,x0,y0,x1,y1 in locations if x0<=x<=x1 and y0<=y<=y1]
        if len(inside)!=1:
            raise ValueError("Cannot identify the single JPEG within a red test border")
        samples = [backdrop.getpixel((round(x*scale)+dx,round(y*scale)+dy)) for dx in (-2,0,2) for dy in (-2,0,2)]
        region = min(range(2),key=lambda i:sum(math.dist(c,COLORS[i]) for c in samples))
        if max(math.dist(c,COLORS[region]) for c in samples)>10:
            raise ValueError("Test-image center has an ambiguous vector decision region")
        observations.setdefault(inside[0],[]).append((x,region))
    if any(len(v)!=2 for v in observations.values()) or len(observations)!=(2 if page==61 else 1):
        raise ValueError("Expected one red-bordered photo in each decision panel")
    return {a for a,_,_ in images.values()}, {k:tuple(region for _,region in sorted(v)) for k,v in observations.items()}


def extract(pdf, output):
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        rendered = {page:reference_page(pdf,page,Path(directory)) for page in (61,62)}
    for figure,(dataset,folder,pair) in FIGURES.items():
        jpeg_ids,region = rendered[62 if figure==43 else 61]
        data = VISION/"data"/dataset
        classes = {c.lower():c for c in pair}
        splits = json.loads(next(data.glob("split_zhou*.json")).read_text())
        supports = []
        for seed in (1,2,3):
            entries = json.loads((VISION/"indices"/dataset/f"shot_2-seed_{seed}.json").read_text())
            supports.append({r["impath"].removeprefix("./data/") for r in entries["train"]["data"]})
        matched = []
        for split,entries in splits.items():
            for filename,label,name in entries:
                classname = classes.get(name.lower().replace("_"," "))
                if classname is None:
                    continue
                path = data/folder/filename
                digest = file_hash(path)
                if digest not in jpeg_ids:
                    continue
                rel = path.relative_to(VISION/"data").as_posix()
                roles = region.get(digest)
                if (roles is not None)!=(split=="test") or split not in ("train","test"):
                    raise ValueError(f"Printed role disagrees with the official split for {path}")
                matched.append(dict(figure=figure,dataset=dataset,paper_role="test" if roles else "train",file=rel,label=label,
                                    classname=classname,jpeg_sha256=digest,**{f"seed_{i}_support":int(rel in s) for i,s in enumerate(supports,1)},
                                    paper_image_only=pair[roles[0]] if roles else "",paper_uml=pair[roles[1]] if roles else ""))
        if (len(matched)!=5 or len({r["jpeg_sha256"] for r in matched})!=5 or sum(r["paper_role"]=="test" for r in matched)!=1
                or any(sum(r["classname"]==c and r["paper_role"]=="train" for r in matched)!=2 for c in pair)):
            raise ValueError(f"Expected one test and four distinct support JPEGs in Figure {figure}")
        rows.extend(sorted(matched,key=lambda r:(r["paper_role"],r["file"])))
    with output.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    extract(args.pdf,args.output)
