"""Read the plotted points in v1 Figures 32–35 using the vector paths and labelled grid lines."""
import argparse
import csv
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


SHOTS = (1, 2, 4, 8, 16)
TEXT_SHOTS = (0, 1, 2, 5, 7, 10, 12, 15)
COUNT_Y_TICKS = ((34, 36, 38, 40, 42), (48, 50, 52), (58, 59, 60, 61), (63, 64, 65, 66), (67.5, 68, 68.5, 69))
GREEN, GOLD, RED, CYAN = (167,205,101), (241,201,101), (230,81,76), (109,201,215)


def panels(svg, count, colors=(GREEN, GOLD, RED, CYAN)):
    groups = defaultdict(list)
    for path in ET.parse(svg).iter("{http://www.w3.org/2000/svg}path"):
        if path.get("transform") and path.get("stroke"):
            groups[path.get("transform")].append(path)
    result = []
    for paths in groups.values():
        curves, horizontal, vertical = {}, [], []
        for p in paths:
            drawing = p.get("d", "")
            if not re.fullmatch(r"\s*M [\d. -]+(?:L [\d. -]+)+\s*", drawing):
                continue
            values = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", drawing)))
            x, y = values[::2], values[1::2]
            if p.get("stroke-dasharray") and len(x) == 2:
                if y[0] == y[1]:
                    horizontal.append(y[0])
                if x[0] == x[1]:
                    vertical.append(x[0])
            elif len(x) == count and all(a < b for a, b in zip(x, x[1:])):
                rgb = tuple(round(float(c)*255/100) for c in re.findall(r"([\d.]+)%", p.get("stroke")))
                if rgb in colors:
                    if rgb in curves:
                        raise ValueError(f"Multiple curves with color {rgb} in one panel")
                    curves[rgb] = (x,y)
        if curves:
            ticks = sorted(set(vertical))
            for x, _ in curves.values():
                if len(ticks) != count or max(abs(a-b) for a,b in zip(x,ticks)) > .03:
                    raise ValueError("Curve vertices do not coincide with the labelled horizontal-axis ticks")
            result.append((sorted(set(horizontal)), curves))
    return result


def calibrate(pixels, ticks, points):
    if len(pixels) != len(ticks):
        raise ValueError("Unexpected number of labelled vertical-axis ticks")
    slope = (ticks[-1]-ticks[0]) / (pixels[-1]-pixels[0])
    def accuracy(y):
        return ticks[0] + (y-pixels[0])*slope
    if any(abs(accuracy(y)-value) > .01 for y,value in zip(pixels,ticks)):
        raise ValueError("Vector grid disagrees with the printed axis labels")
    return [round(accuracy(y), 2) for y in points]


def extract(pdf, output):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for page, count in ((53, len(SHOTS)), (54, len(TEXT_SHOTS))):
            svg = Path(tmp)/f"{page}.svg"
            subprocess.run(["pdftocairo", "-f", str(page), "-l", str(page), "-svg", str(pdf), str(svg)], check=True)
            plots = panels(svg, count)
            if len(plots) != (2 if page == 53 else 5):
                raise ValueError(f"Unexpected number of panels on v1 page {page}")
            for i, (pixels, curves) in enumerate(plots):
                figure = 33+i if page == 53 else 35
                ticks = tuple(range(35,71,5)) if page == 53 else COUNT_Y_TICKS[i]
                if page == 53:
                    method = ("uml", "uml_init")[i]
                    series = {GREEN: ("unimodal","none"), GOLD: (method,"vanilla"), RED: (method,"cupl")}
                else:
                    series = {GREEN: ("uml","count"), CYAN: ("uml_init","count")}
                if curves.keys() != series.keys():
                    raise ValueError(f"Unexpected curve colors in Figure {figure}")
                for color,(method,prompt) in series.items():
                    accuracy = calibrate(pixels, ticks, curves[color][1])
                    for j,value in enumerate(accuracy):
                        rows.append(dict(figure=figure, method=method, prompt=prompt, shots=SHOTS[j] if page==53 else SHOTS[i],
                                         text_shots="" if page==53 else TEXT_SHOTS[j], paper_plot_pct=f"{value:.2f}"))
    # The zero-text anchors in all three figures are also tabulated in v1 Table 24.
    anchors = dict(zip(SHOTS, (34.15,47.88,57.51,63.00,67.35)))
    for row in rows:
        if row["method"] == "unimodal" or row["text_shots"] == 0:
            if abs(float(row["paper_plot_pct"]) - anchors[row["shots"]]) > .02:
                raise ValueError("A digitized zero-text result differs from its published table entry")
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract_language_encoders(pdf, output):
    # These colors label the five legend entries of the vector graphic in v1 Figure 32.
    legend = {(67,170,139): "image_only", (249,65,68): "bert", (249,199,79): "gpt2",
              (145,190,109): "roberta", (248,150,30): "openllama"}
    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp) / "figure-32.svg"
        subprocess.run(["pdftocairo","-f","52","-l","52","-svg",str(pdf),str(svg)], check=True)
        (ticks, curves), = panels(svg, len(SHOTS), legend)
    if set(curves) != set(legend):
        raise ValueError("Figure 32 curves differ from the labelled legend")
    anchors = {"image_only": (34.15,47.88,57.51,63.00,67.35), "openllama": (41.79,53.15,60.89,65.82,69.19)}
    rows = []
    for color, name in legend.items():
        values = calibrate(ticks, tuple(range(35,71,5)), curves[color][1])
        if name in anchors and any(abs(a-b) > .02 for a,b in zip(values, anchors[name])):
            raise ValueError(f"Digitized {name} curve differs from Table 24")
        rows.extend(dict(encoder=name, shots=s, paper_plot_pct=f"{value:.2f}") for s,value in zip(SHOTS, values))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure32", action="store_true")
    args = parser.parse_args()
    (extract_language_encoders if args.figure32 else extract)(args.pdf, args.output)
