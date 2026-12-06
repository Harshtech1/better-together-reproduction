"""Extract the four full-data vision fine-tuning tables on pages 36 and 37 of the v1 PDF."""
import argparse
import csv
import re
import statistics
import subprocess
from pathlib import Path


TABLES = {6:"dino_b16", 7:"dino_b8", 8:"dinov2_s14", 9:"dinov2_b14"}
COLUMNS = ("stanford_cars","sun397","fgvc_aircraft","dtd","ucf101","food101","oxford_pets","oxford_flowers","caltech101")
METHODS = {"Unimodal":"unimodal","Ours":"uml","Ours (init)":"uml_init"}


def extract(pdf, output):
    pages = subprocess.check_output(["pdftotext","-f","36","-l","37","-layout",str(pdf),"-"],text=True)
    rows, table = [], None
    for line in pages.splitlines():
        header = re.match(r"\s*Table (\d+):", line)
        if header:
            table = int(header.group(1))
        row = re.fullmatch(r"\s*(Unimodal|Ours \(init\)|Ours)\s+([\d.\s]+)", line)
        if row and table in TABLES:
            values = row.group(2).split()
            if len(values)!=10 or abs(statistics.mean(map(float,values[:9]))-float(values[-1]))>.011:
                raise ValueError(f"Unexpected full-tuning row in Table {table}")
            rows.append(dict(table=table,backbone=TABLES[table],method=METHODS[row.group(1)],
                             **dict(zip((*COLUMNS,"published_mean"),values,strict=True))))
    if len(rows)!=12 or {(r["table"],r["method"]) for r in rows}!={(t,m) for t in TABLES for m in METHODS.values()}:
        raise ValueError("The four published three-method tuning tables are incomplete")
    with output.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    extract(args.pdf,args.output)
