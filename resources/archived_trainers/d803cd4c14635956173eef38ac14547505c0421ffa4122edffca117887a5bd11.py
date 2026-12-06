"""Index real RGB images for the Figure 7 runs and keep image identity independent of the model."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from .common import DOWNLOADS, OUT, atomic_write, file_hash, run_lock, save_json, status
from .report import write_csv


BASE = OUT/"bert-vision"


def supplemental(dest):
    from . import shift_assets, shift_features
    support = OUT/"imagenet-shifts/dino/supplemental"
    target = OUT/"imagenet-shifts/features/imagenetv2/clip_vit_b16"
    source_meta = json.loads((support/"summary.json").read_text())
    target_meta = json.loads((target/"summary.json").read_text())
    if (any(file_hash(support/n)!=source_meta["files"][n] for n in ("pool.csv","splits.json"))
            or file_hash(target/"images.csv")!=target_meta["files"]["images.csv"]):
        raise ValueError("The independent source pool or matched-frequency test roster changed")
    val = set(json.loads((support/"splits.json").read_text())["1/1/val"])
    source = {r["member"]:r for r in csv.DictReader((support/"pool.csv").read_text().splitlines()) if r["representative"]=="True"}
    matched = {r["path"]:r for r in csv.DictReader((target/"images.csv").read_text().splitlines())}
    rows = []

    def package(path):
        with path.open("wb") as output:
            for archive in ("v2_threshold","v2_top","imagenetv2"):
                for name,label,blob in shift_features.images(shift_assets.archive(archive),"imagenetv2",{}):
                    if archive=="imagenetv2":
                        reference = matched[name]
                        key,part,y = Path(name).stem,"test",int(reference["imagenet_class"])
                    else:
                        reference = source.get(name)
                        if not reference or reference["source"]!=archive:
                            continue
                        key = reference["candidate"]
                        part,y = ("val" if key in val else "train"),int(reference["class"])
                    sha = hashlib.sha256(blob).hexdigest()
                    if y!=label or sha!=reference["sha256"]:
                        raise ValueError(f"Official source image changed at {name}")
                    rows.append(dict(split=part,id=key,label=label,path=name,offset=output.tell(),length=len(blob),sha256=sha))
                    output.write(blob)
    atomic_write(dest/"images.bin",package)
    counts = Counter(r["split"] for r in rows)
    if (len({r["id"] for r in rows})!=len(rows) or counts!={"train":9673,"val":993,"test":10000}
            or len({r["label"] for r in rows if r["split"]=="train"})!=1000):
        raise ValueError("Independent source and target image populations differ from their audited rosters")
    train = {r["sha256"] for r in rows if r["split"]=="train"}
    if any(r["sha256"] in train for r in rows if r["split"]!="train"):
        raise ValueError("Source training bytes repeat in a held-out split")
    return rows, dict(source_pool=file_hash(support/"pool.csv"),validation_roster=file_hash(support/"splits.json"),
                      target_roster=file_hash(target/"images.csv"),archive_sha256=file_hash(dest/"images.bin"))


def original(image_root):
    root = Path(image_root).resolve()
    roster = DOWNLOADS/"split_ImageNet.json"
    if file_hash(roster)!="accbb6dbe68d6bf347ff55e9bd82423b6a491854b85d7a2b7124ea246dc23404":
        raise ValueError("The released full ImageNet train, validation and test roster differs")
    parts = json.loads(roster.read_text())
    rows = []
    for part, items in parts.items():
        for name,label,_ in items:
            path = root/name
            if part=="test" and not path.is_file():
                path = root/"val"/Path(name).name
            if not path.is_file():
                raise FileNotFoundError(f"Figure 7 on original ImageNet requires the local source image {root/name}")
            rows.append(dict(split=part,id=name,label=label,path=str(path.relative_to(root)),offset=0,
                             length=path.stat().st_size,sha256=file_hash(path)))
    counts = Counter(r["split"] for r in rows)
    if counts["train"]+counts["val"]!=1281167 or counts["test"]!=50000 or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Incomplete original ILSVRC2012 training or evaluation set")
    return rows, dict(root=str(root),official_roster=file_hash(roster))


def prepare(source,image_root=None):
    dest = BASE/source/"inputs"
    with run_lock(dest):
        marker = dest/"summary.json"
        if marker.is_file():
            meta = json.loads(marker.read_text())
            if (meta["source"]==source and meta["roster_sha256"]==file_hash(dest/"images.csv")
                    and meta["implementation"]==file_hash(Path(__file__))
                    and ((source=="supplemental" and meta["inputs"]["archive_sha256"]==file_hash(dest/"images.bin"))
                         or (source=="imagenet" and image_root and meta["inputs"]["root"]==str(Path(image_root).resolve())))):
                return meta
        if source=="imagenet" and not image_root:
            raise ValueError("Supply the local ILSVRC image directory with train and val subdirectories")
        rows,inputs = supplemental(dest) if source=="supplemental" else original(image_root)
        write_csv(dest/"images.csv",rows,list(rows[0]))
        meta = dict(source=source,inputs=inputs,counts=dict(Counter(r["split"] for r in rows)),
                    roster_sha256=file_hash(dest/"images.csv"),implementation=file_hash(Path(__file__)))
        save_json(marker,meta)
        status(f"Figure 7 {source} RGB images: {meta['counts']}")
        return meta


class Images:
    def __init__(self, directory, meta, rows, transform):
        self.directory, self.meta, self.rows, self.transform = directory,meta,rows,transform
        self.stream = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row = self.rows[index]
        if self.meta["source"]=="supplemental":
            if self.stream is None:
                self.stream = (self.directory/"images.bin").open("rb")
            self.stream.seek(int(row["offset"]))
            data = self.stream.read(int(row["length"]))
        else:
            data = (Path(self.meta["inputs"]["root"])/row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest()!=row["sha256"]:
            raise ValueError(f"Figure 7 input bytes differ at {row['id']}")
        with Image.open(io.BytesIO(data)) as im:
            return self.transform(im.convert("RGB")),int(row["label"])
