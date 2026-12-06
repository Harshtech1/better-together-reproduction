"""Match MultiBench sentiment segments to the CMU-MOSEI authors' original recording splits."""
import ast
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from .assets import AFFECT, AFFECT_SHA, download
from .common import DOWNLOADS, MULTI, OUT, file_hash, run_lock, save_json
from .report import write_csv


REVISION = "4f2eadcd7e7b9e20e83b868cdad385b41830285c"
URL = ("https://raw.githubusercontent.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/" + REVISION +
       "/mmsdk/mmdatasdk/dataset/standard_datasets/CMU_MOSEI/cmu_mosei_std_folds.py")
SHA256 = "4e13a2f538cf02ab56144eb2a91ca48a4024ce64faaae790ab9ff1c3f399b473"
FILE = DOWNLOADS / "cmu-mosei-standard-folds-4f2eadc.txt"
PARTS = ("train", "valid", "test")


def folds():
    if not FILE.is_file():
        download(URL, FILE)
    if file_hash(FILE) != SHA256:
        raise ValueError("The downloaded CMU-MOSEI recording split differs from the pinned release")
    result = {}
    for assignment in ast.parse(FILE.read_text()).body:
        name = assignment.targets[0].id
        values = ast.literal_eval(assignment.value)
        if name not in {"standard_" + p + "_fold" for p in PARTS} or len(values) != len(set(values)):
            raise ValueError("Unexpected file structure in the CMU-MOSEI split")
        result[name.split("_")[1]] = set(values)
    if set(result) != set(PARTS) or sum(map(len, result.values())) != len(set.union(*result.values())):
        raise ValueError("CMU-MOSEI contains duplicate recording IDs across official splits")
    return result


def run():
    dest = OUT / "table1-paired/mosei/source-splits"
    archive = MULTI / "data_files" / AFFECT["mosei"][0]
    official = folds()
    identity = dict(folds=SHA256, data=file_hash(archive), implementation=file_hash(Path(__file__)))
    if identity["data"] != AFFECT_SHA["mosei"]:
        raise ValueError("Unexpected MultiBench CMU-MOSEI archive")
    with run_lock(dest):
        marker = dest / "summary.json"
        if marker.is_file():
            previous = json.loads(marker.read_text())
            if previous["identity"] == identity and all(file_hash(dest / f) == h for f, h in previous["files"].items()):
                return previous
        with archive.open("rb") as stream:
            data = pickle.load(stream)
        counts, segments = [], []
        memberships = {video: p for p, videos in official.items() for video in videos}
        released = {p: Counter() for p in PARTS}
        for part in PARTS:
            retained, represented = set(), set()
            numeric_segments = kept = positive = unlisted = different_fold = 0
            data_part = data.pop(part)
            for i, (raw, words, label) in enumerate(zip(data_part["id"], data_part["text"], data_part["labels"], strict=True)):
                fields = [v.decode() if isinstance(v, bytes) else str(v) for v in np.asarray(raw).reshape(-1)]
                name, start, end = fields
                bounds = np.array([start, end], dtype=float)
                if not name or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                    raise ValueError(f"An original {part} segment has an empty recording ID or invalid time interval")
                official_part = memberships.get(name, "unlisted")
                released[part][name] += 1
                keep = bool(words.sum() != 0)
                binary = int(np.asarray(label).item() >= 0)
                represented.add(name)
                if keep:
                    retained.add(name)
                    numeric_segments += name.isdigit()
                    positive += binary
                    kept += 1
                    unlisted += official_part == "unlisted"
                    different_fold += official_part not in (part, "unlisted")
                segments.append(dict(split=part, official_split=official_part, release_index=i, source_id=name, start=start, end=end,
                                     segment_id="|".join(fields), retained=int(keep), label=binary))
            counts.append(dict(split=part, official_recordings=len(official[part]), released_recordings=len(represented),
                               retained_recordings=len(retained), released_segments=len(data_part["id"]), retained_segments=kept,
                               retained_positive=positive, retained_negative=kept-positive, numeric_id_segments=numeric_segments,
                               retained_unlisted_segments=unlisted, retained_other_fold_segments=different_fold))
        videos = [dict(source_id=name, official_split=memberships.get(name, "unlisted"),
                       **{p+"_segments":released[p][name] for p in PARTS})
                  for name in sorted(set(memberships).union(*released.values()))]
        files = {}
        for name, data_rows in (("all-segments.csv", segments), ("split-counts.csv", counts), ("recordings.csv", videos)):
            write_csv(dest / name, data_rows, list(data_rows[0]))
            files[name] = file_hash(dest / name)
        result = dict(identity=identity, official_url=URL, splits=counts, files=files,
                      released_recordings_crossing_splits=sum(sum(r[p+"_segments"] > 0 for p in PARTS) > 1 for r in videos))
        save_json(marker, result)
        return result
