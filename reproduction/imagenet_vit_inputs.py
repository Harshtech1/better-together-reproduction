"""Audit the public ViT-B/16 training roster before using it for Table 23."""
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .assets import download
from .common import DOWNLOADS, OUT, VISION, atomic_write, file_hash, run_lock, save_json, save_tensor, status
from .imagenet_embeddings import support_rosters
from .report import write_csv


SOURCES = Path(__file__).with_name("imagenet_vit_sources.json")
RAW = DOWNLOADS / "imagenet-vitb16"
DEST = OUT / "imagenet-vitb16"
SHOTS = (1, 2, 4, 8, 16)
SEEDS = (1, 2, 3)


def parquet_classes(paths):
    """A label can span row groups or files. Keep at most one unfinished class."""
    import pyarrow.parquet as pq

    previous, chunks = None, []
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["label", "clip_features"]):
            labels = batch.column(0).to_numpy()
            column = batch.column(1)
            offsets = column.offsets.to_numpy()
            if not np.all(np.diff(offsets) == 512):
                raise ValueError("ViT-B/16 requires a 512-dimensional projected feature")
            vectors = column.values.to_numpy()[offsets[0]:offsets[-1]].reshape(-1, 512)
            cuts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
            for start, end in zip(cuts[:-1], cuts[1:], strict=True):
                label = int(labels[start])
                if previous is not None and previous != label:
                    if label != previous + 1:
                        raise ValueError("The image release has noncontiguous class blocks")
                    yield previous, torch.from_numpy(np.concatenate(chunks))
                    chunks = []
                previous = label
                chunks.append(vectors[start:end])
    if chunks:
        yield previous, torch.from_numpy(np.concatenate(chunks))


def ordered_names(paths):
    # The candidate collation places digit continuations before the filename extension.
    # An independent source with named eight-shot samples tests this inference below.
    return sorted(paths, key=lambda p: Path(p).name.replace(".", "").casefold())


def requested(meta):
    names, seen = defaultdict(set), {}
    for k, seed in itertools.product(SHOTS, SEEDS):
        path = VISION / f"indices/imagenet/shot_{k}-seed_{seed}.json"
        split = json.loads(path.read_text())
        for part in ("train", "val"):
            records = []
            for ix, r in zip(split[part]["indices"], split[part]["data"], strict=True):
                name = r["impath"].split("/images/")[-1]
                if meta[part][ix] != [name, r["label"], r["classname"]]:
                    raise ValueError("Mismatch between the published filename and split index")
                names[r["label"]].add(name)
                records.append(name)
            if len(records) != 1000 * (k if part == "train" else min(k, 4)) or len(set(records)) != len(records):
                raise ValueError("Unexpected number of source names in a Table 23 split")
            seen[f"{k}/{seed}/{part}"] = records
    return names, seen


def anchors():
    vectors = []
    expected = torch.arange(1000).repeat_interleave(8)
    for seed in SEEDS:
        base = RAW / "tarp"
        labels = torch.load(base / f"seed{seed}_clip_values_8shots.pt", weights_only=True, map_location="cpu")
        if labels.shape != (80000, 1000):
            raise ValueError("Unexpected TARP label dimensions")
        for view in labels.reshape(10, 8000, 1000):
            if torch.count_nonzero(view) != 8000 or not torch.all(view.gather(1, expected[:, None]) == 1):
                raise ValueError("Unexpected source class or view order in a named TARP cache")
        del labels
        x = torch.load(base / f"seed{seed}_clip_keys_8shots.pt", weights_only=True, map_location="cpu")
        if x.shape != (512, 80000):
            raise ValueError("Unexpected TARP ViT-B/16 support dimensions")
        vectors.append(F.normalize(x.T.reshape(10, 1000, 8, 512).float().mean(0), dim=-1))
    return torch.cat(vectors, dim=1)


def secondary_test(ordered, tarp):
    import pyarrow.parquet as pq

    path = next((RAW / "clip_vit_b16").glob("validation-*.parquet"))
    source = pq.read_table(path, columns=["label", "clip_features"]).combine_chunks()
    numerical = sorted(ordered, key=lambda r: Path(r[0]).name)
    source_labels = source["label"].to_numpy()
    if not np.array_equal(source_labels, [r[1] for r in numerical]):
        raise ValueError("The published evaluation labels differ from the canonical validation filenames")
    index = {r[0]:i for i,r in enumerate(numerical)}
    values = source["clip_features"].combine_chunks().values.to_numpy().reshape(50000, 512)
    independent = torch.from_numpy(values[[index[r[0]] for r in ordered]])
    if not torch.allclose(independent.norm(dim=1), torch.ones(50000), atol=2e-5):
        raise ValueError("Invalid independent ViT-B/16 features")
    similarity = torch.bmm(tarp.reshape(1000, 50, 512), independent.reshape(1000, 50, 512).transpose(1, 2))
    positions = torch.arange(50)[None, :]
    agreement = (similarity.argmax(1)==positions) & (similarity.argmax(2)==positions)
    return independent, dict(matched_labels=len(ordered), mutual_within_class=int(agreement.sum()),
                             median_cosine=float(similarity.diagonal(dim1=1, dim2=2).median()))


def run(fetch=False):
    torch.set_num_threads(2)
    folder = DEST / "inputs"
    with run_lock(folder):
        spec = json.loads(SOURCES.read_text())
        for name, row in spec["files"].items():
            path = RAW / name
            if fetch and not path.is_file():
                atomic_write(path, lambda tmp: download(row["url"], tmp))
            if file_hash(path) != row["sha256"]:
                raise ValueError(f"Changed source at {path}")
        meta_path = DOWNLOADS / "split_ImageNet.json"
        split_source = Path(__file__).with_name("imagenet_embedding_sources.json")
        split_ref = json.loads(split_source.read_text())["files"]["split_ImageNet.json"]
        if fetch and not meta_path.is_file():
            atomic_write(meta_path, lambda tmp: download(split_ref["url"], tmp))
        if file_hash(meta_path) != split_ref["sha256"]:
            raise ValueError("The original ImageNet partitions changed")
        marker = folder / "summary.json"
        if marker.is_file():
            old = json.loads(marker.read_text())
            if (old["source_sha256"] == file_hash(SOURCES) and old["partitions_sha256"] == file_hash(meta_path)
                    and old["implementation_sha256"] == file_hash(Path(__file__))
                    and all(file_hash(folder/p) == h for p,h in old["files"].items())):
                return
        meta = json.loads(meta_path.read_text())
        wanted, splits = requested(meta)
        named_rosters = support_rosters(meta)
        names = defaultdict(list)
        for name, label, _ in itertools.chain(meta["train"], meta["val"]):
            names[label].append(name)
        control = anchors()
        paths, tensors, labels, audit = [], [], [], []
        source_files = sorted((RAW / "clip_vit_b16").glob("train-*.parquet"))
        if len(source_files) != 6:
            raise ValueError("Expected six image feature shards")
        for c, vectors in parquet_classes(source_files):
            roster = ordered_names(names[c])
            if len(vectors) != len(roster) or not torch.allclose(vectors.norm(dim=1), torch.ones(len(roster)), atol=2e-5):
                raise ValueError(f"ViT-B/16 class {c} has incorrect counts or normalization")
            positions = {name: i for i, name in enumerate(roster)}
            chosen = sorted(wanted[c])
            paths.extend(chosen)
            tensors.append(vectors[[positions[name] for name in chosen]])
            labels.extend([c] * len(chosen))
            scores = vectors @ control[c].T
            values, top = scores.topk(2, dim=0)
            known = [p for seed in SEEDS for p in named_rosters[8, seed][c]]
            for j, name in enumerate(known):
                nearest = int(top[0, j])
                margin = float(values[0, j] - values[1, j])
                audit.append(dict(label=c, seed=1+j//8, filename=name, inferred=positions[name], nearest=nearest,
                                  cosine=float(values[0, j]), inferred_cosine=float(scores[positions[name],j]), margin=margin,
                                  high_confidence=float(values[0, j]) > .90 and margin > .02, agreement=nearest==positions[name]))
        if len(audit) != 24000 or len(paths) != len(set(paths)) or set(labels) != set(range(1000)):
            raise ValueError("Incomplete validation anchor set or few-shot training roster")
        test_names = sorted((r for r in meta["test"]), key=lambda r:(r[1],r[0]))
        test_x = torch.load(RAW / "tarp/seed1_test_clip_f.pt", weights_only=True, map_location="cpu").float()
        test_y = torch.load(RAW / "tarp/seed1_test_clip_l.pt", weights_only=True, map_location="cpu")
        if (test_x.shape != (50000, 512) or not torch.equal(test_y, torch.tensor([r[1] for r in test_names]))
                or not torch.all(test_y.bincount()==50) or not torch.isfinite(test_x).all()
                or set(paths).intersection(r[0] for r in test_names)):
            raise ValueError("TARP evaluation features disagree with the original held-out class roster")
        test_x = F.normalize(test_x)
        independent, test_check = secondary_test(test_names, test_x)
        evidence = {}
        for seed in SEEDS:
            rows = [r for r in audit if r["seed"]==seed]
            confident = [r for r in rows if r["high_confidence"]]
            evidence[seed] = dict(checked=len(rows), high_confidence=len(confident), agreements=sum(r["agreement"] for r in confident),
                                  all_agreements=sum(r["agreement"] for r in rows))
        write_csv(folder / "anchors.csv", audit, list(audit[0]))
        save_json(folder / "splits.json", splits)
        save_tensor(folder / "features.pt", dict(support=torch.cat(tensors), paths=paths, y=torch.tensor(labels),
                    test_x=test_x, test_y=test_y, test_paths=[r[0] for r in test_names], second_test=independent))
        files = ("features.pt", "anchors.csv", "splits.json")
        save_json(folder / "summary.json", dict(
            source_sha256=file_hash(SOURCES), partitions_sha256=file_hash(meta_path), implementation_sha256=file_hash(Path(__file__)),
            training_images=1281167, classes=1000, distinct_requested_images=len(paths), target_test=50000,
            anchors=evidence, test_correspondence=test_check,
            exploratory="The first 166 classes of seed 1 informed the filename collation and confidence threshold.",
            support_protocol="Inferred filename order within each class, 256-pixel source preprocessing and unit-normalized features.",
            files={name:file_hash(folder/name) for name in files},
        ))
        status(f"Checked 24000 named anchors across 1000 classes: {evidence}")
