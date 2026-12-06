"""Validate public RN50 feature releases against the ImageNet-ESC benchmark metadata."""
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .assets import download
from .audio import class_maps
from .common import DOWNLOADS, OUT, VISION, atomic_write, file_hash, run_lock, save_json, save_tensor, status
from .report import write_csv


SOURCES = Path(__file__).with_name("imagenet_embedding_sources.json")
DEST = OUT / "imagenet-esc"


def inputs(fetch):
    spec = json.loads(SOURCES.read_text())
    for name, row in spec["files"].items():
        path = DOWNLOADS / name
        if fetch and not path.is_file():
            atomic_write(path, lambda dest: download(row["url"], dest))
        if not path.is_file() or file_hash(path) != row["sha256"]:
            raise ValueError(f"Missing or changed published input {name}")
    return spec


def tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def match_images(tarp, ezpc):
    """Match each row by cosine similarity in both directions within one synset."""
    score = F.normalize(tarp.float()) @ F.normalize(ezpc.float()).T
    best, idx = score.max(1)
    if (score.shape[0] != score.shape[1] or not torch.equal(score.argmax(0)[idx], torch.arange(len(idx)))
            or not torch.all(best >= .98)):
        raise ValueError("The two test feature releases do not uniquely identify the same images")
    return idx, best


def support_rosters(metadata):
    by_class = defaultdict(list)
    for name, label, _ in itertools.chain(metadata["train"], metadata["val"]):
        by_class[label].append(name)
    ordered = [sorted(by_class[i]) for i in range(1000)]
    if sum(map(len, ordered)) != 1281167 or any(len(paths) != len(set(paths)) for paths in ordered):
        raise ValueError("Incomplete or nonunique benchmark ImageNet training filenames")
    rosters = {}
    for shots, seed in itertools.product((8, 16), (1, 2, 3)):
        rng = random.Random(seed)
        rosters[shots,seed] = [rng.sample(paths, shots) for paths in ordered]
    return rosters


def support_features(shots, seed, rosters, classes):
    folder = DOWNLOADS / f"tarp/rn50/seed{seed}/imagenet"
    labels = tensor(folder / f"seed{seed}_clip_values_{shots}shots.pt")
    if labels.shape != (10*shots*1000, 1000):
        raise ValueError("Expected ten views per source image")
    for view in labels.split(shots*1000):
        expected = torch.arange(1000).repeat_interleave(shots)
        if (not torch.all(view.gather(1, expected[:, None]) == 1) or torch.count_nonzero(view) != len(expected)):
            raise ValueError("Support vectors disagree with the TARP class and view ordering")
    del labels
    keys = tensor(folder / f"seed{seed}_clip_keys_{shots}shots.pt")
    if keys.shape != (1024, 10*shots*1000):
        raise ValueError("Unexpected TARP feature dimensions")
    # The publisher stores view-major rows. Keep one observation per source image.
    views = keys.T.reshape(10, 1000, shots, 1024)[:, classes].float()
    norms = views.norm(dim=-1)
    if not torch.isfinite(norms).all() or (norms-1).abs().max() > .002:
        raise ValueError("Invalid normalized TARP image embeddings")
    return F.normalize(views.mean(0), dim=-1).reshape(-1, 1024), [p for c in classes for p in rosters[c]]


def check_splits(meta, names, classes):
    public = set(names)
    rows = []
    for shot, seed in itertools.product((1, 2, 4), range(1, 6)):
        path = VISION / "indices/imagenet" / f"shot_{shot}-seed_{seed}.json"
        original = json.loads(path.read_text())
        for part in ("train", "val"):
            hits, count = 0, 0
            for index, row in zip(original[part]["indices"], original[part]["data"], strict=True):
                name = row["impath"].split("/images/")[-1]
                if meta[part][index] != [name, row["label"], row["classname"]]:
                    raise ValueError("The released benchmark index and full filename split disagree")
                if row["label"] in classes:
                    count += 1
                    hits += int(name in public)
            if count != shot * len(classes):
                raise ValueError("Unexpected number of benchmark support images")
            rows.append(dict(benchmark_seed=seed, shots=shot, split=part, rows=count, available=hits,
                             split_sha256=file_hash(path)))
    return rows


def repeated_support(rows, features):
    groups = defaultdict(list)
    occurrences = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["shots"],r["seed"],r["imagenet_class"]].append(i)
        occurrences[r["path"]].append(i)
    matches = []
    for name, indices in occurrences.items():
        for i,j in itertools.combinations(indices,2):
            row = rows[j]
            candidates = groups[row["shots"],row["seed"],row["imagenet_class"]]
            scores = features[candidates] @ features[i]
            rank = int((scores > scores[candidates.index(j)]).sum()) + 1
            matches.append(dict(path=name, first_cache_row=i, second_cache_row=j, cosine=float(features[i]@features[j]),
                                rank_within_class=rank, candidates=len(candidates)))
    return matches


@torch.inference_mode()
def prepare(fetch=False):
    with run_lock(DEST / "inputs"):
        spec = inputs(fetch)
        ezpc = DOWNLOADS / "ezpc/ImageNet/embeddings"
        tarp = DOWNLOADS / "tarp/rn50/seed1/imagenet"
        labels = tensor(ezpc / "test_ids.pt")
        test = tensor(ezpc / "RN50_test_embeddings.pt")
        tarp_labels = tensor(tarp / "seed1_test_clip_l.pt")
        tarp_test = tensor(tarp / "seed1_test_clip_f.pt")
        if (test.shape != (50000, 1024) or test.shape != tarp_test.shape or labels.shape != (50000,)
                or not torch.equal(tarp_labels, torch.arange(1000).repeat_interleave(50))
                or not torch.equal(labels.bincount(), torch.full((1000,), 50))):
            raise ValueError("Unexpected ImageNet held-out class membership")
        metadata = json.loads((DOWNLOADS / "split_ImageNet.json").read_text())
        ordered = sorted(metadata["test"], key=lambda r:r[0])
        if (len(ordered) != 50000 or len({r[0] for r in ordered}) != 50000 or
                [r[1] for r in ordered] != tarp_labels.tolist()):
            raise ValueError("ImageFolder class and filename ordering disagrees with the benchmark")
        by_class = torch.argsort(labels, stable=True).reshape(1000, 50)
        matched, cosines = [], []
        for label, indices in enumerate(by_class):
            idx, similarity = match_images(tarp_test[50*label:50*(label+1)], test[indices])
            matched.extend(indices[idx].tolist())
            cosines.extend(similarity.tolist())
        if len(set(matched)) != len(ordered):
            raise ValueError("A released test embedding maps to more than one filename")
        folder = DEST / "inputs"
        match_rows = [dict(path=r[0], label=r[1], tarp_row=i, ezpc_row=matched[i], cosine=cosines[i])
                      for i,r in enumerate(ordered)]
        write_csv(folder / "test-matches.csv", match_rows, list(match_rows[0]))
        # The extractor shuffles training rows and saves shared labels across backbones.
        # Diagnose labels independently with the release's own class-name prompts.
        text = tensor(ezpc / "RN50_classname_embs.pt").float()
        train_labels = tensor(ezpc / "train_ids.pt")
        train = torch.load(ezpc / "RN50_train_embeddings.pt", weights_only=True, map_location="cpu", mmap=True)
        if train.shape != (1281167, 1024) or train_labels.shape != (len(train),) or text.shape != (1000, 1024):
            raise ValueError("Unexpected full RN50 release dimensions")
        checks = {}
        for part, values, truth in (("train",train,train_labels), ("test",test,labels)):
            sample = torch.randperm(len(truth), generator=torch.Generator().manual_seed(408))[:4096]
            predictions = (values[sample].float() @ text.T).argmax(1)
            checks[part] = dict(sample_seed=408, rows=len(sample), correct=int((predictions==truth[sample]).sum()))
        test_correct = sum(int(((x.float() @ text.T).argmax(1) == y).sum())
                           for x,y in zip(test.split(512),labels.split(512),strict=True))
        del train,train_labels
        maps = class_maps()
        classes = sorted(set(maps[19]) | set(maps[27]))
        test_rows = [i for i,r in enumerate(ordered) if r[1] in classes]
        dataset = dict(test=F.normalize(test[torch.tensor(matched)[test_rows]].float()),
                       test_path=[ordered[i][0] for i in test_rows], test_label=tarp_labels[test_rows],
                       tarp_test=F.normalize(tarp_test[test_rows].float()), imagenet_classes=classes)
        rosters = support_rosters(metadata)
        validation_names = {r[0] for r in metadata["val"]}
        rows, names, features = [], [], []
        for (shots,seed), roster in rosters.items():
            x, paths = support_features(shots, seed, roster, classes)
            names.extend(paths)
            features.append(x)
            for i,name in enumerate(paths):
                rows.append(dict(shots=shots, seed=seed, view_group=i%shots, path=name, imagenet_class=classes[i//shots],
                                 benchmark_partition="val" if name in validation_names else "train"))
        overlaps = check_splits(metadata, names, classes)
        write_csv(folder / "support.csv", rows, list(rows[0]))
        write_csv(folder / "official-support-overlap.csv", overlaps, list(overlaps[0]))
        dataset.update(support=torch.cat(features), support_paths=names,
                       support_partitions=[r["benchmark_partition"] for r in rows],
                       support_labels=torch.tensor([r["imagenet_class"] for r in rows]))
        repeats = repeated_support(rows, dataset["support"])
        write_csv(folder / "repeated-support.csv", repeats, list(repeats[0]))
        save_tensor(folder / "features.pt", dataset)
        files = ("test-matches.csv", "support.csv", "official-support-overlap.csv", "repeated-support.csv", "features.pt")
        summary = dict(ezpc_revision=spec["ezpc_revision"], tarp_revision=spec["tarp_revision"],
                       benchmark_rows={k:len(v) for k,v in metadata.items()}, matched_test_rows=len(ordered),
                       minimum_cosine=min(cosines), median_cosine=float(torch.tensor(cosines).median()),
                       release_label_check=checks, full_test_correct=test_correct, full_test_total=len(labels),
                       support_classes=classes, support_source_images=len(set(names)), support_seed_images=len(names),
                       repeated_support_pairs=len(repeats), repeated_support_top1=sum(r["rank_within_class"]==1 for r in repeats),
                       benchmark_support_occurrences=sum(r["rows"] for r in overlaps),
                       covered_support_occurrences=sum(r["available"] for r in overlaps),
                       source_sha256=file_hash(SOURCES), implementation_sha256=file_hash(Path(__file__)),
                       evidence_sha256={p:file_hash(folder/p) for p in files})
        save_json(folder / "summary.json", summary)
        status(f"Matched {len(ordered)} official test rows across the releases, minimum cosine {min(cosines):.5f}")


def load():
    folder = DEST / "inputs"
    summary = json.loads((folder / "summary.json").read_text())
    if (summary["source_sha256"] != file_hash(SOURCES) or summary["matched_test_rows"] != 50000
            or file_hash(folder / "features.pt") != summary["evidence_sha256"]["features.pt"]):
        raise ValueError("ImageNet input identity changed")
    return tensor(folder / "features.pt"), file_hash(folder / "summary.json")
