"""Check whether independently released features recover named ImageNet training examples."""
import itertools
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F

from . import esc_three_modal, imagenet_embeddings, imagenet_vit_inputs as vit
from .audio import class_maps
from .common import DOWNLOADS, file_hash, run_lock, save_json, status
from .report import write_csv


DEST = imagenet_embeddings.DEST / "rn50-correspondence"


def load_projection(classes, device, rn_manifest, vit_manifest):
    included = [c for c in range(1000) if c not in classes]
    data = {"vit": [], "rn": []}
    for seed in (1, 2):
        filename = f"seed{seed}_clip_keys_8shots.pt"
        inputs = (("vit", 512, vit.RAW / "tarp" / filename, vit_manifest["files"][f"tarp/{filename}"]),
                  ("rn", 1024, DOWNLOADS / f"tarp/rn50/seed{seed}/imagenet" / filename,
                   rn_manifest["files"][f"tarp/rn50/seed{seed}/imagenet/{filename}"]))
        for key, width, path, source in inputs:
            if file_hash(path) != source["sha256"]:
                raise ValueError("The released training vectors for cross-encoder correspondence changed")
            x = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            averaged = x.T.reshape(10, 1000, 8, width)[:, included].float().mean(0).reshape(-1, width)
            data[key].append(F.normalize(averaged).to(device))
    a, b = torch.cat(data["vit"]), torch.cat(data["rn"])
    am, bm = a.mean(0), b.mean(0)
    a, b = a-am, b-bm
    w = torch.linalg.solve(a.T @ a + .01 * torch.eye(512, device=device), a.T @ b)
    return am, bm, w


def requested_images(classes):
    rows = []
    for k, fold in itertools.product((1, 2, 4), range(1, 6)):
        split = esc_three_modal.published_split(k, fold)
        for part in ("train", "val"):
            for row in split[part]["data"]:
                if row["label"] in classes:
                    rows.append(dict(shots=k, fold=fold, partition=part, label=row["label"], name=row["impath"].split("/images/")[-1]))
    if len(rows) != 1890:
        raise ValueError("Incomplete official ImageNet-ESC support")
    return rows


def named_vit_features(wanted, classes, source):
    metadata_path = DOWNLOADS / "split_ImageNet.json"
    if file_hash(metadata_path) != source["partitions_sha256"]:
        raise ValueError("The ImageNet partition manifest changed")
    metadata = json.loads(metadata_path.read_text())
    by_class = defaultdict(list)
    for path, label, _ in itertools.chain(metadata["train"], metadata["val"]):
        if label in classes:
            by_class[label].append(path)
    del metadata
    features = {}
    for label, vectors in vit.parquet_classes(sorted((vit.RAW / "clip_vit_b16").glob("train-*.parquet"))):
        if label in classes:
            names = vit.ordered_names(by_class[label])
            if len(names) != len(vectors):
                raise ValueError("The ViT-B/16 release diverged from its named class roster")
            for i, name in enumerate(names):
                if name in wanted:
                    features[name] = vectors[i].clone()
    if features.keys() != wanted:
        raise ValueError("A requested source image is missing from the ViT-B/16 release")
    return features


def nearest(queries, gallery, device):
    # A small candidate set from each half-precision product is rescored in float32.
    q = F.normalize(queries.to(device))
    q16 = q.half()
    values = torch.full((len(q), 4), -float("inf"), dtype=torch.float16, device=device)
    indices = torch.zeros(values.shape, dtype=torch.int64, device=device)
    for start in range(0, len(gallery), 4096):
        batch = F.normalize(gallery[start:start+4096].float().to(device))
        scores, ids = (q16 @ batch.half().T).topk(4, dim=1)
        both = torch.cat((values, scores), dim=1)
        values, keep = both.topk(4, dim=1)
        indices = torch.cat((indices, ids+start), dim=1).gather(1, keep)
    candidates = F.normalize(gallery[indices.cpu()].float().to(device), dim=-1)
    scores, order = (candidates * q[:, None, :]).sum(-1).topk(2, dim=1)
    matched = indices.gather(1, order)[:, 0].cpu().tolist()
    best, margin = scores[:, 0].cpu().tolist(), (scores[:, 0] - scores[:, 1]).cpu().tolist()
    return list(zip(matched, best, margin, strict=True))


@torch.inference_mode()
def run():
    device = torch.device("cuda")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with run_lock(DEST):
        images, rn_source = imagenet_embeddings.load()
        vit_source = vit.DEST / "inputs/summary.json"
        spec = json.loads(vit_source.read_text())
        rn_manifest = json.loads(imagenet_embeddings.SOURCES.read_text())
        vit_manifest = json.loads(vit.SOURCES.read_text())
        if spec["source_sha256"] != file_hash(vit.SOURCES):
            raise ValueError("The public ViT-B/16 archive manifest changed")
        classes = set(class_maps()[27])
        design = dict(rn_source=rn_source, vit_source=file_hash(vit_source), implementation=file_hash(Path(__file__)),
                      fitting="Fit ridge 0.01 to the mean of ten views from TARP seeds 1 and 2 on 973 non-ESC classes.",
                      population="Search all 1,281,167 RN50 training vectors using no candidate class labels.",
                      reference="Independent, same-encoder named TARP training images from the 27 held-aside classes.",
                      primary="Compare the projected nearest row with the direct RN50 nearest row where both pass their thresholds.",
                      direct={"cosine":.90,"margin":.02}, projected={"cosine":.75,"margin":.02},
                      earlier="A 2,000-query image-identity feasibility check on the named evaluation images preceded this design.",
                      interpretation="This is an image-correspondence diagnostic. Report unique requested assignments separately from labeled source occurrences.")
        registration = DEST / "design.json"
        if registration.is_file():
            previous = json.loads(registration.read_text())
            if any(previous.get(k) != v for k,v in design.items()):
                raise ValueError("The registered correspondence diagnostic differs from the current code or inputs")
        else:
            save_json(registration, dict(design, utc=datetime.now(timezone.utc).isoformat()))
        marker = DEST / "summary.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if saved["registration"] == file_hash(registration) and all(file_hash(DEST/p)==h for p,h in saved["files"].items()):
                return
        for key, entry in vit_manifest["files"].items():
            if key.startswith("clip_vit_b16/train-") and file_hash(vit.RAW / key) != entry["sha256"]:
                raise ValueError("A ViT-B/16 training shard changed")
        rn_path = "ezpc/ImageNet/embeddings/RN50_train_embeddings.pt"
        if file_hash(DOWNLOADS / rn_path) != rn_manifest["files"][rn_path]["sha256"]:
            raise ValueError("The full shuffled RN50 training release changed")
        rows = requested_images(classes)
        _, references = esc_three_modal.support_pool(images)
        named = sorted(references)
        wanted = sorted(set(named) | {r["name"] for r in rows})
        am,bm,w = load_projection(classes, device, rn_manifest, vit_manifest)
        inputs = named_vit_features(set(wanted), classes, spec)
        mapped = F.normalize((torch.stack([inputs[p] for p in wanted]).to(device)-am) @ w + bm)
        direct = torch.stack([references[p] for p in named]).to(device)
        gallery = torch.load(DOWNLOADS / rn_path, weights_only=True, map_location="cpu", mmap=True)
        if gallery.shape != (1281167, 1024):
            raise ValueError("The RN50 identity check requires the complete training gallery")
        status(f"Searching {len(gallery):,} released training rows for {len(wanted):,} projected and {len(named):,} direct queries")
        matches = nearest(torch.cat((mapped, direct)), gallery, device)
        cross = dict(zip(wanted, matches[:len(wanted)], strict=True))
        validation = []
        for path, (reference, value, margin) in zip(named, matches[len(wanted):], strict=True):
            index, score, lead = cross[path]
            validation.append(dict(path=path, direct_row=reference, direct_score=value, direct_margin=margin,
                                   projected_row=index, projected_score=score, projected_margin=lead, agreement=index==reference,
                                   direct_confident=value>.90 and margin>.02, projected_confident=score>.75 and lead>.02))
        requests = []
        mapped_names = {r["name"] for r in rows}
        assignments = Counter(cross[n][0] for n in mapped_names)
        for row in rows:
            ix, score, lead = cross[row["name"]]
            requests.append(dict(row, projected_row=ix, projected_score=score, projected_margin=lead,
                                 confident=score>.75 and lead>.02, unique_within_requests=assignments[ix]==1,
                                 named_reference=row["name"] in references))
        write_csv(DEST / "anchors.csv", validation, list(validation[0]))
        write_csv(DEST / "requested.csv", requests, list(requests[0]))
        direct_confident = [r for r in validation if r["direct_confident"]]
        both = [r for r in direct_confident if r["projected_confident"]]
        accepted = [r for r in requests if r["confident"] and r["unique_within_requests"]]
        summary = dict(registration=file_hash(registration), gallery=len(gallery), fitting_pairs=2*8*(1000-len(classes)),
                       anchors=len(validation), direct_confident=len(direct_confident), both_confident=len(both),
                       agreed_all=sum(r["agreement"] for r in validation), agreed_both=sum(r["agreement"] for r in both),
                       agreed_direct=sum(r["agreement"] for r in direct_confident), requested=len(rows), requested_distinct=len(mapped_names),
                       confident_unique_occurrences=len(accepted), confident_unique_names=len({r["name"] for r in accepted}),
                       named_source_occurrences=sum(r["named_reference"] for r in requests),
                       files={p:file_hash(DEST / p) for p in ("anchors.csv","requested.csv")})
        save_json(marker, summary)
        status(f"Direct and projected queries agree on {summary['agreed_both']}/{len(both)} jointly confident named anchors")
