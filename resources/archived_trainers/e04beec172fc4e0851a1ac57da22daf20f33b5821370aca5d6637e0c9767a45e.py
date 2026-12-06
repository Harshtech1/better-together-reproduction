"""Quantify Figure 47's same-class alignment using ordinal, within-row comparisons."""
import csv
import itertools
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from .common import OUT, file_hash, fingerprint, run_lock, save_json, status
from .coverage import methods_for
from .features import load_features
from .geometry_comparison import SHOTS
from .report import write_csv


REFERENCE = Path(__file__).with_name("geometry_heatmap_reference.csv")


def ranking(matrix):
    a = np.asarray(matrix)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or len(a)<2 or not np.isfinite(a).all():
        raise ValueError("Alignment requires a finite square class-product matrix")
    diagonal = a.diagonal()[:, None]
    larger = (a>diagonal).sum(axis=1)
    tied_other = (a==diagonal).sum(axis=1)-1
    return dict(classes=len(a), strict_self_top=int(np.count_nonzero(larger+tied_other==0)),
                self_top_including_ties=int(np.count_nonzero(larger==0)),
                mean_self_rank=float(1+np.mean(larger+.5*tied_other)),
                mean_fraction_other_strictly_below=float(np.mean((a<diagonal).sum(axis=1)/(len(a)-1))))


@torch.inference_mode()
def run(profile):
    root = OUT / "analyses/geometry/sun397" / profile
    dest = OUT / "heatmap-alignment" / profile
    with REFERENCE.open(newline="") as stream:
        values = list(csv.DictReader(stream))
    if [int(r["row_class"]) for r in values]!=list(range(30)):
        raise ValueError("Figure 47 reference needs the displayed 30 ordered rows and columns")
    paper = ranking([[int(r[f"class{i}"]) for i in range(30)] for r in values])
    text, meta = load_features("sun397", "text")
    ids = torch.unique(text["y"], sorted=True)
    means = torch.stack([text["x"][text["y"]==c].mean(0) for c in ids])
    rows, sources = [], {}
    with run_lock(dest):
        for shot in SHOTS:
            path = OUT / "reports" / f"sun397-{shot}shot-{profile}-12800-{'_'.join(methods_for(shot))}-1_2_3.json"
            selected = {(r["seed"],r["method"]):r["config"] for r in json.loads(path.read_text())["records"]}
            sources[path.name] = file_hash(path)
            for method,seed in itertools.product(("uml","uml_init"),(1,2,3)):
                config = selected[seed,method]
                checkpoint = OUT / "vision/candidates" / fingerprint(config) / "model.pt"
                saved = root / f"inner-products-{shot}shot-{method}-{seed}.pt"
                data = torch.load(saved,map_location="cpu",weights_only=True)
                if not torch.equal(data["classes_with_text"],ids) or config["text_sha256"]!=meta["sha256"]:
                    raise ValueError(f"Caption features or class identities differ at {saved}")
                weights = torch.load(checkpoint,map_location="cpu",weights_only=True)["head.weight"]
                products = data["products"][ids][:,ids]
                independent = torch.nn.functional.linear(means, weights[ids]).T
                if not torch.allclose(independent,products,atol=2e-4,rtol=2e-5):
                    raise ValueError(f"Head and caption inner products differ at {saved}")
                for scope, matrix in (("first30",products[:30,:30]),("all",products)):
                    scores = ranking(matrix.numpy())
                    if scores!=ranking(independent[:len(matrix),:len(matrix)].numpy()):
                        raise ValueError(f"Independent self-caption ranking differs at {saved}")
                    rows.append(dict(shots=shot, method=method, seed=seed, scope=scope, **scores,
                                     checkpoint_sha256=file_hash(checkpoint), matrix_sha256=file_hash(saved)))
        write_csv(dest / "per-seed.csv", rows, list(rows[0]))
        save_json(dest / "summary.json", dict(dataset="sun397", profile=profile, paper=paper, checkpoints=30,
                  replayed_products=30*len(ids)**2, caption_classes=len(ids),reference_sha256=file_hash(REFERENCE),
                  feature_sha256=meta["sha256"], runs=sources, implementation_sha256=file_hash(Path(__file__)),
                  per_seed_sha256=file_hash(dest / "per-seed.csv")))
        status(f"Figure 47 {profile}, displayed diagonal strict maxima {paper['strict_self_top']}/30; matched {30*len(ids)**2:,} local inner products")


def report_lines(root):
    lines = []
    for profile in ("pilot", "paper"):
        dest = root / "heatmap-alignment" / profile
        if not (dest / "summary.json").is_file():
            continue
        summary = json.loads((dest / "summary.json").read_text())
        path = dest/"per-seed.csv"
        if (summary["checkpoints"]!=30 or file_hash(path)!=summary["per_seed_sha256"] or file_hash(REFERENCE)!=summary["reference_sha256"]):
            raise ValueError("Incomplete Figure 47 evidence")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        paper = summary["paper"]
        rel = path.relative_to(root)
        lines += [f"## Figure 47 class-head and same-class caption alignment · {profile}", "",
                  f"In the v1 PDF, the diagonal is the unique highest-color cell in {paper['strict_self_top']} of 30 displayed rows. "
                  "Each of the 900 cells matched one of the embedded colorbar’s 256 ordered levels. The figure labels classes by number "
                  "and leaves their identities, training seed, shot count and initialization unspecified. The local comparison uses the first "
                  f"30 captioned SUN397 class IDs and all {summary['caption_classes']} class IDs for both initializations at every shot count. "
                  f"[Per-seed counts and weight checksums]({rel})", "",
                  "| Shots | UML, own class ranks first / 30 | Text-initialized UML / 30 | UML / all (%) | Text-initialized UML / all (%) |",
                  "|---:|---:|---:|---:|---:|"]
        for shot in SHOTS:
            metrics = []
            for scope, method in itertools.product(("first30","all"),("uml","uml_init")):
                group = [r for r in rows if (int(r["shots"]),r["scope"],r["method"])==(shot,scope,method)]
                metrics.append(statistics.mean(int(r["strict_self_top"])*(1 if scope=="first30" else 100/int(r["classes"])) for r in group))
            lines.append(f"| {shot} | " + " | ".join(f"{m:.2f}" for m in metrics) + " |")
        lines += [""]
    return lines
