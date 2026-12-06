"""Refit appendix budget planes from saved decisions and resample paired held-out images."""
import json
from pathlib import Path

import numpy as np
import torch

from .audio_prototypes import prediction_hash
from .common import OUT, file_hash, run_lock, save_json, status
from .features import benchmark, names_and_labels
from .ratio_figures import read_csv


def audit(figure):
    dest = OUT/"ratio-appendix"/f"figure{figure}"
    with run_lock(dest/"prediction-audit"):
        path = dest/"summary.json"
        checked = dest/"prediction-audit/summary.json"
        source = file_hash(path)
        implementation = file_hash(Path(__file__))
        original = json.loads(path.read_text())
        if checked.is_file():
            prior = json.loads(checked.read_text())
            if prior["source"]==source and prior["implementation"]==implementation:
                return
        names = names_and_labels(benchmark(original["dataset"]).test)
        labels = np.asarray([label for _,label in names])
        paths = [p for p,_ in names]
        n_test = len(names)
        max_captions = original["max_captions"]
        if len(set(paths))!=n_test:
            raise ValueError("Budget uncertainty requires a consistent set of unique held-out images")
        correct = np.zeros((max_captions+1,5,n_test),dtype=np.uint8)
        for m in range(max_captions+1):
            folder = dest/f"{m}captions"
            if file_hash(folder/"summary.json")!=original["captions"][str(m)]:
                raise ValueError(f"Caption count {m} changed after assembling Figure {figure}")
            count = json.loads((folder/"summary.json").read_text())
            if any(file_hash(folder/k)!=h for k,h in count["evidence_sha256"].items()):
                raise ValueError(f"Per-image budget evidence changed at {folder}")
            data = torch.load(folder/"predictions.pt",map_location="cpu",weights_only=True)
            if data["paths"]!=paths or not np.array_equal(data["labels"].numpy(),labels):
                raise ValueError(f"Official image paths or labels differ at {folder}")
            rows = read_csv(folder/"per-seed.csv")
            keys = {(int(r["seed"]),int(r["images_per_class"])) for r in rows}
            if len(rows)!=15 or keys!={(s,n) for s in (1,2,3) for n in range(1,6)}:
                raise ValueError(f"Missing or duplicated seed or image count at {folder}")
            for row in rows:
                pred = data["by_seed_and_image_count"][row["tensor_key"]]
                hit = pred.numpy()==labels
                if (prediction_hash(pred)!=row["prediction_sha256"] or int(hit.sum())!=int(row["correct"])
                        or int(row["captions_per_class"])!=m or int(row["n_test"])!=n_test):
                    raise ValueError(f"Budget prediction hash or correct count differs at {folder}")
                correct[m,int(row["images_per_class"])-1] += hit
        fixed_fits = {int(r["min_captions"]):r for r in read_csv(dest/"slopes.csv") if r["seed"]=="mean"}
        by_item = []
        for cutoff in (0,1):
            design = np.array([[1,n,m] for m in range(cutoff,max_captions+1) for n in range(1,6)],dtype=float)
            scores = correct[cutoff:].reshape(len(design),n_test).astype(float)*(100/3)
            contribution = (np.linalg.pinv(design) @ scores)[1:]
            a,b = contribution.mean(axis=1)
            if not np.allclose([a,b],[float(fixed_fits[cutoff][k]) for k in ("image_slope","caption_slope")],atol=1e-9,rtol=0):
                raise ValueError(f"Independent budget slope regression differs at {dest}")
            by_item.extend(contribution)
        by_item = np.asarray(by_item)
        rng = np.random.default_rng(2025)
        draws = []
        for _ in range(100):
            sampled = rng.integers(n_test,size=(100,n_test))
            draws.append(by_item[:,sampled].mean(axis=2).T)
        bootstrap = np.concatenate(draws)
        outcomes = []
        words = original["words_per_caption"]
        for cutoff in (0,1):
            pos = 2*cutoff
            a,b = by_item[pos:pos+2].mean(axis=1)
            aa,bb = bootstrap[:,pos:pos+2].T
            valid = (aa>0)&(bb>0)
            outcomes.append(dict(min_captions=cutoff,image_slope=a,caption_slope=b,
                                 words_per_image=float(words*a/b) if min(a,b)>0 else None,
                                 image_slope_95=np.quantile(aa,[.025,.975]).tolist(),
                                 caption_slope_95=np.quantile(bb,[.025,.975]).tolist(),
                                 draws_with_positive_slopes=int(valid.sum()),
                                 positive_draw_words_per_image_95=np.quantile(words*aa[valid]/bb[valid],[.025,.975]).tolist()
                                 if valid.any() else None))
        if file_hash(path)!=source:
            raise ValueError("The source surface changed during the prediction audit")
        save_json(checked,dict(figure=figure,dataset=original["dataset"],source=source,implementation=implementation,
                               n_test=n_test,predictions=int(3*correct.size),samples=10000,rng_seed=2025,
                               bootstrap_unit="held-out image, paired across all budget settings and the three fixed training seeds",
                               outcomes=outcomes))
        status(f"Figure {figure}, independently fitted both budget planes from {3*correct.size:,} saved class decisions")
