"""Replay the Oxford Pets budget grids and compare them with Figures 8 and 9."""
import csv
import itertools
import json
import re
from pathlib import Path

import numpy as np
import torch

from .audio_prototypes import prediction_hash
from .audit import predictions
from .clip_fewshot_audit import feature_inputs
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import benchmark, load_features, names_and_labels, text_examples, verify_splits
from .ratio import draw_indices
from .report import write_csv
from .vision import split_for_seed


REFERENCE = Path(__file__).with_name("ratio_figure_reference.csv")
SEEDS = (1,2,3)
COORDINATES = list(itertools.product(range(1,6),range(6)))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def slopes(grid, words, min_captions):
    """Balanced rectangular design gives orthogonal image and caption slope contrasts."""
    coords = sorted((n,m) for n,m in grid if m>=min_captions)
    nx,ny = len({n for n,_ in coords}),len({m for _,m in coords})
    if len(coords)!=nx*ny or min(nx,ny)<2:
        raise ValueError("The slope contrasts require a complete rectangular budget grid")
    n,m = np.asarray(coords,dtype=float).T
    accuracy = np.asarray([grid[key] for key in coords])
    xn, xm = n-n.mean(), m-m.mean()
    image = float(xn@accuracy/(xn@xn))
    caption = float(xm@accuracy/(xm@xm))
    return dict(image_slope=image, caption_slope=caption, words_per_caption=words,
                words_per_image=image/caption*words if min(caption,image)>0 else None)


def feature_data(encoder, bench, dataset="oxford_pets"):
    if encoder=="clip_rn50":
        baseline = json.loads((OUT/"aligned/clip_rn50"/dataset/"1shot-pilot-1_2_3/summary.json").read_text())
        image, meta = feature_inputs(dataset,encoder,baseline)
        text = image.pop("text")
        return image, text, fingerprint({k:meta["sha256"][k] for k in ("train","val","test")}), meta["sha256"]["text"]
    image, imeta = load_features(dataset,"image")
    text, tmeta = load_features(dataset,"text")
    for part in ("train","val","test"):
        if list(zip(image[part]["paths"],image[part]["y"].tolist(),strict=True))!=names_and_labels(getattr(bench,part)):
            raise ValueError(f"{dataset} {part} paths or classes differ from the release")
    if imeta["config"]["classes"]!=tmeta["config"]["classes"] or imeta["config"]["classes"]!={str(i):v for i,v in bench.lab2cname.items()}:
        raise ValueError("The image and caption class names differ")
    return image, text, imeta["sha256"], tmeta["sha256"]


def replay(source, run, data, prompts, prompt_labels):
    encoder, head = run.get("encoder","dino"), run.get("head","text")
    image, text, im_hash, tx_hash = data
    dest = OUT/"ratio-figures"/encoder/head
    config = run["config"]
    if (config["image_sha256"]!=im_hash or config["text_sha256"]!=tx_hash or text["y"].tolist()!=prompt_labels
            or run["seeds"]!=list(SEEDS) or run["dataset"]!="oxford_pets"):
        raise ValueError(f"Budget grid features or seeds have changed at {source}")
    points = read_csv(source/"points.csv")
    indexed = {(int(r["seed"]),int(r["images_per_class"]),int(r["captions_per_class"])):r for r in points}
    expected = {(s,n,m) for s in SEEDS for n,m in COORDINATES}
    if len(points)!=len(expected) or set(indexed)!=expected:
        raise ValueError(f"Expected three complete 5×6 grids at {source}")
    device = resolve_device("cpu" if config["environment"]["device"]=="cpu" else "cuda")
    if environment(device)!=config["environment"]:
        raise ValueError("The ratio replay requires the recorded training device")
    lengths = np.array([len(re.findall(r"\b\w+(?:['’-]\w+)*\b",s)) for s in prompts])
    rows, seeds, matrices, selections = [], [], {}, {}
    words = []
    for seed in SEEDS:
        train,val,split = split_for_seed(image,"oxford_pets",16,seed)
        images = draw_indices(train["y"])
        captions = draw_indices(text["y"],1001+2*seed)
        words.append(float(lengths[torch.cat([ix[:5] for ix in captions]).numpy()].mean()))
        selections[seed] = dict(official_16shot_sha256=split,support_rows=[x[:5].tolist() for x in images],
                                caption_rows=[x[:5].tolist() for x in captions])
        decisions = []
        grid = {}
        for n,m in COORDINATES:
            point = indexed[seed,n,m]
            folder = OUT/"ratios/candidates"/point["candidate"]
            fit = json.loads((folder/"validation.json").read_text())
            c = fit["config"]
            method = ("uml_init" if head=="text" else "uml") if m else ("unimodal" if encoder=="clip_rn50" else "capacity_control")
            ix = torch.cat([x[:n] for x in images])
            iy = torch.cat([x[:m] for x in captions])
            if (fingerprint(c)!=folder.name or any(c[k]!=v for k,v in config.items()) or
                    (c["seed"],c["method"],c["split_sha256"],c["images_per_class"],c["captions_per_class"],c["image_indices"],c["text_indices"])
                    !=(seed,method,split,n,m,fingerprint(ix.tolist()),fingerprint(iy.tolist())) or
                    int(point["selected_step"])!=fit["selected_step"]):
                raise ValueError(f"Budget-grid method or support mismatch at {folder}")
            weights = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
            val_pred = predictions(val["x"],weights,device)
            val_pct = 100*int((val_pred==val["y"]).sum())/len(val_pred)
            pred = predictions(image["test"]["x"],weights,device)
            correct = int((pred==image["test"]["y"]).sum())
            pct = 100*correct/len(pred)
            recorded = json.loads((folder/"test.json").read_text())
            if (len(pred)!=int(point["n_test"]) or correct!=int(point["correct"]) or correct!=recorded["correct"]
                    or len(pred)!=recorded["n_test"] or abs(pct-float(point["test_pct"]))>1e-9 or abs(pct-recorded["test_pct"])>1e-9
                    or abs(val_pct-fit["validation_pct"])>1e-9 or abs(val_pct-float(point["validation_pct"]))>1e-9):
                raise ValueError(f"The native held-out or validation count changed at {folder}")
            decisions.append(pred.to(torch.int16))
            rows.append(dict(seed=seed,images_per_class=n,captions_per_class=m,candidate=folder.name,n_test=len(pred),
                             correct=correct,test_pct=pct,selected_step=fit["selected_step"],validation_pct=val_pct,
                             checkpoint_sha256=file_hash(folder/"model.pt"),prediction_sha256=prediction_hash(pred),
                             validation_prediction_sha256=prediction_hash(val_pred)))
            grid[n,m] = pct
        matrices[str(seed)] = torch.stack(decisions)
        local = slopes(grid,words[-1],0)
        check_fit(local,run["per_seed"][str(seed)])
        for cutoff in (0,1):
            seeds.append(dict(seed=seed,min_captions=cutoff,**slopes(grid,words[-1],cutoff)))
    mean_grid = {(n,m):float(np.mean([r["test_pct"] for r in rows if (r["images_per_class"],r["captions_per_class"])==(n,m)]))
                 for n,m in COORDINATES}
    reference = [r for r in read_csv(REFERENCE) if r["encoder"]==encoder]
    if len(reference)!=30 or {(int(r["images_per_class"]),int(r["captions_per_class"])) for r in reference}!=set(COORDINATES):
        raise ValueError("The printed-budget reference is incomplete")
    bands = []
    for r in reference:
        pct = mean_grid[int(r["images_per_class"]),int(r["captions_per_class"])]
        # Tick labels give two decimal places on an accuracy scale of 0–1.
        distance = max(float(r["tick_low_pct"])-.5-pct, pct-float(r["tick_high_pct"])-.5, 0.)
        bands.append(dict(**r,local_pct=pct,distance_from_printed_band_pp=distance))
    fits = [dict(min_captions=m,**slopes(mean_grid,float(np.mean(words)),m)) for m in (0,1)]
    check_fit(fits[0],run["plane"])
    with run_lock(dest):
        write_csv(dest/"per-checkpoint.csv",rows,list(rows[0]))
        write_csv(dest/"bands.csv",bands,list(bands[0]))
        write_csv(dest/"per-seed-slopes.csv",seeds,list(seeds[0]))
        save_json(dest/"sampled-rows.json",selections)
        save_tensor(dest/"predictions.pt",dict(paths=image["test"]["paths"],labels=image["test"]["y"],
                                               coordinates=COORDINATES,by_seed=matrices))
        evidence = ("per-checkpoint.csv","bands.csv","per-seed-slopes.csv","sampled-rows.json","predictions.pt")
        save_json(dest/"summary.json",dict(encoder=encoder,head=head,figure=int(reference[0]["figure"]),
                  paper_words=run["paper_words_per_image"],fits=fits,checkpoints=len(rows),
                  predictions=sum(r["n_test"] for r in rows),source=source.relative_to(OUT).as_posix(),
                  inside_band=sum(r["distance_from_printed_band_pp"]==0 for r in bands),runtime=environment(device),
                  reference_sha256=file_hash(REFERENCE),implementation_sha256=file_hash(Path(__file__)),
                  source_sha256={k:file_hash(source/k) for k in ("points.csv","summary.json")},
                  evidence_sha256={k:file_hash(dest/k) for k in evidence}))
    status(f"Oxford Pets {encoder} {head} initialization, replayed all 90 budget checkpoints")


def check_fit(result, original):
    for key, saved in (("image_slope","points_per_image"),("caption_slope","points_per_caption"),
                       ("words_per_caption","words_per_caption"),("words_per_image","words_per_image")):
        a,b = result[key],original[saved]
        if (a is None)!=(b is None) or (a is not None and not np.isclose(a,b,rtol=1e-9,atol=1e-9)):
            raise ValueError("The independent rectangular-grid contrasts differ from the original least-squares fit")


def run():
    bench = benchmark("oxford_pets")
    verify_splits(bench)
    prompts,labels,missing = text_examples(bench,"oxford_pets")
    if missing:
        raise ValueError("Expected Oxford Pets descriptions for all 37 classes")
    sources = {}
    for path in sorted((OUT/"ratios/oxford_pets").glob("*/summary.json")):
        r = json.loads(path.read_text())
        key = r.get("encoder","dino"), r.get("head","text")
        if r.get("seeds")!=list(SEEDS):
            continue
        if key in sources:
            raise ValueError(f"Multiple Oxford Pets budget grids for {key}")
        sources[key] = (path.parent,r)
    for encoder in ("clip_rn50","dino"):
        data = feature_data(encoder,bench)
        for head in ("text","random"):
            replay(*sources[encoder,head],data,prompts,labels)
