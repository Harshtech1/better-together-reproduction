"""Measure all integer caption budgets shown in the v1 appendix Figures 16–31."""
import json
import re
from pathlib import Path

import numpy as np
import torch

from . import vision
from .audio_prototypes import prediction_hash
from .audit import predictions
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import benchmark, text_examples, verify_splits
from .ratio import draw_indices, PUBLISHED, PUBLISHED_CLIP
from .ratio_figures import feature_data, read_csv, SEEDS, slopes
from .ratio_reference import APPENDIX
from .replay import archived_trainer
from .report import write_csv


REFERENCE = Path(__file__).with_name("ratio_appendix_reference.csv")


def original(dataset, encoder):
    sources = []
    for p in (OUT/"ratios"/dataset).glob("*/summary.json"):
        r = json.loads(p.read_text())
        if (r.get("encoder","dino"),r.get("head","text"),r["seeds"])==(encoder,"text",list(SEEDS)):
            sources.append((p.parent,r))
    if len(sources)!=1:
        raise ValueError(f"Expected one original 0–5 caption surface for {dataset} {encoder}")
    return sources[0]


def seed_inputs(image,text,words,dataset,maximum):
    data, roster = {}, {}
    for seed in SEEDS:
        train,val,split = vision.split_for_seed(image,dataset,16,seed)
        im = draw_indices(train["y"])
        tx = draw_indices(text["y"],1001+2*seed)
        if min(map(len,im))<5 or min(map(len,tx))<maximum:
            raise ValueError(f"The released supports cannot supply {dataset}'s plotted budget")
        data[seed] = train,val,split,im,tx
        rows = [k[:maximum].tolist() for k in tx]
        roster[seed] = dict(split_sha256=split,image_rows=[k[:5].tolist() for k in im],caption_rows=rows,
                            caption_labels=[int(text["y"][ids[0]]) for ids in rows],
                            mean_words=float(words[np.asarray(rows)].mean()))
    return data,roster


def run_count(dest, caption_count, config, provenance, inputs, test, text, old, trainer, device):
    directory = dest/f"{caption_count}captions"
    with run_lock(directory):
        marker = directory/"summary.json"
        if marker.is_file():
            ready = json.loads(marker.read_text())
            if (ready["protocol"]==provenance and ready["count"]==caption_count and ready["checkpoints"]==15
                    and all(file_hash(directory/f)==digest for f,digest in ready["evidence_sha256"].items())):
                return
        scores, vectors = [],{}
        for seed in SEEDS:
            train,val,split,im,tx = inputs[seed]
            iy = torch.cat([k[:caption_count] for k in tx])
            auxiliary = {k:text[k][iy] for k in ("x","y")} if caption_count else None
            for n in range(1,6):
                ix = torch.cat([k[:n] for k in im])
                method = "uml_init" if caption_count else ("unimodal" if "aligned_encoder" in config else "capacity_control")
                candidate = dict(config,seed=seed,method=method,images_per_class=n,captions_per_class=caption_count,
                                 alpha=1.0 if caption_count else 0.0,text_shots="selected" if caption_count else "none",
                                 split_sha256=split,image_indices=fingerprint(ix.tolist()),text_indices=fingerprint(iy.tolist()))
                if caption_count<=5:
                    orig = old[seed,n,caption_count]
                    folder = OUT/"ratios/candidates"/orig["candidate"]
                    if fingerprint(candidate)!=folder.name:
                        raise ValueError(f"Earlier budget fit has different settings or sample indices at {folder}")
                    fit = json.loads((folder/"validation.json").read_text())
                else:
                    candidate.update(implementation=provenance["implementation"],original_budget_source=config["implementation"])
                    folder = OUT/"ratio-appendix/candidates"/fingerprint(candidate)
                    fit = trainer.fit(candidate,{k:train[k][ix] for k in ("x","y")},val,auxiliary,device,folder)
                if fit["config"]!=candidate:
                    raise ValueError(f"Wrong saved appendix training configuration at {folder}")
                weights = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
                val_pred = predictions(val["x"],weights,device)
                val_pct = 100*int((val_pred==val["y"]).sum())/len(val_pred)
                pred = predictions(test["x"],weights,device)
                correct = int((pred==test["y"]).sum())
                score = 100*correct/len(pred)
                if abs(val_pct-fit["validation_pct"])>1e-9:
                    raise ValueError(f"Appendix validation predictions disagree with training at {folder}")
                if caption_count<=5 and (correct!=int(orig["correct"]) or len(pred)!=int(orig["n_test"])
                        or abs(score-float(orig["test_pct"]))>1e-9 or abs(val_pct-float(orig["validation_pct"]))>1e-9
                        or fit["selected_step"]!=int(orig["selected_step"])):
                    raise ValueError(f"The original budget result disagrees with its checkpoint at {folder}")
                ident = f"{seed}-{n}"
                vectors[ident] = pred.to(torch.int16)
                scores.append(dict(seed=seed,images_per_class=n,captions_per_class=caption_count,
                                   candidate=folder.relative_to(OUT).as_posix(),selected_step=fit["selected_step"],
                                   validation_pct=val_pct,test_pct=score,correct=correct,n_test=len(pred),tensor_key=ident,
                                   model_sha256=file_hash(folder/"model.pt"),prediction_sha256=prediction_hash(pred),
                                   validation_prediction_sha256=prediction_hash(val_pred)))
        write_csv(directory/"per-seed.csv",scores,list(scores[0]))
        save_tensor(directory/"predictions.pt",dict(paths=test["paths"],labels=test["y"],by_seed_and_image_count=vectors))
        save_json(marker,dict(protocol=provenance,count=caption_count,checkpoints=len(scores),predictions=sum(r["n_test"] for r in scores),
                              evidence_sha256={f:file_hash(directory/f) for f in ("per-seed.csv","predictions.pt")}))
        status(f"Figure {provenance['figure']}, {caption_count} captions per class, checked all {len(scores)} classifiers")


def summarize(dest,fig,maximum,roster):
    reference = [r for r in read_csv(REFERENCE) if int(r["figure"])==fig]
    by_coord = {(int(r["images_per_class"]),int(r["captions_per_class"])):r for r in reference}
    if len(reference)!=5*(maximum+1) or len(by_coord)!=len(reference):
        raise ValueError(f"Incomplete contour reference for Figure {fig}")
    scores,seeds = [],{s:{} for s in SEEDS}
    checks = {}
    for m in range(maximum+1):
        folder = dest/f"{m}captions"
        checks[str(m)] = file_hash(folder/"summary.json")
        rows = read_csv(folder/"per-seed.csv")
        for r in rows:
            seeds[int(r["seed"])][int(r["images_per_class"]),m] = float(r["test_pct"])
        for n in range(1,6):
            ref = by_coord[n,m]
            pct = float(np.mean([seeds[s][n,m] for s in SEEDS]))
            diff = pct-float(np.clip(pct,float(ref["tick_low_pct"])-.5,float(ref["tick_high_pct"])+.5))
            scores.append(dict(**ref,local_pct=pct,distance_to_band_pp=diff))
    means = {(int(r["images_per_class"]),int(r["captions_per_class"])):r["local_pct"] for r in scores}
    words = float(np.mean([r["mean_words"] for r in roster.values()]))
    fits = [dict(seed=s,min_captions=m,**slopes(grid,roster[s]["mean_words"] if s!="mean" else words,m))
            for s,grid in list(seeds.items())+[("mean",means)] for m in (0,1)]
    write_csv(dest/"comparison.csv",scores,list(scores[0]))
    write_csv(dest/"slopes.csv",fits,list(fits[0]))
    dataset = APPENDIX[fig][0]
    save_json(dest/"summary.json",dict(figure=fig,dataset=dataset,max_captions=maximum,coordinates=len(scores),
              checkpoints=3*len(scores),inside_band=sum(r["distance_to_band_pp"]==0 for r in scores),
              words_per_image=fits[-2]["words_per_image"],words_per_caption=words,captions=checks,
              paper_words=(PUBLISHED if fig<24 else PUBLISHED_CLIP)[dataset],reference_sha256=file_hash(REFERENCE),
              evidence_sha256={f:file_hash(dest/f) for f in ("comparison.csv","slopes.csv","samples.json","protocol.json")}))


def run(fig):
    dataset, maximum,_ = APPENDIX[fig]
    encoder = "dino" if fig<24 else "clip_rn50"
    original_dir, baseline = original(dataset,encoder)
    config = baseline["config"]
    bench = benchmark(dataset)
    verify_splits(bench)
    image,text,im_hash,tx_hash = feature_data(encoder,bench,dataset)
    prompts,labels,missing = text_examples(bench,dataset)
    if (config["image_sha256"]!=im_hash or config["text_sha256"]!=tx_hash or labels!=text["y"].tolist()
            or missing!=baseline["missing_text_classes"] or len(bench.lab2cname)!=config["classes"]):
        raise ValueError("The released features, classes or caption order differ from the original surface")
    device = resolve_device("cpu" if config["environment"]["device"]=="cpu" else "cuda")
    if environment(device)!=config["environment"]:
        raise ValueError("A budget extension requires the original trainer device")
    trainer = vision if config["optimizer_source"]==file_hash(Path(vision.__file__)) else archived_trainer("vision",config["optimizer_source"])
    words = np.array([len(re.findall(r"\b\w+(?:['’-]\w+)*\b",s)) for s in prompts])
    inputs,roster = seed_inputs(image,text,words,dataset,maximum)
    original_rows = read_csv(original_dir/"points.csv")
    old = {(int(r["seed"]),int(r["images_per_class"]),int(r["captions_per_class"])):r for r in original_rows}
    if len(original_rows)!=90 or len(old)!=90:
        raise ValueError("Expected 90 original budget fits")
    dest = OUT/"ratio-appendix"/f"figure{fig}"
    with run_lock(dest):
        save_json(dest/"samples.json",roster)
        protocol = dict(figure=fig,dataset=dataset,encoder=encoder,seeds=list(SEEDS),max_captions=maximum,
                        source=original_dir.relative_to(OUT).as_posix(),source_sha256=file_hash(original_dir/"points.csv"),
                        original_config=config,missing_caption_classes=missing,samples_sha256=file_hash(dest/"samples.json"),
                        reference_sha256=file_hash(REFERENCE),implementation=file_hash(Path(__file__)),n_test=len(image["test"]["y"]))
        save_json(dest/"protocol.json",protocol)
        for count in (0,maximum,*range(1,maximum)):
            run_count(dest,count,config,protocol,inputs,image["test"],text,old,trainer,device)
        summarize(dest,fig,maximum,roster)
