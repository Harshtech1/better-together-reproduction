"""Table 22 with the released full-class RN50 image cache and original CuPL descriptions."""
import itertools
import json
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from . import aligned, imagenet_rn50_inputs as inputs, imagenet_vit_inputs as vit, vision
from .assets import CLIP_WEIGHTS
from .audio_prototypes import prediction_hash
from .common import DOWNLOADS, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .native_clip_normalization import read_rows
from .report import write_csv
from engine.clip import clip


@torch.inference_mode()
def score_caption_prior(images, texts, identity, device):
    folder=inputs.DEST/"caption-prior"
    with run_lock(folder):
        marker=folder/"summary.json"
        if marker.is_file():
            saved=json.loads(marker.read_text())
            if saved["inputs"]==identity and all(file_hash(folder/p)==h for p,h in saved["files"].items()):
                return
        weights=F.normalize(vision.class_means(texts["x"],texts["y"],1000),dim=1).to(device)
        truth=images["test_y"]
        rows,decisions=[],{}
        for release,features in (("test",images["test_x"]),("second",images["second_test"])):
            pred=torch.cat([(batch.to(device)@weights.T).argmax(1).cpu() for batch in features.split(512)])
            correct=int((pred==truth).sum())
            rows.append(dict(release=release,images=len(truth),correct=correct,test_pct=100*correct/len(truth),predictions_sha256=prediction_hash(pred)))
            decisions[release]=pred.to(torch.int16)
        write_csv(folder/"accuracy.csv",rows,list(rows[0]))
        save_tensor(folder/"decisions.pt",dict(y=truth,paths=images["test_paths"],predictions=decisions,weights=weights.cpu()))
        save_json(marker,dict(inputs=identity,scope="All 30 CuPL descriptions per class with zero parameter updates.",
                              results=rows,files={p:file_hash(folder/p) for p in ("accuracy.csv","decisions.pt")}))


@torch.inference_mode()
def prepare_text():
    folder = inputs.DEST/"text"
    with run_lock(folder):
        roster = vit.DEST/"text/prompts.csv"
        meta = json.loads((vit.DEST/"text/summary.json").read_text())
        filename, digest = CLIP_WEIGHTS["clip_rn50"]
        weights = DOWNLOADS/filename
        if file_hash(weights)!=digest or file_hash(roster)!=meta["files"]["prompts.csv"]:
            raise ValueError("The native text checkpoint or published ImageNet caption roster changed")
        device = resolve_device("cuda")
        identity = dict(weights=digest,prompts=file_hash(roster),environment=environment(device))
        marker = folder/"summary.json"
        if marker.is_file():
            saved=json.loads(marker.read_text())
            if saved["identity"]==identity and saved["features"]==file_hash(folder/"features.pt"):
                return
        rows=read_rows(roster)
        if len(rows)!=30000 or len({r["label"] for r in rows})!=1000:
            raise ValueError("Table 22 requires the full 1,000-class CuPL caption set")
        model,_=clip.load(str(weights),device="cpu",jit=False)
        model.float().eval().requires_grad_(False).to(device)
        tensors=[]
        for start in range(0,len(rows),128):
            tokens=clip.tokenize([r["prompt"] for r in rows[start:start+128]],truncate=True).to(device)
            tensors.append(F.normalize(model.encode_text(tokens).float()).cpu())
        x=torch.cat(tensors)
        if x.shape!=(30000,1024) or not torch.isfinite(x).all():
            raise ValueError("The RN50 caption features have unexpected values")
        save_tensor(folder/"features.pt",dict(x=x,y=torch.tensor([int(r["label"]) for r in rows])))
        save_json(marker,dict(identity=identity,features=file_hash(folder/"features.pt"),classes=1000,captions=len(x)))
        status(f"Encoded {len(x):,} original CuPL descriptions with the RN50 text encoder")


def train_cell(images,texts,splits,identity,original,k,profile,device):
    folder=inputs.DEST/"table22"/profile/f"{k}shot"
    config=dict(dataset="imagenet",aligned_encoder="clip_rn50",shots=k,classes=1000,image_dim=1024,text_dim=1024,
                batch_size=32,learn_scale=False,logit=4.60517,max_steps=12800,patience=5,features=identity,
                environment=environment(device),trainer=file_hash(Path(vision.__file__)),
                protocol="alternate named TARP support within each original class and partition; unit-normalized image and caption features")
    trial=dict(settings=fingerprint(config),profile=profile,implementation=file_hash(Path(__file__)))
    with run_lock(folder):
        marker=folder/"summary.json"
        if marker.is_file():
            saved=json.loads(marker.read_text())
            if saved["identity"]==trial and all(file_hash(folder/p)==h for p,h in saved["files"].items()):
                return
        positions={name:i for i,name in enumerate(images["paths"])}
        truth=images["test_y"]
        results,validation,predictions=[],[],{}
        for seed in inputs.SEEDS:
            parts=[]
            for part in ("train","val"):
                idx=[positions[n] for n in splits[f"{k}/{seed}/{part}"]]
                parts.append(dict(x=images["support"][idx],y=images["y"][idx]))
            tr,va=parts
            for method in aligned.METHODS:
                options=[]
                for lr,wd,alpha,text_shots in aligned.settings(profile,method!="unimodal"):
                    cfg=dict(config,seed=seed,method=method,split_sha256=original[f"{k}/{seed}"],lr=lr,wd=wd,alpha=alpha,text_shots=text_shots)
                    path=inputs.DEST/"candidates"/fingerprint(cfg)
                    fit=vision.fit(cfg,tr,va,texts if method!="unimodal" else None,device,path)
                    if fit["config"]!=cfg:
                        raise ValueError("The cached RN50 validation configuration changed")
                    options.append((fit,path))
                selected,path=max(options,key=lambda option:option[0]["validation_pct"])
                model=vision.make_probe(selected["config"],device)
                model.load_state_dict(torch.load(path/"model.pt",weights_only=True,map_location=device))
                val_pred,val_pct=vision.classify(model,va,device)
                if abs(val_pct-selected["validation_pct"])>1e-9:
                    raise ValueError("The RN50 validation winner failed replay")
                scores={}
                for part,features in (("test",images["test_x"]),("second",images["second_test"])):
                    pred,pct=vision.classify(model,dict(x=features,y=truth),device)
                    with torch.inference_mode():
                        weights=model.head.weight.detach().cpu().double()
                        for start in range(0,len(pred),512):
                            logits=features[start:start+512].double()@weights.T
                            winners=pred[start:start+len(logits)]
                            if (logits.amax(1)-logits.gather(1,winners[:,None]).flatten()).max()>2e-6:
                                raise ValueError("An RN50 held-out decision disagrees with the independent high-precision scores")
                    predictions[f"{seed}/{method}/{part}"]=pred.to(torch.int16)
                    scores[part]=pct
                pred=predictions[f"{seed}/{method}/test"]
                predictions[f"{seed}/{method}/validation"]=val_pred.to(torch.int16)
                results.append(dict(seed=seed,method=method,validation_pct=val_pct,selected_step=selected["selected_step"],
                                    test_pct=scores["test"],second_pct=scores["second"],correct=int((pred==truth).sum()),images=len(truth),
                                    second_agrees=int((pred==predictions[f"{seed}/{method}/second"]).sum()),candidate=path.name,
                                    checkpoint_sha256=file_hash(path/"model.pt"),predictions_sha256=prediction_hash(pred)))
                for fit,candidate in options:
                    validation.append(dict(seed=seed,method=method,candidate=candidate.name,validation_pct=fit["validation_pct"],
                                           selected=candidate==path,validation_sha256=file_hash(candidate/"validation.json")))
                status(f"Table 22 ImageNet {profile} {k}-shot seed {seed} {method}: {scores['test']:.2f}%")
        comparisons=[]
        for method in aligned.METHODS:
            selected=[r for r in results if r["method"]==method]
            pct=statistics.mean(r["test_pct"] for r in selected)
            paper=aligned.reference("clip_rn50","imagenet",k,method)
            comparisons.append(dict(method=method,local_pct=pct,paper_pct=paper,gap_pp=pct-paper,
                                    second_pct=statistics.mean(r["second_pct"] for r in selected)))
        write_csv(folder/"per-run.csv",results,list(results[0]))
        write_csv(folder/"validation.csv",validation,list(validation[0]))
        write_csv(folder/"comparison.csv",comparisons,list(comparisons[0]))
        save_tensor(folder/"decisions.pt",dict(paths=images["test_paths"],y=truth,predictions=predictions))
        files=("per-run.csv","validation.csv","comparison.csv","decisions.pt")
        save_json(marker,dict(identity=trial,input_evidence=identity,shots=k,profile=profile,runs=len(results),
                              validation_candidates=len(validation),comparisons=comparisons,files={p:file_hash(folder/p) for p in files}))


def run(shots,profiles,device_name):
    torch.set_num_threads(2)
    inp=inputs.DEST/"inputs"
    txt=inputs.DEST/"text"
    metadata=json.loads((inp/"summary.json").read_text())
    text=json.loads((txt/"summary.json").read_text())
    if (any(file_hash(inp/p)!=h for p,h in metadata["files"].items()) or file_hash(txt/"features.pt")!=text["features"]
            or metadata["test_images"]!=50000 or metadata["duplicate_pairs"]==0 or metadata["classes"]!=1000):
        raise ValueError("The full-class RN50 experiment requires the validated named public support and held-out images")
    images=torch.load(inp/"features.pt",weights_only=True,map_location="cpu",mmap=True)
    texts=torch.load(txt/"features.pt",weights_only=True,map_location="cpu",mmap=True)
    splits=json.loads((inp/"splits.json").read_text())
    identity=dict(image=file_hash(inp/"summary.json"),text=file_hash(txt/"summary.json"))
    device=resolve_device(device_name)
    score_caption_prior(images,texts,identity,device)
    for profile,k in itertools.product(profiles,shots):
        train_cell(images,texts,splits,identity,metadata["original_splits"],k,profile,device)
        from .report import report
        report()
