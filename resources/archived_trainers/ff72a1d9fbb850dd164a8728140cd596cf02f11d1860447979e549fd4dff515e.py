"""Test inclusion of the class token in the Table 1 Oxford Pets readout at the six fixed encoders."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, status
from .report import write_csv
from .ssl_vision import SequenceUML
from .table1_pairs import METHODS, digest, paired_interval, read_csv
from .table1_readout import PARTS, save_arrays


@torch.inference_mode()
def patch_means(model,raw,original,tokens,device):
    """Causality permits recomputing the position-zero output independently of later image patches."""
    first = np.concatenate([model.encode(batch[:,None].to(device),"image")[:,0].cpu().numpy()
                            for batch in torch.from_numpy(raw).split(128)])
    count = tokens.shape[1]
    if count!=257 or original.shape!=first.shape:
        raise ValueError("Expected 256 visual patches and one class token per Oxford image")
    recovered = ((count*original.astype(np.float64)-first)/(count-1)).astype(np.float32)
    indices = [0,len(raw)//2,len(raw)-1]
    sampled = torch.from_numpy(np.array(tokens[indices],copy=True)).to(device)
    if not np.array_equal(sampled[:,0].cpu().numpy(),raw[indices]):
        raise ValueError("The archived class tokens differ from their full sequences")
    exact = model.encode(sampled,"image").cpu().numpy()
    errors = []
    for a,b in ((first[indices],exact[:,0]),(original[indices],exact.mean(1)),(recovered[indices],exact[:,1:].mean(1))):
        np.testing.assert_allclose(a,b,rtol=2e-4,atol=5e-5)
        errors.append(float(np.max(abs(a-b))))
    return recovered,errors


def run(device_name):
    source = OUT/"table1-readout/oxford_pets"
    dest = source/"patch-pooling"
    paired = OUT/"table1-paired/oxford_pets"
    device = resolve_device(device_name)
    with run_lock(dest):
        reference = json.loads((source/"summary.json").read_text())
        if any(file_hash(source/p)!=h for p,h in reference["files"].items()):
            raise ValueError("A source Table 1 readout artifact differs")
        design = dict(source=file_hash(source/"summary.json"),original_predictions=file_hash(paired/"predictions.csv"),
                      implementation=file_hash(Path(__file__)),seeds=[0,1,2],readout="All 257 outputs versus 256 spatial outputs. "
                      "Keep the class token in the encoder input and preserve all six previously trained models. "
                      "Refit the identical training-only logistic classifier at both poolings. "
                      "Evaluate all original Oxford splits. This is exploratory after the original fixed result.")
        save_json(dest/"design.json",design)
        roster = json.loads((source/"items.json").read_text())
        original = {(int(r["seed"]),r["item"]):r for r in read_csv(paired/"predictions.csv")}
        labels = {p:np.array(roster[p]["labels"]) for p in PARTS}
        with np.load(source/"raw.npz") as data:
            raw = {p:data["x_"+p] for p in PARTS}
        tokens = {}
        checks,per_run,decisions,heads,held = [],[],[],{},{}
        for arm in METHODS:
            for seed in range(3):
                ref=reference["inputs"]["original_models"][f"{arm}-{seed}"]
                folder=OUT/"ssl/candidates"/ref["candidate"]
                config=json.loads((folder/"validation.json").read_text())["config"]
                if (fingerprint(config)!=ref["candidate"] or file_hash(folder/"model.pt")!=ref["checkpoint_sha256"]
                        or file_hash(folder/"probe.pt")!=ref["probe_sha256"] or (config["method"],config["seed"])!=(arm,seed)):
                    raise ValueError("An original Oxford encoder or classifier changed")
                cache=OUT/"ssl/tokens"/config["tokens"]
                if not tokens:
                    for part in PARTS:
                        f=cache/(part+".npy")
                        if file_hash(f)!=reference["inputs"]["patch_sha256"][part]:
                            raise ValueError("The full Oxford token sequences differ")
                        tokens[part]=np.load(f,mmap_mode="r")
                model=SequenceUML(config["image_dim"],config["text_dim"],config["positions"]).to(device)
                model.load_state_dict(torch.load(folder/"model.pt",map_location=device,weights_only=True))
                model.eval()
                with np.load(source/f"{arm}-{seed}.npz") as archived:
                    full={part:archived["x_"+part] for part in PARTS}
                    old={part:archived["classes"][archived["p_"+part].argmax(1)] for part in PARTS}
                patch={}
                for part in PARTS:
                    patch[part],errors=patch_means(model,raw[part],full[part],tokens[part],device)
                    checks.append(dict(method=arm,seed=seed,split=part,checked_images=3,cls_max_error=errors[0],
                                       full_mean_max_error=errors[1],patch_mean_max_error=errors[2]))
                for pooling,features in (("all_257",full),("patches_256",patch)):
                    probe=LogisticRegression(max_iter=1000,random_state=seed).fit(features["train"],labels["train"])
                    for name,tensor in (("weights",probe.coef_),("bias",probe.intercept_),("classes",probe.classes_)):
                        heads[f"{arm}-{seed}-{pooling}-{name}"]=tensor
                    for part in PARTS:
                        pred=probe.predict(features[part])
                        if pooling=="all_257" and not np.array_equal(pred,old[part]):
                            raise ValueError("Refitting the original all-token classifier changed its decisions")
                        per_run.append(dict(method=arm,seed=seed,pooling=pooling,split=part,correct=int((pred==labels[part]).sum()),
                                            images=len(pred),accuracy_pct=100*(pred==labels[part]).mean(),iterations=int(probe.n_iter_.max()),
                                            checkpoint_sha256=ref["checkpoint_sha256"],predictions_sha256=digest(pred)))
                        if part=="test":
                            for item,y,z in zip(roster[part]["items"],labels[part],pred,strict=True):
                                if pooling=="all_257" and int(original[seed,item][arm])!=z:
                                    raise ValueError("An original Oxford test prediction changed")
                                decisions.append(dict(method=arm,seed=seed,pooling=pooling,item=item,label=int(y),prediction=int(z)))
                            held[arm,seed,pooling]=pred==labels[part]
                status(f"Oxford patch pooling replayed {arm} seed {seed}")
        comps=[]
        for arm,pool,control,control_pool in (("uml","all_257","unimodal","all_257"),
                                             ("uml","patches_256","unimodal","patches_256"),
                                             ("uml","patches_256","uml","all_257"),("unimodal","patches_256","unimodal","all_257")):
            before,after=(np.stack([held[m,s,p] for s in range(3)]) for m,p in ((control,control_pool),(arm,pool)))
            delta=after.astype(int)-before
            lo,hi=paired_interval(delta)
            comps.append(dict(method=arm,pooling=pool,control=control,control_pooling=control_pool,
                              method_pct=100*after.mean(),control_pct=100*before.mean(),gain_pp=100*delta.mean(),low_pp=lo,high_pp=hi))
        for name,rows in (("per-run.csv",per_run),("predictions.csv",decisions),("full-forward-checks.csv",checks),("comparison.csv",comps)):
            write_csv(dest/name,rows,list(rows[0]))
        save_arrays(dest/"heads.npz",heads)
        files=("design.json","per-run.csv","predictions.csv","full-forward-checks.csv","comparison.csv","heads.npz")
        save_json(dest/"summary.json",dict(source=design["source"],runtime=environment(device),comparisons=comps,
                  original_test_decisions=len(original)*2,files={n:file_hash(dest/n) for n in files}))
