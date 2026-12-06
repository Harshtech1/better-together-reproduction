"""Re-train the three original MUStARD seeds and retain paired clip-level activations for Figures 10, 11 and 40."""
import json
from pathlib import Path

import numpy as np
import torch

from .common import OUT, environment, file_hash, fingerprint, run_lock, save_json, save_tensor, status
from .replay import archived_multibench


PARTS = ("train","validation","test")
GROUPS = ("all","sarcastic","non_sarcastic")


@torch.inference_mode()
def paired_activations(model,split,batch):
    model.eval()
    output = []
    for ix in torch.arange(len(split)).split(batch):
        x,y = (split.batch(m,ix) for m in (0,1))
        x = model.encoder(model.xproj_in(x)).mean(1)
        y = model.encoder(model.yproj_in(y)).mean(1)
        output.append(torch.stack((x,y),dim=1))
    return torch.cat(output)


def correlations(raw,labels):
    """Compute Pearson r directly from centered clip activations for every epoch and unit."""
    groups = []
    for selected in (np.ones(len(labels),dtype=bool),labels==1,labels==0):
        if np.count_nonzero(selected)<2:
            raise ValueError("A MUStARD correlation group has fewer than two clips")
        scores = []
        for x in raw:
            a,b = np.moveaxis(x.numpy()[selected].astype(np.float64),1,0)
            a -= a.mean(axis=0)
            b -= b.mean(axis=0)
            denom = np.sqrt(np.einsum("ij,ij->j",a,a)*np.einsum("ij,ij->j",b,b))
            scores.append(np.divide(np.einsum("ij,ij->j",a,b),denom,out=np.zeros(denom.shape),where=denom>0))
        groups.append(np.stack(scores))
    return torch.from_numpy(np.stack(groups,axis=1))


def run():
    base = OUT/"analyses/mustard-neurons"
    original = json.loads((base/"latest.json").read_text())
    cfg = original["config"]
    if original["seeds"]!=[0,1,2] or (cfg["zdim"],cfg["epochs"],cfg["dataset"])!=(150,30,"mustard"):
        raise ValueError("The existing MUStARD trajectory has a different scope")
    device = torch.device("cpu")
    if environment(device)!=cfg["environment"]:
        raise ValueError("Neuron replay requires the original training environment")
    runner = archived_multibench(cfg["training_implementation"])
    splits,digest = runner.load_data("mustard",device)
    if digest!=cfg["data_sha256"] or [len(p) for p in splits]!=original["sizes"]:
        raise ValueError("The MUStARD clip file or split sizes changed")
    for rec in original["records"]:
        s = rec["seed"]
        old = base/rec["source"]
        old_meta = json.loads((old/"seed.json").read_text())
        config = dict(cfg,seed=s)
        if (fingerprint(config)!=old.name or old_meta["config"]!=config or file_hash(old/"correlations.pt")!=old_meta["sha256"]):
            raise ValueError(f"The original MUStARD correlation tensor changed for seed {s}")
        dest = OUT/"neuron-replay"/f"seed-{s}"
        with run_lock(dest):
            evidence = dict(config=config,source_sha256=old_meta["sha256"],implementation_sha256=file_hash(Path(__file__)))
            checkpoint = dest/"activations.pt"
            prior_path = dest/"summary.json"
            if prior_path.is_file():
                prior = json.loads(prior_path.read_text())
                if (all(prior[k]==x for k,x in evidence.items()) and prior["activations_sha256"]==file_hash(checkpoint)
                        and prior["correlations_sha256"]==file_hash(dest/"correlations.pt")):
                    continue
            runner.set_seed(s)
            model = runner.build_model(splits[0],config,device)
            def snapshot():
                return [paired_activations(model,p,config["batch_size"]) for p in splits]
            history = [snapshot()]
            for epoch,_ in runner.train_epochs(model,splits[0],config):
                history.append(snapshot())
                if epoch%10==0:
                    status(f"MUStARD clip activation replay seed {s}, epoch {epoch}")
            activations = {k:torch.stack([e[i] for e in history]) for i,k in enumerate(PARTS)}
            labels = {k:torch.from_numpy(split.labels.copy()) for k,split in zip(PARTS,splits,strict=True)}
            values = {k:correlations(activations[k],labels[k].numpy()) for k in PARTS}
            ref = torch.load(old/"correlations.pt",weights_only=True,map_location="cpu")
            replay = torch.stack([values["validation"],values["test"]],dim=1)
            max_error = float((ref-replay).abs().max())
            if replay.shape!=(31,2,3,150) or max_error>1e-8:
                raise ValueError(f"MUStARD seed {s} differs from the archived validation/test correlations by {max_error:g}")
            save_tensor(checkpoint,dict(activations=activations,labels=labels))
            save_tensor(dest/"correlations.pt",values)
            save_json(prior_path,dict(**evidence,seed=s,sizes=original["sizes"],groups=GROUPS,parts=PARTS,
                      epochs=list(range(31)),units=150,archived_values=ref.numel(),max_archived_error=max_error,
                      activations_sha256=file_hash(checkpoint),correlations_sha256=file_hash(dest/"correlations.pt")))
            status(f"MUStARD seed {s} matched all {ref.numel():,} archived Pearson correlations, max error {max_error:.3g}")


if __name__=="__main__":
    run()
