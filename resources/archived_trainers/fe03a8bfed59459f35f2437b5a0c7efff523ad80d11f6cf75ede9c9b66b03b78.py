"""Pair Table 1 decisions by Oxford breed, species and type of classification error."""
import csv
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

from .assets import verified_archive
from .common import DOWNLOADS, OUT, file_hash, run_lock, save_json, status
from .report import write_csv


URL = "https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz"
SHA = "52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91"
ARMS = ("unimodal","uml","raw","unimodal_raw","uml_raw")
CONTRASTS = (("uml","unimodal"),("uml_raw","uml"),("uml_raw","raw"),("uml_raw","unimodal_raw"))


def annotations(path):
    items,classes = {},{}
    with tarfile.open(path,"r:gz") as archive:
        for part in ("trainval","test"):
            raw = archive.extractfile(f"annotations/{part}.txt").read().decode("utf-8")
            for line in raw.splitlines():
                key,label,species,breed_id = line.split()
                label = int(label)-1
                name = key.rsplit("_",1)[0].lower()
                values = (name,{"1":"cat","2":"dog"}[species],int(breed_id))
                if key in items or (label in classes and classes[label]!=values):
                    raise ValueError("A released Oxford pet ID or breed has conflicting annotations")
                classes[label] = values
                items[key] = (part,label)
    if len(items)!=7349 or sorted(classes)!=list(range(37)):
        raise ValueError("Expected the 7,349 official Oxford images and 37 breeds")
    return items,classes


def breed_interval(delta,labels,chosen):
    labels,delta = labels[chosen],delta[:,chosen]
    keys = np.unique(labels)
    counts = np.array([(labels==k).sum() for k in keys])
    change = np.array([delta[:,labels==k].mean(axis=0).sum() for k in keys])
    draws = np.random.default_rng(251008492).integers(len(keys),size=(20000,len(keys)))
    bootstrap = 100*change[draws].sum(1)/counts[draws].sum(1)
    lo,hi = np.quantile(bootstrap,[.025,.975])
    return dict(breeds=len(keys), images=int(counts.sum()), gain_pp=float(100*change.sum()/counts.sum()),
                equal_breed_gain_pp=float(100*np.mean(change/counts)),breeds_improved=int((change>1e-9).sum()),
                breeds_tied=int((abs(change)<1e-9).sum()),breeds_decreased=int((change < -1e-9).sum()),
                low_pp=float(lo),high_pp=float(hi))


def run(fetch=False):
    base = OUT/"table1-readout/oxford_pets"
    dest = base/"breeds"
    with run_lock(dest):
        path = DOWNLOADS/"oxford-pets-annotations.tar.gz"
        if fetch and not path.is_file():
            verified_archive(URL,path,"95a8c909bbe2e81eed6a22bccdf3f68f")
        if file_hash(path)!=SHA:
            raise ValueError("The Oxford author annotations differ from the TFDS SHA-256")
        source = json.loads((base/"summary.json").read_text())
        if any(file_hash(base/p)!=source["files"][p] for p in ("items.json","predictions.csv","per-seed.csv")):
            raise ValueError("The registered Oxford Pets comparison has different decisions or image order")
        canonical,classes = annotations(path)
        roster = json.loads((base/"items.json").read_text())
        items,keys = [],set()
        for part,values in roster.items():
            for ref,label in zip(values["items"],values["labels"],strict=True):
                key = Path(ref).stem
                if canonical[key]!=(("test" if part=="test" else "trainval"),label) or key in keys:
                    raise ValueError(f"Released Oxford split or breed differs for {ref}")
                keys.add(key)
                name,species,breed_id = classes[label]
                items.append(dict(item=ref,split=part,label=label,breed=name,species=species,official_breed_id=breed_id))
        if keys!=set(canonical):
            raise ValueError("Missing Oxford image in the local roster")
        write_csv(dest/"items.csv",items,list(items[0]))
        with (base/"predictions.csv").open(newline="") as stream:
            test = [r for r in csv.DictReader(stream) if r["split"]=="test"]
        by_key = {(int(r["seed"]),r["item"]):r for r in test}
        names = roster["test"]["items"]
        labels = np.array(roster["test"]["labels"])
        if (len(by_key)!=len(test) or len(test)!=3*len(names)
                or any(int(by_key[s,n]["label"])!=y for s in range(3) for n,y in zip(names,labels,strict=True))):
            raise ValueError("The three Oxford model seeds must have exactly the same test photographs")
        predictions = {arm:np.array([[int(by_key[s,n][arm]) for n in names] for s in range(3)]) for arm in ARMS}
        species = np.array([classes[k][1] for k in range(37)])
        correct = {arm:p==labels for arm,p in predictions.items()}
        states = {arm:np.where(correct[arm],"correct_breed",np.where(species[p]==species[labels],
                            "wrong_breed_same_species","wrong_species")) for arm,p in predictions.items()}
        if any(abs(100*correct[m].mean()-source["results"]["test_pct"][m])>1e-9 for m in ARMS):
            raise ValueError("The breed scores do not exactly reconstruct the original trial")
        per_breed,transitions,summary = [],[],[]
        for label,(breed,sp,_) in sorted(classes.items()):
            chosen = labels==label
            for seed in range(3):
                per_breed.append(dict(label=label,breed=breed,species=sp,seed=seed,images=int(chosen.sum()),
                                      **{m+"_correct":int(v[seed,chosen].sum()) for m,v in correct.items()}))
        for arm,base_arm in CONTRASTS:
            delta = correct[arm].astype(int)-correct[base_arm]
            for sp in ("all","cat","dog"):
                chosen = np.ones(len(labels),dtype=bool) if sp=="all" else species[labels]==sp
                summary.append(dict(treatment=arm,control=base_arm,species=sp,treatment_pct=100*correct[arm][:,chosen].mean(),
                                    control_pct=100*correct[base_arm][:,chosen].mean(),**breed_interval(delta,labels,chosen)))
                if sp!="all":
                    for s in range(3):
                        pairs = Counter(zip(states[base_arm][s,chosen],states[arm][s,chosen],strict=True))
                        transitions.extend(dict(treatment=arm,control=base_arm,seed=s,species=sp,
                                                before=a,after=b,images=n) for (a,b),n in sorted(pairs.items()))
        for filename,rows in (("per-breed.csv",per_breed),("error-transitions.csv",transitions),("comparison.csv",summary)):
            write_csv(dest/filename,rows,list(rows[0]))
        save_json(dest/"summary.json",dict(source_sha256=file_hash(base/"summary.json"),annotations_sha256=SHA,url=URL,
                  implementation=file_hash(Path(__file__)),images=7349,test_images=len(labels),comparisons=summary,
                  files={p:file_hash(dest/p) for p in ("items.csv","per-breed.csv","error-transitions.csv","comparison.csv")}))
        for r in summary:
            if r["species"]=="all":
                status(f"Oxford {r['treatment']} against {r['control']}: {r['gain_pp']:+.2f} pp, "
                       f"{r['breeds_improved']}/{r['breeds']} breeds improve, interval [{r['low_pp']:+.2f},{r['high_pp']:+.2f}]")
