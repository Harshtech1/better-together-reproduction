"""Recover paired Table 1 decisions for the additional public MultiBench affect benchmarks."""
import json
import pickle
import re
import time
from pathlib import Path

import numpy as np

from . import audit, table1_pairs
from .assets import AFFECT, AFFECT_SHA
from .common import MULTI, OUT, file_hash, run_lock, save_json, status
from .report import write_csv


def test_items(dataset):
    path=MULTI/"data_files"/AFFECT[dataset][0]
    if file_hash(path)!=AFFECT_SHA[dataset]:
        raise ValueError("Unexpected MultiBench release")
    with path.open("rb") as stream:
        test=pickle.load(stream)["test"]
    mask=np.array([text.sum()!=0 for text in test["text"]])
    values=test["labels"][mask].reshape(-1)
    truth=(values>=0 if dataset in ("mosi","mosei") else values>=1).astype("int64")
    official_mosei = None
    if dataset == "mosei":
        from .mosei_sources import FILE, folds
        if FILE.is_file():
            official_mosei = folds()["test"]
    rows=[]
    for position,raw in zip(np.flatnonzero(mask),test["id"][mask],strict=True):
        fields=[x.decode() if isinstance(x,bytes) else str(x) for x in np.asarray(raw).reshape(-1)]
        token=fields[0]
        source_video=None
        if dataset in ("mosi","mosei"):
            match=re.fullmatch(r"([A-Za-z0-9_-]{11})(?:_\d+|\[\d+\])?",token)
            if match:
                source_video=match.group(1)
        if official_mosei is not None:
            if token not in official_mosei:
                raise ValueError("A MultiBench CMU-MOSEI segment falls outside the authors' test split")
            source_video=token
        rows.append(dict(item="|".join(fields),release_index=int(position),source_id=token,
                         source_video=source_video or "",start=fields[1] if len(fields)>1 else "",end=fields[2] if len(fields)>2 else ""))
    if len({r["item"] for r in rows})!=len(rows):
        for r in rows:
            r["item"]=f"{r['release_index']}|{r['item']}"
    return rows,truth


def videos(items,truth,predictions):
    if not all(r["source_video"] for r in items):
        return None,[]
    names,index,counts=np.unique([r["source_video"] for r in items],return_inverse=True,return_counts=True)
    correct={m:np.asarray(p)==truth for m,p in predictions.items()}
    rows=[]
    differences=np.zeros(len(names))
    for seed in range(3):
        a,b=(np.bincount(index,weights=correct[arm][seed],minlength=len(names)).astype(int) for arm in ("unimodal","uml"))
        differences+=(b-a)/3
        rows.extend(dict(source_video=name,seed=seed,segments=int(counts[i]),unimodal_correct=int(a[i]),uml_correct=int(b[i]))
                    for i,name in enumerate(names))
    rng=np.random.default_rng(2025)
    bootstrap=[]
    for _ in range(100):
        draw=rng.integers(0,len(names),size=(200,len(names)))
        bootstrap.extend(100*differences[draw].sum(1)/counts[draw].sum(1))
    lo,hi=np.quantile(bootstrap,[.025,.975])
    return dict(videos=len(names),segments=len(truth),gain_pp=100*differences.sum()/counts.sum(),
                equal_video_gain_pp=float(100*np.mean(differences/counts)),low_pp=float(lo),high_pp=float(hi)),rows


def run(datasets,profiles,device,wait=False):
    pending={(d,p) for d in datasets for p in profiles}
    while pending:
        for ds,profile in sorted(pending):
            name=f"{ds}-{profile}-x-100-0_1_2"
            original=OUT/"reports"/(name+".json")
            if not original.is_file():
                continue
            dest=OUT/"table1-paired"/ds/profile
            with run_lock(dest):
                report_sha=file_hash(original)
                marker=dest/"source-items.json"
                cached=False
                if marker.is_file():
                    old=json.loads(marker.read_text())
                    cached=(old["report_sha256"]==report_sha and old["runner_sha256"]==file_hash(Path(__file__))
                            and all(file_hash(dest/n)==h for n,h in old["files"].items()))
                if not cached:
                    items,truth=test_items(ds)
                    labels,pred,location=audit.multibench(ds,profile,"x",[0,1,2],device,collect=True)
                    if not np.array_equal(labels,truth):
                        raise ValueError("Raw segment IDs do not align with the verified target labels")
                    scores={arm:[pred[arm,s] for s in range(3)] for arm in ("unimodal","uml")}
                    sources=dict(report=report_sha,replay=file_hash(location/"summary.json"),
                                 checkpoints=file_hash(location/"per-checkpoint.csv"),data=AFFECT_SHA[ds])
                    table1_pairs.summarize(ds,dest,[r["item"] for r in items],truth,scores,sources,profile)
                    clustered,by_video=videos(items,truth,scores)
                    write_csv(dest/"source-items.csv",items,list(items[0]))
                    files=["summary.json","source-items.csv","per-seed.csv","predictions.csv"]
                    if by_video:
                        write_csv(dest/"per-video.csv",by_video,list(by_video[0]))
                        files.append("per-video.csv")
                    save_json(marker,dict(report_sha256=report_sha,runner_sha256=file_hash(Path(__file__)),clustered=clustered,
                                          files={p:file_hash(dest/p) for p in files}))
                    if clustered:
                        status(f"{ds} {profile}: {clustered['videos']} source videos, clustered 95% interval "
                               f"[{clustered['low_pp']:+.2f}, {clustered['high_pp']:+.2f}] pp")
            pending.remove((ds,profile))
            from .report import report
            report()
        if pending:
            if not wait:
                raise FileNotFoundError(f"Pending three-seed affect reports: {sorted(pending)}")
            time.sleep(45)
