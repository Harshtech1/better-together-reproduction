"""Check v1 Tables 3 and 4 and identify identical visual inputs across Table 1 splits."""
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .assets import model_path
from .common import OUT, ROOT, VISION, environment, file_hash, run_lock, save_json, save_tensor, status
from .coverage import PUBLIC_VISION
from .features import benchmark, load_features, names_and_labels, text_examples, verify_splits
from .report import write_csv
from .table1_pairs import paired_interval, read_csv


PDF = ROOT.parent / "Stronger Unimodal Models.pdf"
PDF_SHA = "6d6f0440bf48c4b0fe1b66f60e031df4937e21a3df95c778a10e4cacd4856e4a"
PARTS = ("train","val","test")
NAMES = dict(Caltech101="caltech101", OxfordPets="oxford_pets", StanfordCars="stanford_cars",
             Food101="food101", FGVCAircraft="fgvc_aircraft", SUN397="sun397", DTD="dtd", UCF101="ucf101",
             ImageNet="imagenet", **{"Oxford Flowers":"oxford_flowers"})


def page(pdf, number):
    if file_hash(pdf) != PDF_SHA:
        raise ValueError("The appendix input audit expects the original arXiv v1 PDF")
    return subprocess.check_output(["pdftotext","-layout","-f",str(number),"-l",str(number),str(pdf),"-"], text=True)


def table3_reference(pdf):
    rows = {}
    for name,values in re.findall(r"^\s*([^\[\n]+?) \[[^\n]+?\]\s+([\d,.M/NA ]+)$", page(pdf,22), re.MULTILINE):
        if name.strip() in NAMES:
            rows[NAMES[name.strip()]] = dict(zip(("classes",*PARTS),values.split(),strict=True))
    if set(rows) != set(NAMES.values()):
        raise ValueError("Could not read all ten Table 3 rows")
    return rows


def printed_captions(pdf):
    lines = page(pdf,23).split(" Class                   Examples\n",1)[1].split("\n\n",1)[0]
    current, result = None, []
    for line in lines.splitlines():
        cls, sentence = line[:25].strip(), line[25:].strip()
        if cls:
            current = cls
        if not current or not sentence:
            raise ValueError(f"Invalid Table 4 row in {pdf}")
        result.append((current,sentence))
    if sorted(Counter(k for k,_ in result).values()) != [4]*5:
        raise ValueError("Expected five classes with four printed Oxford Pets descriptions per class")
    return result


def normalized(sentence):
    chars = str.maketrans({"“":'"',"”":'"',"’":"'","‘":"'","‐":"-","‑":"-","–":"-","—":"-"})
    return " ".join(unicodedata.normalize("NFKC",sentence).translate(chars).split())


def check_captions(pdf, device):
    from .llama_stream import embeddings
    dest = OUT / "appendix-inputs/table4"
    with run_lock(dest):
        printed = printed_captions(pdf)
        bench = benchmark("oxford_pets")
        texts, labels, missing = text_examples(bench, "oxford_pets")
        cache, meta = load_features("oxford_pets","text")
        if missing or not torch.equal(cache["y"],torch.tensor(labels)):
            raise ValueError("Released Oxford Pets caption classes differ from the frozen cache")
        # Preserve the typography for the model's tokenizer. Normalization below is for string matching only.
        encoded = embeddings(model_path("text"), [s for _,s in printed], device, 16)
        scores = torch.nn.functional.normalize(encoded.double()) @ torch.nn.functional.normalize(cache["x"].double()).T
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite Table 4 caption comparison")
        classes = {v.replace("_"," ").casefold(): k for k,v in bench.lab2cname.items()}
        rows = []
        for i,(name,sentence) in enumerate(printed):
            label = classes[name.casefold()]
            indices = [j for j,y in enumerate(labels) if y==label]
            exact = [j for j in indices if texts[j]==sentence]
            normal = [j for j in indices if normalized(texts[j])==normalized(sentence)]
            all_best = int(scores[i].argmax())
            within = indices[int(scores[i,indices].argmax())]
            if exact and min(float(scores[i,j]) for j in exact)<.99999:
                raise ValueError("Re-encoded verbatim Table 4 caption disagrees with its saved feature")
            rows.append(dict(figure_row=i+1, breed=name, label=label, printed_sha256=hashlib.sha256(sentence.encode()).hexdigest(),
                        verbatim_cache_ids=" ".join(map(str,exact)), typography_normalized_cache_ids=" ".join(map(str,normal)),
                        nearest_class_row=within, nearest_class_cosine=float(scores[i,within]),
                        nearest_all_row=all_best, nearest_all_label=labels[all_best], nearest_all_cosine=float(scores[i,all_best])))
        write_csv(dest / "captions.csv", rows, list(rows[0]))
        save_tensor(dest / "printed-embeddings.pt", encoded)
        save_json(dest / "summary.json", dict(pdf_sha256=file_hash(pdf),page=23,printed_examples=len(rows),
                  printed_classes=len(set(r["label"] for r in rows)),
                  released_captions=len(texts),verbatim=sum(bool(r["verbatim_cache_ids"]) for r in rows),
                  typography_normalized=sum(bool(r["typography_normalized_cache_ids"]) for r in rows),
                  nearest_same_class=sum(r["label"]==r["nearest_all_label"] for r in rows),
                  cache_sha256=meta["sha256"],cupl_sha256=file_hash(VISION/"descriptions/cupl/descriptors_oxford_pets.json"),
                  encoder_sha256=file_hash(model_path("text")/"pytorch_model.bin"),runtime=environment(device),
                  comparison_sha256=file_hash(dest/"captions.csv"),printed_embeddings_sha256=file_hash(dest/"printed-embeddings.pt"),
                  implementation_sha256=file_hash(Path(__file__))))
        status(f"Table 4 checked {len(rows)} printed caption embeddings against all {len(texts)} released rows")


def duplicate_summary(records, field):
    groups = defaultdict(list)
    for row in records:
        groups[row[field]].append(row)
    repeated = [group for group in groups.values() if len(group)>1]
    cross = [group for group in repeated if len({r["split"] for r in group})>1]
    train = {r[field] for r in records if r["split"]=="train"}
    val = {r[field] for r in records if r["split"]=="val"}
    return dict(distinct=len(groups), repeated_groups=len(repeated), cross_split_groups=len(cross),
                conflicting_label_groups=sum(len({r["label"] for r in group})>1 for group in repeated),
                train_test_overlap_items=sum(r[field] in train for r in records if r["split"]=="test"),
                val_test_overlap_items=sum(r[field] in val for r in records if r["split"]=="test"))


def check_images(pdf):
    reference = table3_reference(pdf)
    dest = OUT / "appendix-inputs/table3"
    with run_lock(dest):
        rows, hashes = [], {}
        for ds in PUBLIC_VISION:
            bench = benchmark(ds)
            verify_splits(bench)
            records = []
            feature_meta = json.loads((OUT / "features" / ds / "image.json").read_text())
            feature_path = OUT / "features" / ds / feature_meta["cache"]
            if file_hash(feature_path) != feature_meta["sha256"]:
                raise ValueError(f"Changed frozen image cache for {ds}")
            features = torch.load(feature_path,weights_only=True,map_location="cpu",mmap=True)
            counts = dict(classes=bench.num_classes)
            for part in PARTS:
                roster = names_and_labels(getattr(bench,part))
                names, labels = zip(*roster)
                if list(names) != features[part]["paths"] or list(labels) != features[part]["y"].tolist():
                    raise ValueError(f"Image rows differ between the published split and frozen features for {ds} {part}")
                counts[part] = len(names)
                for i,(name,label) in enumerate(roster):
                    path = VISION / "data" / name
                    records.append(dict(split=part,index=i,path=name,label=label,bytes=path.stat().st_size,sha256=file_hash(path)))
            paper = {k:int(v.replace(",","")) for k,v in reference[ds].items()}
            row = dict(dataset=ds, **counts, **{"paper_"+k:v for k,v in paper.items()},
                       matched_fields=sum(counts[k]==v for k,v in paper.items()), **duplicate_summary(records,"sha256"),
                       image_cache_sha256=feature_meta["sha256"])
            rows.append(row)
            write_csv(dest / (ds+".csv"), records, list(records[0]))
            hashes[ds] = file_hash(dest / (ds+".csv"))
            status(f"Table 3 {ds}, hashed {len(records):,} files, matched {row['matched_fields']}/4 published counts")
        write_csv(dest / "comparison.csv", rows, list(rows[0]))
        save_json(dest / "summary.json", dict(pdf_sha256=file_hash(pdf),page=22,public_datasets=len(rows),
                  matched_fields=sum(r["matched_fields"] for r in rows),eligible_fields=4*len(rows),
                  reference_only={"imagenet":reference["imagenet"]},raw_images=sum(sum(r[p] for p in PARTS) for r in rows),
                  cross_split_file_groups=sum(r["cross_split_groups"] for r in rows),per_dataset_sha256=hashes,
                  comparison_sha256=file_hash(dest/"comparison.csv"),implementation_sha256=file_hash(Path(__file__))))


def tensor_digest(values):
    array = np.ascontiguousarray(values,dtype="<f4")
    signature = json.dumps(list(array.shape)).encode() + b"\n"
    return hashlib.sha256(signature + array.tobytes()).hexdigest()


def exact_inputs(dataset, roster):
    if dataset=="mustard":
        from .multibench import load_data
        splits, source = load_data(dataset,torch.device("cpu"))
        for part, data in zip(PARTS,splits):
            if data.labels.tolist() != roster[part]["labels"] or roster[part]["items"] != [str(i) for i in range(len(data))]:
                raise ValueError("MUStARD input roster differs from the readout trial")
            for index,length in enumerate(data.lengths[0].tolist()):
                yield part,index,tensor_digest(data.features[0][index,:length].numpy()),source
    else:
        from engine.datasets.utils import DatasetWrapper
        from engine.transforms.default import build_transform
        bench = benchmark(dataset)
        for part in PARTS:
            data = getattr(bench,part)
            native = names_and_labels(data)
            if native != list(zip(roster[part]["items"],roster[part]["labels"],strict=True)):
                raise ValueError("Oxford Pets image order differs from the readout trial")
            wrapped = DatasetWrapper(data,build_transform("crop"))
            for index,(name,_) in enumerate(native):
                yield part,index,tensor_digest(wrapped[index]["img"].numpy()),file_hash(VISION/"data"/name)


def retained_test(records):
    excluded = {r["visual_sha256"] for r in records if r["split"]!="test"}
    labels, first = defaultdict(set), {}
    for r in records:
        labels[r["visual_sha256"]].add(r["label"])
    keep = []
    for r in records:
        if r["split"]!="test":
            continue
        key = r["visual_sha256"]
        reason = ("seen_in_train_or_val" if key in excluded else "conflicting_labels" if len(labels[key])!=1 else
                  "repeat_in_test" if key in first else "retained")
        r["test_sensitivity"] = reason
        first.setdefault(key,r["index"])
        if reason=="retained":
            keep.append(r["index"])
    return keep


def check_table1_inputs():
    from .table1_readout import ARMS
    for ds in ("mustard","oxford_pets"):
        source = OUT / "table1-readout" / ds
        dest = OUT / "appendix-inputs/table1" / ds
        with run_lock(dest):
            base = json.loads((source / "summary.json").read_text())
            if any(base["files"][f] != file_hash(source / f) for f in ("items.json","predictions.csv","raw.npz")):
                raise ValueError("Original readout trial evidence changed")
            roster = json.loads((source/"items.json").read_text())
            with np.load(source/"raw.npz") as archived:
                raw = {p:archived["x_"+p] for p in PARTS}
            records = [dict(split=p,index=i,item=roster[p]["items"][i],label=roster[p]["labels"][i],
                            visual_sha256=sha,raw_probe_input_sha256=tensor_digest(raw[p][i]),
                            source_file_sha256=source_sha,test_sensitivity="") for p,i,sha,source_sha in exact_inputs(ds,roster)]
            keep = retained_test(records)
            old = [r for r in read_csv(source/"predictions.csv") if r["split"]=="test"]
            decision = {m:[] for m in ARMS}
            for s in range(3):
                rows = [r for r in old if int(r["seed"])==s]
                if [r["item"] for r in rows] != roster["test"]["items"]:
                    raise ValueError("Readout decisions and test input identities disagree")
                for m in ARMS:
                    decision[m].append([int(rows[i][m])==int(rows[i]["label"]) for i in keep])
            correct = {m:np.asarray(v,dtype=int) for m,v in decision.items()}
            diff = correct["uml_raw"]-correct["uml"]
            write_csv(dest/"sample-identities.csv",records,list(records[0]))
            save_json(dest/"summary.json",dict(dataset=ds,test_items=len(roster["test"]["items"]),retained=len(keep),
                      excluded=Counter(r["test_sensitivity"] for r in records if r["split"]=="test" and r["test_sensitivity"]!="retained"),
                      visual_inputs=duplicate_summary(records,"visual_sha256"),raw_probe_inputs=duplicate_summary(records,"raw_probe_input_sha256"),
                      retained_test_pct={m:100*float(v.mean()) for m,v in correct.items()},gain_over_uml_pp=100*float(diff.mean()),
                      item_interval_pp=paired_interval(diff),readout_sha256=file_hash(source/"summary.json"),
                      identities_sha256=file_hash(dest/"sample-identities.csv"),implementation_sha256=file_hash(Path(__file__))))
            status(f"Table 1 {ds}, {len(keep)}/{len(roster['test']['items'])} distinct test inputs absent from train and validation")
