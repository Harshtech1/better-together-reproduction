"""Cross-check the ImageNet-A and ImageNet-R label masks against each data author's code."""
import ast
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

from . import shift_assets, shift_features
from .assets import download
from .common import DOWNLOADS, atomic_write, file_hash, run_lock, save_json, status
from .report import write_csv


REFERENCES={
    "imagenet_a":("hendrycks/natural-adv-examples","07770705658c3a1c8acce31fd9dbd68f06e297c3",
                  "3cf6003d10e7182806eacf88c704d88ee349bab124b14225e001ce841996722f"),
    "imagenet_r":("hendrycks/imagenet-r","3131cacee97c407bd2ecea15846a67817a64f924",
                  "7ef4a3c00a24e8677233bd25a38ed290f912f8ba5f7b924cd1524692f4151ee6"),
}


def run(fetch=False):
    dest=shift_features.DEST/"target-labels"
    with run_lock(dest):
        mapping,roster=shift_features.synset_labels()
        canonical=sorted(mapping,key=mapping.get)
        evidence,rows={},[]
        for domain,(repo,revision,digest) in REFERENCES.items():
            path=DOWNLOADS/"shift-evaluation"/domain/"eval.py"
            url=f"https://raw.githubusercontent.com/{repo}/{revision}/eval.py"
            if not path.is_file() and fetch:
                atomic_write(path,lambda tmp:download(url,tmp))
            if file_hash(path)!=digest:
                raise ValueError("The published evaluation script changed")
            definitions={node.targets[0].id:node.value for node in ast.parse(path.read_text()).body
                         if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)}
            if domain=="imagenet_a":
                values=ast.literal_eval(definitions["thousand_k_to_200"])
                ids=sorted((i for i in values if values[i]>=0),key=values.get)
                if sorted(values)!=list(range(1000)) or [values[i] for i in ids]!=list(range(200)):
                    raise ValueError("The natural-adversarial ImageNet index map is incomplete")
            else:
                if ast.literal_eval(definitions["all_wnids"])!=canonical:
                    raise ValueError("The ImageNet-R synset order differs from the original 1,000-class roster")
                ids=sorted(mapping[wnid] for wnid in ast.literal_eval(definitions["imagenet_r_wnids"]))
            archive=shift_assets.archive(domain,fetch)
            counts=Counter()
            with tarfile.open(archive) as stream:
                for member in stream:
                    name=PurePosixPath(member.name)
                    if member.isfile() and not name.name.startswith(".") and name.parent.name in mapping:
                        counts[mapping[name.parent.name]]+=1
            if ids!=sorted(counts) or len(ids)!=200 or sum(counts.values())!=shift_assets.SOURCES[domain][1]:
                raise ValueError("The external authors' ordered labels disagree with the archive or canonical indexing")
            evidence[domain]=dict(reference=url,code_sha256=digest,archive_sha256=file_hash(archive),classes=len(ids),images=sum(counts.values()))
            rows.extend(dict(domain=domain,local_label=i,imagenet_label=c,synset=canonical[c],images=counts[c]) for i,c in enumerate(ids))
        write_csv(dest/"classes.csv",rows,list(rows[0]))
        save_json(dest/"summary.json",dict(roster_sha256=roster,implementation=file_hash(Path(__file__)),
                  evidence=evidence,classes_sha256=file_hash(dest/"classes.csv")))
        status("All 400 dataset-specific class indices agree with the authors' independent label maps")
