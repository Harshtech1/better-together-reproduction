"""Score source-validation winners when both their training report and target images are available."""
import json
import subprocess
import sys
import time
from pathlib import Path

from .common import OUT, ROOT, file_hash


DOMAINS = ("imagenetv2", "imagenet_a", "imagenet_r", "imagenet_sketch")
SHOTS = (1, 2, 4, 8, 16)
SOURCE = {"clip_vit_b16": "imagenet-vitb16/table23", "clip_rn50": "imagenet-rn50/table22"}
BASE = OUT / "imagenet-shifts"


def grid_ready(target, source, inputs, implementation):
    if not target.is_file():
        return False
    result = json.loads(target.read_text())
    identity = result["identity"]
    return (identity["source_cohort"] == file_hash(source) and identity["inputs"] == inputs
            and identity["implementation"] == implementation and identity["evaluation_device"] == "cpu"
            and all((target.parent / path).is_file() and file_hash(target.parent / path)==sha
                    for path,sha in result["files"].items()))


def run(wait):
    while True:
        finished = 0
        changed = False
        predictor = file_hash(Path(__file__).with_name("shift_evaluation.py"))
        auditor = file_hash(Path(__file__).with_name("shift_caption_prior.py"))
        for domain in DOMAINS:
            for encoder, release in SOURCE.items():
                feature = BASE / "features" / domain / encoder / "summary.json"
                if not feature.is_file():
                    continue
                inputs = json.loads(feature.read_text())["files"]
                transfer = BASE / "transfer" / domain / encoder
                pending = []
                for shots in SHOTS:
                    name = f"{shots}shot"
                    source = OUT / release / "paper" / name / "summary.json"
                    if source.is_file():
                        target = transfer / "paper" / name / "summary.json"
                        if grid_ready(target, source, inputs, predictor):
                            finished += 1
                        else:
                            pending.append(str(shots))
                if pending:
                    subprocess.run([sys.executable, "-u", "reproduce.py", "shift-transfer", "--domain", domain,
                                    "--encoder", encoder, "--profiles", "paper", "--shots", *pending], cwd=ROOT, check=True)
                    changed = True
                    finished += len(pending)

                fixed = {f"{k}shot": transfer / "pilot" / f"{k}shot" / "summary.json" for k in SHOTS}
                if all(path.is_file() for path in fixed.values()):
                    saved = BASE / "caption-prior" / domain / encoder / "summary.json"
                    prior = json.loads(saved.read_text()) if saved.is_file() else {}
                    identity = prior.get("identity", {})
                    text = json.loads((OUT/Path(release).parent/"text/summary.json").read_text())
                    text_sha = text["files"]["features.pt"] if "files" in text else text["features"]
                    if (identity.get("cells") != {k: file_hash(p) for k, p in fixed.items()}
                            or identity.get("implementation") != auditor or identity.get("target") != file_hash(feature)
                            or identity.get("text_sha256") != text_sha or
                            not all((saved.parent / p).is_file() and file_hash(saved.parent/p)==sha
                                    for p,sha in prior.get("files",{}).items())):
                        subprocess.run([sys.executable, "-u", "reproduce.py", "shift-caption-prior",
                                        "--domain", domain, "--encoder", encoder], cwd=ROOT, check=True)
                        changed = True
                    finished += 1
        if changed:
            subprocess.run([sys.executable, "reproduce.py", "report"], cwd=ROOT, check=True)
        if not wait or finished == len(DOMAINS) * len(SOURCE) * (len(SHOTS) + 1):
            return
        time.sleep(45)
