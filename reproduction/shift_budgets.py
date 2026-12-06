"""Fit and evaluate the higher-shot supplemental ImageNet comparisons using source validation."""
import json
import time

from . import imagenet_llama, shift_dino, shift_features
from .common import file_hash, run_lock
from .shift_budget_inputs import DEST, FULL_DOMAINS, SHOTS, prepare, target_name


def completed(root, profile):
    found = {}
    for p in (root / "transfer").glob(f"*/{profile}/*shot/summary.json"):
        with run_lock(p.parent):
            result = json.loads(p.read_text())
            k, domain = result["shots"], result["domain"]
            if k not in SHOTS or domain not in (*FULL_DOMAINS, target_name(k)):
                raise ValueError("An unexpected test cohort appeared in the higher-shot DINOv2 results")
            fit = root / "fits" / profile / f"{k}shot"
            features = root.parent.parent / "features" / domain / "dinov2_small/summary.json"
            if (result["identity"]["features"] != file_hash(features) or
                    any(file_hash(fit / arm / "summary.json") != sha for arm, sha in result["identity"]["fits"].items()) or
                    any(file_hash(p.parent / name) != sha for name, sha in result["files"].items())):
                raise ValueError("A higher-shot transfer result differs from its selected heads or held-out feature bank")
        found[domain, k] = (p.parent, result)
    return found


def study(profiles, feature_device, fit_device, stage="all"):
    from .report import report
    while not all((shift_features.DEST / "features" / domain / "dinov2_small/summary.json").is_file() for domain in FULL_DOMAINS):
        time.sleep(45)
    prepare(feature_device)
    report()
    for profile in profiles:
        groups = (("unimodal",),) if stage == "image-only" else (("unimodal",), shift_dino.METHODS)
        for group in groups:
            if len(group) > 1:
                while not (imagenet_llama.DEST / "summary.json").is_file():
                    time.sleep(45)
            for k in SHOTS:
                domains = (*FULL_DOMAINS, target_name(k))
                ready = completed(DEST, profile)
                if all((d, k) in ready and set(group) <= set(ready[d,k][1]["identity"]["fits"]) for d in domains):
                    continue
                shift_dino.fit(DEST, (k,), profile, group, fit_device)
                for domain in domains:
                    shift_dino.evaluate(DEST, domain, (k,), profile, "cpu")
                report()


def service_complete():
    return all(sum(len(m["identity"]["fits"]) for _, m in completed(DEST, p).values()) == 36 for p in ("pilot", "paper"))
