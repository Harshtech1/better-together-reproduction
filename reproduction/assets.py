"""Download published splits, model revisions and benchmark inputs into the checkout."""
import hashlib
import csv
import io
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from collections import Counter

from .common import DOWNLOADS, MULTI, OUT, VISION, atomic_write, file_hash, run_lock, save_json, status

SPLITS_REV = "c0eccb7baa9ab30ba14629c56eb6ce86e53f1016"
MODELS = {
    "image": ("timm/vit_small_patch14_dinov2.lvd142m", "4610ca143709d58a633b6397a74412c2c3842454"),
    "text": ("openlm-research/open_llama_3b_v2", "bce5d60d3b0c68318862270ec4e794d83308d80a"),
}
SSL_IMAGE = ("timm/vit_base_patch14_dinov2.lvd142m", "4685c99dabffe5affac90bd99dbffd25801ae58d")
CLIP_WEIGHTS = {
    "clip_rn50": ("RN50.pt", "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"),
    "clip_vit_b16": ("ViT-B-16.pt", "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"),
}
AFFECT = {
    "mustard": ("sarcasm.pkl", "1EMBUmUL5B0PTncGx3L-sBElGOmjFBR_h"),
    "mosi": ("mosi_data.pkl", "1_XdzdW8UNG1TTS6QcX10uhoS6N11OBit"),
    "mosei": ("mosei_senti_data.pkl", "180l4pN6XAv8-OAYQ6OrMheFUMwtqUWbz"),
    "ur_funny": ("humor.pkl", "1L5slPmYyhEVtwGyM1kgcFMjeBpXLZGT0"),
}
AFFECT_SHA = {
    "mustard":"dc92424f98f1ac4adca3ec50291f442b08efbad0d741307ed06c50eec74c95d5",
    "mosi":"1a113ad5edc8b9b625a7e29e6b94a97ecade70494c4e022d9f7ba5affca3bbdc",
    "mosei":"31007381c01dd346945ed8a64c7321239de5aaf1ef05bf112e952848a823186d",
    "ur_funny":"def2e5f19e50d7b18fba6c9f73d8f74d788e55845758803f40c0c178b56355c8",
}
OXFORD = "https://www.robots.ox.ac.uk/~vgg/data/"
SUN_ARCHIVE = ("https://huggingface.co/zhengli97/SUN397_Dataset/resolve/"
               "99bbf6ad18ca4f01e47f8f96ca1a8b7e53cb235a/SUN397.tar.gz")
ESC_REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC_URL = "https://codeload.github.com/karolpiczak/ESC-50/zip/" + ESC_REV
AUDIOCLIP_URL = "https://github.com/AndreyGuzhov/AudioCLIP/releases/download/v0.1/AudioCLIP-Partial-Training.pt"
ARCHIVES = {
    "oxford_pets": (OXFORD + "pets/data/images.tar.gz", "oxford-pets-images.tar.gz", "5c4f3ee8e5d25df40f4fd59a7f44e54c", "oxford_pets", "OxfordPets"),
    "dtd": (OXFORD + "dtd/download/dtd-r1.0.1.tar.gz", "dtd-r1.0.1.tar.gz", "fff73e5086ae6bdbea199a49dfb8a4c1", "", "DescribableTextures"),
    "oxford_flowers": (OXFORD + "flowers/102/102flowers.tgz", "102flowers.tgz", "52808999861908f626f3c1f4e79d11fa", "oxford_flowers", "OxfordFlowers"),
    "food101": ("https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz", "food-101.tar.gz", "85eeb15f3717b99a5da872d97d918f87", "", "Food101"),
    "sun397": (SUN_ARCHIVE, "SUN397.tar.gz", "8ca2778205c41d23104230ba66911c7a", "sun397", "SUN397"),
}
SPECIAL = {
    "fgvc_aircraft": (OXFORD+"fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz", "fgvc-aircraft-2013b.tar.gz", "fgvc_aircraft", None),
    "caltech101": ("https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip", "caltech-101.zip", "caltech-101", "Caltech101"),
    "ucf101": ("https://drive.google.com/uc?id=10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O", "UCF-101-midframes.zip", "ucf101", "UCF101"),
    "stanford_cars": ("https://drive.google.com/uc?id=150nwNkg7qXh28yabiqNAOfBMMll7ALlu", "stanford-cars.zip", "stanford_cars", "StanfordCars"),
}


def download(url, dest):
    if "drive.google.com" in url:
        import gdown
        if not gdown.download(url=url, output=str(dest), use_cookies=False, quiet=True):
            raise OSError(f"Download failed for {url}")
    else:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "-o", str(dest), url], check=True)


def verified_archive(url, archive, md5):
    # Keep completed bytes across process exits. prepare() holds a per-asset lock.
    partial = archive.with_name(archive.name + ".part")
    path = archive if archive.exists() else partial
    if path == partial:
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "20",
                        "--speed-limit", "1024", "--speed-time", "120",
                        "--continue-at", "-", "--output", str(partial), url], check=True)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != md5:
            raise ValueError(f"Wrong checksum for {path}")
    if path == partial:
        partial.replace(archive)


def unpack_special(name):
    url, filename, folder, splitname = SPECIAL[name]
    archive = DOWNLOADS / filename
    if not archive.exists():
        atomic_write(archive, lambda p: download(url,p))
    dest = VISION / "data" / folder
    dest.mkdir(parents=True, exist_ok=True)
    marker = OUT / "assets" / name / "source.json"
    if name=="fgvc_aircraft":
        if not (marker.exists() and (dest/"variants.txt").exists()):
            with tarfile.open(archive) as tf:
                for m in tf:
                    prefix = "fgvc-aircraft-2013b/data/"
                    if m.isfile() and m.name.startswith(prefix):
                        m.name=m.name[len(prefix):]
                        tf.extract(m,dest,filter="data")
    elif name=="caltech101":
        with archive.open("rb") as f:
            if hashlib.file_digest(f,"md5").hexdigest()!="3138e1922a9193bfa496528edbbc45d0":
                raise ValueError("Unexpected checksum for Caltech101")
        if not (marker.exists() and (dest/"101_ObjectCategories").is_dir()):
            with zipfile.ZipFile(archive) as zipf:
                member=next(i for i in zipf.namelist() if i.endswith("/101_ObjectCategories.tar.gz"))
                with zipf.open(member) as stream, tarfile.open(fileobj=stream,mode="r|gz") as tf:
                    for m in tf:
                        if m.isfile():
                            tf.extract(m,dest,filter="data")
    else:
        expected = ("cars_train","cars_test") if name=="stanford_cars" else ("UCF-101-midframes",)
        if not (marker.exists() and all((dest/e).is_dir() for e in expected)):
            with zipfile.ZipFile(archive) as zipf:
                for member in zipf.infolist():
                    parts=PurePosixPath(member.filename).parts
                    if member.is_dir() or ".." in parts or parts[0]=="/":
                        continue
                    match=next((i for i,k in enumerate(parts) if k in expected),None)
                    if match is not None and Path(parts[-1]).suffix.lower() in (".jpg", ".png", ".jpeg"):
                        target=dest.joinpath(*parts[match:])
                        target.parent.mkdir(parents=True,exist_ok=True)
                        with zipf.open(member) as src, target.open("wb") as out:
                            shutil.copyfileobj(src,out)
            if not all((dest/e).is_dir() for e in expected):
                raise ValueError(f"Unexpected archive layout in {filename}")
    if splitname:
        split=f"split_zhou_{splitname}.json"
        shutil.copyfile(DOWNLOADS/"cross_modal_adaptation"/"splits"/split,dest/split)
    return dict(url=url,sha256=file_hash(archive),archive=str(archive))


def model_path(kind):
    repo, revision = MODELS[kind]
    return DOWNLOADS / "huggingface" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def esc_metadata(archive):
    prefix = f"ESC-50-{ESC_REV}/"
    with archive.open(prefix + "meta/esc50.csv") as meta:
        rows = list(csv.DictReader(io.TextIOWrapper(meta, encoding="utf-8")))
    counts = Counter((int(r["fold"]), int(r["target"])) for r in rows)
    names = {r["filename"] for r in rows}
    if (len(rows) != 2000 or len(names) != 2000 or
            counts != Counter({(f, c): 8 for f in range(1, 6) for c in range(50)}) or
            any(prefix + "audio/" + f not in archive.NameToInfo for f in names)):
        raise ValueError("ESC-50 metadata disagrees with the official five balanced folds")
    return rows


def prepare(name):
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    with run_lock(OUT / "assets" / name):
        if name in AFFECT:
            filename, drive_id = AFFECT[name]
            path = MULTI / "data_files" / filename
            if not path.exists():
                atomic_write(path, lambda tmp: download("https://drive.google.com/uc?id="+drive_id, tmp))
            digest = file_hash(path)
            if digest != AFFECT_SHA[name]:
                raise ValueError(f"{name} checksum differs from the verified public release")
            details = dict(path=str(path), sha256=digest, bytes=path.stat().st_size, source="https://drive.google.com/open?id="+drive_id)
        elif name == "esc50":
            archive = DOWNLOADS / "ESC-50.zip"
            weights = DOWNLOADS / "AudioCLIP-Partial-Training.pt"
            if not archive.exists():
                atomic_write(archive, lambda p: download(ESC_URL, p))
            with zipfile.ZipFile(archive) as source:
                esc_metadata(source)
            if not weights.exists():
                atomic_write(weights, lambda p: download(AUDIOCLIP_URL, p))
            if weights.stat().st_size != 537302068:
                raise ValueError("AudioCLIP checkpoint size differs from the v0.1 release")
            details = dict(revision=ESC_REV, url=ESC_URL, sha256=file_hash(archive),
                           model_url=AUDIOCLIP_URL, model_sha256=file_hash(weights), recordings=2000)
            if details["model_sha256"] != "1921885b6c3b5de0619f2ef4a9700ecbade758a398b34eb064230c30baef0c75":
                raise ValueError("AudioCLIP weights differ from the verified v0.1 checkpoint")
        elif name in CLIP_WEIGHTS:
            filename, digest = CLIP_WEIGHTS[name]
            path = DOWNLOADS / filename
            url = f"https://openaipublic.blob.core.windows.net/clip/models/{digest}/{filename}"
            def fetch(target):
                download(url, target)
                if file_hash(target) != digest:
                    raise ValueError(f"Unexpected checksum for {filename}")
            if not path.exists():
                atomic_write(path, fetch)
            if file_hash(path) != digest:
                raise ValueError(f"Unexpected checksum for {path}")
            details = dict(url=url, sha256=digest, bytes=path.stat().st_size)
        elif name == "ssl_models":
            from huggingface_hub import snapshot_download
            repo, revision = SSL_IMAGE
            snapshot_download(repo, revision=revision, allow_patterns=["config.json", "model.safetensors"],
                              token=False, cache_dir=str(DOWNLOADS / "huggingface" / "hub"))
            details = dict(repo=repo, revision=revision)
        elif name == "models":
            from huggingface_hub import snapshot_download
            for kind, (repo, revision) in MODELS.items():
                patterns = ["config.json", "model.safetensors"] if kind == "image" else [
                    "config.json", "pytorch_model.bin", "tokenizer*", "special_tokens_map.json"]
                snapshot_download(repo, revision=revision, allow_patterns=patterns, token=False,
                                  cache_dir=str(DOWNLOADS / "huggingface" / "hub"))
            details = MODELS
        elif name == "splits":
            repo = DOWNLOADS / "cross_modal_adaptation"
            if not repo.exists():
                subprocess.run(["git", "clone", "https://github.com/linzhiqiu/cross_modal_adaptation.git", str(repo)], check=True)
            head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            if head != SPLITS_REV:
                subprocess.run(["git", "-C", str(repo), "checkout", "--detach", SPLITS_REV], check=True)
            shutil.copytree(repo / "indices", VISION / "indices", dirs_exist_ok=True)
            details = dict(revision=SPLITS_REV, url="https://github.com/linzhiqiu/cross_modal_adaptation")
        elif name in ARCHIVES:
            url, filename, md5, subfolder, split_name = ARCHIVES[name]
            archive = DOWNLOADS / filename
            verified_archive(url, archive, md5)
            root = VISION / "data"
            directory = root / ("food-101" if name == "food101" else name)
            directory.mkdir(parents=True, exist_ok=True)
            marker = OUT / "assets" / name / "source.json"
            if not marker.exists() or not any(directory.glob("*/*.jpg")) and not (directory / "images").is_dir() and not (directory / "SUN397").is_dir():
                with tarfile.open(archive) as tf:
                    tf.extractall(root / subfolder, members=(m for m in tf if m.isfile() and "/._" not in m.name), filter="data")
            source = DOWNLOADS / "cross_modal_adaptation" / "splits"
            split = f"split_zhou_{split_name}.json"
            shutil.copyfile(source / split, directory / split)
            if name == "oxford_flowers":
                shutil.copyfile(source / "cat_to_name.json", directory / "cat_to_name.json")
            details = dict(url=url, archive=str(archive), md5=md5, sha256=file_hash(archive),
                           split_sha256=file_hash(directory / split))
        elif name in SPECIAL:
            details = unpack_special(name)
        else:
            raise ValueError(f"Unknown asset {name}")
        save_json(OUT / "assets" / name / "source.json", details)
        status(f"Prepared {name}")
