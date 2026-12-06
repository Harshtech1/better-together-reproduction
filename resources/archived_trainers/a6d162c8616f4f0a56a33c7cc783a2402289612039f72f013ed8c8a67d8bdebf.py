"""Acquire the four public, test-only ImageNet distribution shifts from their authors."""
import subprocess
from pathlib import Path

from .common import DOWNLOADS, file_hash, run_lock


SOURCES = {
    "imagenetv2": ("imagenetv2/imagenetv2-matched-frequency.tar.gz", 10000, 1000,
                   "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c",
                   "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/d626240be2538720e83103a0e1178d24aca8b12c/imagenetv2-matched-frequency.tar.gz"),
    "imagenet_sketch": ("imagenet-sketch/data/ImageNet-Sketch.zip", 50889, 1000,
                        "4d3ce6b82a7c48aabf14aeac105eb533e75707f152cc858f55bfc022031a72ed",
                        "https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/0d8b8b5380efe50baae075842505918ad43c88fe/data/ImageNet-Sketch.zip"),
    "imagenet_a": ("imagenet-a/imagenet-a.tar", 7500, 200,
                   "3bb3632277e6ba6392ea64c02ddbf4dd2266c9caffd6bc09c9656d28f012589e",
                   "https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar"),
    "imagenet_r": ("imagenet-r/imagenet-r.tar", 30000, 200,
                   "18c6bf493b39a0d975d48e587437f562caab9c52ae6327dcfa9dd8eb54aa1b52",
                   "https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar"),
}

V2_SOURCE="https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/d626240be2538720e83103a0e1178d24aca8b12c/"
SUPPLEMENTAL={
    "v2_threshold": ("imagenetv2/imagenetv2-threshold0.7.tar.gz",10000,1000,
                     "32142bfe998f9cfa4141be691f6a80eeb1e27b24bd532a668eb08c26d98897a2",V2_SOURCE+"imagenetv2-threshold0.7.tar.gz"),
    "v2_top": ("imagenetv2/imagenetv2-top-images.tar.gz",10000,1000,
               "85e4ace30f3f0d660152062254b8759dda66267b27f7ec0fd8d5768f1073a04b",V2_SOURCE+"imagenetv2-top-images.tar.gz"),
}

def archive(domain, fetch=False):
    relative, _, _, sha256, url = (SOURCES | SUPPLEMENTAL)[domain]
    path = DOWNLOADS / relative
    with run_lock(path.parent):
        if not path.is_file() and fetch:
            partial = Path(str(path) + ".part")
            subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "15", "--continue-at", "-",
                            "--speed-time", "90", "--speed-limit", "1024", "-o", str(partial), url], check=True)
            if file_hash(partial) != sha256:
                raise ValueError(f"Downloaded {domain} archive differs from its published checksum")
            partial.replace(path)
        if file_hash(path) != sha256:
            raise ValueError(f"Unexpected {domain} archive")
    return path
