"""Check core dependencies and execute a small operation on the requested device."""
import argparse
import importlib
import platform
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    errors = []
    print(f"Python {platform.python_version()}, {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 11):
        errors.append("Python 3.11 or newer is required")
    if platform.system() != "Linux":
        errors.append("Use Linux (or a Linux environment with GPU access). The runners use fcntl.")
    for name in ("torch", "torchvision", "numpy", "scipy", "sklearn", "timm", "transformers",
                 "huggingface_hub", "sentencepiece", "safetensors", "ftfy", "yaml", "PIL",
                 "pandas", "pyarrow", "matplotlib", "gdown", "h5py", "tqdm", "ignite", "librosa"):
        try:
            module = importlib.import_module(name)
            print(f"OK {name}: {getattr(module, '__version__', 'imported')}")
        except Exception as error:
            errors.append(f"{name}: {type(error).__name__}: {error}")
    for executable in ("git", "curl"):
        if not shutil.which(executable):
            errors.append(f"Missing command: {executable}")
    try:
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to this Python interpreter")
        x = torch.eye(3, device=args.device)
        torch.testing.assert_close(x @ x, x)
        if args.device == "cuda":
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            print(f"GPU: {torch.cuda.get_device_name(0)}; free {free/2**30:.1f} / {total/2**30:.1f} GiB")
        print(f"PASS tensor execution on {args.device}")
    except Exception as error:
        errors.append(str(error))
    free = shutil.disk_usage(Path(__file__).resolve().parents[1]).free / 2**30
    print(f"Free disk: {free:.1f} GiB. Downloads and checkpoints are additional to this source package.")
    for error in errors:
        print(f"FAIL {error}")
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
