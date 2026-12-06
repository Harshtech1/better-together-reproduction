"""Offline functional check of the actual extension with synthetic labeled inputs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from reproduction.prototypes import fit_centroids, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    device = torch.device(args.device)
    support = dict(x=torch.eye(3), y=torch.arange(3))
    center, centroids = fit_centroids(support, 3)
    model = torch.nn.Linear(3, 3, bias=False).to(device)
    with torch.no_grad():
        model.weight.copy_(torch.eye(3, device=device))
    query = torch.tensor([[1., .02, 0.], [0., 1., .02], [.02, 0., 1.]])
    actual = predict(query, center, centroids, {"uml_init": model}, device)
    for arm, labels in actual.items():
        torch.testing.assert_close(labels, torch.arange(3))
        print(f"PASS {arm}: {labels.tolist()}")
    # Translation of the feature coordinate origin must leave prototype labels unchanged.
    shifted = dict(x=support["x"] + 7, y=support["y"])
    shifted_center, shifted_centroids = fit_centroids(shifted, 3)
    translated = predict(query + 7, shifted_center, shifted_centroids, {}, device)
    torch.testing.assert_close(translated["prototype"], actual["prototype"])
    print("PASS prototype translation invariance")
    print("Synthetic correctness check only. No benchmark accuracy was measured.")


if __name__ == "__main__":
    main()
