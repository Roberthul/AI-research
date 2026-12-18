"""Short implementation check. Never evaluates the official test set."""
import argparse
import torch
from torch import nn
from torch.nn import functional as F


def probabilities(cache, policy):
    uniform = torch.full_like(cache, 1 / len(cache))
    if policy == "U":
        return uniform
    scores = cache + 0.001
    return 0.2 * uniform + 0.8 * scores / scores.sum()


def corrupt(clean, seed):
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randperm(len(clean), generator=rng)[:len(clean) // 10]
    noisy = clean.clone()
    offsets = torch.randint(1, 10, ids.shape, generator=rng)
    noisy[ids] = (clean[ids] + offsets) % 10
    return noisy


def network():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(1568, 64), nn.ReLU(), nn.Linear(64, 10)
    )


def run(images, labels, changed, policy, steps, device):
    torch.manual_seed(11)
    model = network().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(12)
    cache = torch.ones(len(labels))
    seen = torch.zeros_like(changed)
    hits = 0
    for _ in range(steps):
        p = probabilities(cache, policy)
        ids = torch.multinomial(p, 128, replacement=True, generator=rng)
        seen[ids] = True
        hits += changed[ids].sum().item()
        logits = model(images[ids].to(device))
        losses = F.cross_entropy(logits, labels[ids].to(device), reduction="none")
        if not torch.isfinite(losses).all():
            raise FloatingPointError("Nonfinite loss")
        # Replace stale entries. Repeated indices take the largest current loss.
        cache.scatter_reduce_(0, ids, losses.detach().cpu(), "amax", include_self=False)
        if policy == "C":
            losses = losses / (len(labels) * p[ids].to(device))
        opt.zero_grad()
        losses.mean().backward()
        opt.step()
    return seen.sum().item(), hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.synthetic:
        images = torch.rand(1000, 1, 28, 28, generator=torch.Generator().manual_seed(1))
        clean = torch.arange(1000) % 10
    else:
        from torchvision.datasets import MNIST
        data = MNIST("data", train=True, download=True)
        train = torch.randperm(60000, generator=torch.Generator().manual_seed(2026))[:50000]
        images = data.data[train].unsqueeze(1).float() / 255
        clean = data.targets[train]
    print("Pilot only", device, "synthetic" if args.synthetic else "MNIST", torch.__version__)
    print("labels policy unique_examples corrupted_draws total_draws")
    for name, labels in [("clean", clean), ("noisy", corrupt(clean, 13))]:
        for policy in "UPC":
            unique, hits = run(images, labels, labels != clean, policy, args.steps, device)
            print(name, policy, unique, hits, args.steps * 128)


if __name__ == "__main__":
    main()
