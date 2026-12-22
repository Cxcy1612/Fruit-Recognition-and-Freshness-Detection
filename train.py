"""Train one classifier per invocation. Test images are never used for optimization."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.vision import LABELS, build_model, device_for, transform


def run_epoch(net, batches, device, optimizer=None):
    net.train(optimizer is not None)
    count = correct = loss_sum = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            count += len(y)
            correct += (logits.argmax(1) == y).sum().item()
            loss_sum += loss.item() * len(y)
    return dict(samples=count, loss=loss_sum / count, accuracy=correct / count)


def train(task, data, output, device, epochs=10, batch_size=32, pretrained=True):
    if epochs < 1 or batch_size < 2:
        raise ValueError("Use at least one epoch and batch size >= 2")
    sets = {}
    for split in ("train", "test"):
        ds = ImageFolder(data / split, transform=transform(split == "train"))
        if tuple(ds.classes) != LABELS[task]:
            raise ValueError(f"{split} requires {LABELS[task]}, found {ds.classes}")
        sets[split] = DataLoader(ds, batch_size=batch_size, shuffle=split == "train")
    net = build_model(task, pretrained).to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
    for epoch in range(1, epochs + 1):
        metrics = run_epoch(net, sets["train"], device, optimizer)
        print(json.dumps(dict(epoch=epoch, split="train", **metrics)))
    result = run_epoch(net, sets["test"], device)
    print(json.dumps(dict(split="test", **result)))
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(format="resnet18-v1", task=task, classes=LABELS[task],
                    state_dict=net.cpu().state_dict()), output)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=LABELS)
    p.add_argument("--data", type=Path, help="Directory containing train/ and test/")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scratch", action="store_true", help="Skip the ImageNet download")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    train(args.task, args.data or Path("data") / args.task,
          args.output or Path("weights") / (args.task + ".pth"),
          device_for(args.device), args.epochs, args.batch_size, not args.scratch)
