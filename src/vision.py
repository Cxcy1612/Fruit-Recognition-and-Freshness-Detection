"""Shared image transforms, checkpoint format and two-stage inference."""

from pathlib import Path

import torch
from torchvision import models, transforms

from .protocol import CONDITIONS, FRUITS, Reading

LABELS = {"fruit": tuple(sorted((*FRUITS, "others"))), "freshness": tuple(CONDITIONS)}


def device_for(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available. Use --device cpu.")
    return torch.device(requested)


def transform(train=False):
    steps = [transforms.Resize((224, 224))]
    if train:
        steps.extend([transforms.RandomHorizontalFlip(), transforms.RandomRotation(8)])
    return transforms.Compose(steps + [
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def build_model(task, pretrained=False):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = torch.nn.Linear(net.fc.in_features, len(LABELS[task]))
    return net


class Classifier:
    def __init__(self, path, task, device):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing {path}. Train the {task} model first.")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if (ckpt.get("task") != task or ckpt.get("format") != "resnet18-v1"
                or tuple(ckpt.get("classes", ())) != LABELS[task]):
            raise ValueError(f"Incompatible {task} checkpoint or class order")
        self.labels = LABELS[task]
        self.device = device
        self.net = build_model(task)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.to(device).eval()
        self.preprocess = transform()

    @torch.inference_mode()
    def __call__(self, image):
        x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = self.net(x).softmax(dim=1)[0]
        score, index = probs.max(0)
        return self.labels[index.item()], score.item()


class Pipeline:
    """A detector may replace the first classifier and return a cropped fruit."""

    def __init__(self, fruit, freshness, threshold=0.7, detector=None):
        if (fruit is None) == (detector is None):
            raise ValueError("Choose one fruit classifier or detector")
        self.fruit = fruit
        self.freshness = freshness
        self.detector = detector
        self.threshold = threshold

    def __call__(self, image):
        if self.detector is None:
            name, score = self.fruit(image)
        else:
            name, score, image = self.detector(image)
        if name == "others":
            return Reading("others", score)
        if score < self.threshold:
            return Reading("others", 0.0)
        condition, confidence = self.freshness(image)
        return Reading(name, score, condition, confidence)
