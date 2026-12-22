"""Run a dry-run LED sequence, classify an image or start the webcam."""

import argparse
import time
from pathlib import Path

from src.protocol import Reading, StabilityFilter
from src.serial_led import connect


def demo(port):
    """Exercise the protocol; fixture readings are not network predictions."""
    print("Protocol demo | simulated labels |", port or "no device")
    with connect(port) as controller:
        for fruit in ("apple", "banana", "orange", "others"):
            for quality in (["good", "rotten"] if fruit != "others" else [None]):
                reading = Reading(fruit, 1, quality, 1 if quality else None)
                frame = reading.frame(0.7)
                print(f"{fruit:7} {quality or '-':6} -> {frame!r}")
                controller.send(frame, time.monotonic())
                if port and not port.startswith("loop://"):
                    time.sleep(1.25)


def classify(args):
    from src.vision import Classifier, Pipeline, device_for
    from PIL import Image, ImageOps

    device = device_for(args.device)
    fruit = detector = None
    if args.yolo:
        from src.yolo import Detector
        detector = Detector(args.yolo, args.labels.split(","))
    else:
        fruit = Classifier(args.fruit, "fruit", device)
    pipeline = Pipeline(fruit, Classifier(args.freshness, "freshness", device),
                        args.threshold, detector)
    if args.image:
        with Image.open(args.image) as source:
            result = pipeline(ImageOps.exif_transpose(source).convert("RGB"))
        frame = result.frame(args.threshold)
        print(result, "->", frame)
        if args.port:
            with connect(args.port) as controller:
                controller.send(frame, time.monotonic())
                time.sleep(1.25)
    else:
        from src.webcam import run
        with connect(args.port) as controller:
            run(args.camera, pipeline, controller, StabilityFilter(args.stable), args.threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Simulate seven readings")
    mode.add_argument("--image", type=Path)
    mode.add_argument("--camera", type=int, metavar="INDEX")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--fruit", type=Path, default=Path("weights/fruit.pth"))
    backend.add_argument("--yolo", type=Path, help="YOLOv5 ONNX file instead of fruit ResNet")
    parser.add_argument("--labels", default="apple,banana,orange", help="YOLO class order")
    parser.add_argument("--freshness", type=Path, default=Path("weights/freshness.pth"))
    parser.add_argument("--port", help="Optional serial port, e.g. COM3 or /dev/ttyACM0")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threshold", default=0.7, type=float)
    parser.add_argument("--stable", default=3, type=int, help="Required consecutive webcam readings")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.stable < 1:
        parser.error("--threshold must be in [0,1] and --stable must be positive")
    try:
        if args.demo:
            demo(args.port)
        else:
            classify(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Could not start: {exc}\n")


if __name__ == "__main__":
    main()
