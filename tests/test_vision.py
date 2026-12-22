import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.protocol import OFF
from src.vision import LABELS, Classifier, Pipeline
from src.yolo import best_crop, letterbox
from train import train


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (200, 100), color="red")

    def test_skip_background_and_low_confidence(self):
        def unexpected(_):
            self.fail("Background sent to quality model")
        for fruit in [("others", 1), ("apple", .1)]:
            result = Pipeline(lambda _: fruit, unexpected)(self.image)
            self.assertEqual(result.frame(.7), OFF)

    def test_both_classifiers(self):
        pipeline = Pipeline(lambda _: ("apple", .95), lambda _: ("good", .89))
        self.assertEqual(pipeline(self.image).frame(.7), b"a,g\n")

    def test_yolo_geometry_and_scores(self):
        canvas, geometry = letterbox(self.image, 640)
        self.assertEqual(canvas.shape, (640, 640, 3))
        rows = [[[320, 320, 320, 160, .99, .01, .01, .89],
                 [100, 100, 50, 50, .01, .99, .01, .01]]]
        label, score, crop = best_crop(rows, ["apple", "banana", "orange"], self.image, geometry)
        self.assertEqual(label, "orange")
        self.assertAlmostEqual(score, .99 * .89)
        self.assertEqual(crop.size, (100, 50))

    def test_detector_to_freshness(self):
        def condition(image):
            self.assertEqual(image.size, (30, 20))
            return "rotten", .91
        pipeline = Pipeline(None, condition, detector=lambda _: ("banana", .9, self.image.crop((0, 0, 30, 20))))
        self.assertEqual(pipeline(self.image).frame(.7), b"b,r\n")

    def test_yolo_invalid_output(self):
        geom = (0, 0, 1, 1)
        with self.assertRaises(ValueError):
            best_crop(np.zeros((1, 10, 85)), ["apple"], self.image, geom)
        self.assertEqual(best_crop(np.zeros((1, 0, 6)), ["apple"], self.image, geom)[0], "others")
        self.assertEqual(best_crop([[[1, 1, 5, 5, 1, np.nan]]], ["apple"], self.image, geom)[0], "others")

    def test_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "wrong.pth"
            torch.save({"task": "fruit"}, file)
            with self.assertRaises(ValueError):
                Classifier(file, "freshness", torch.device("cpu"))

    def test_two_real_resnets_synthetic_data(self):
        # This checks the training and checkpoint plumbing, NOT accuracy on fruit.
        torch.set_num_threads(2)
        torch.manual_seed(42)
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            models = {}
            for task, labels in LABELS.items():
                data = Path(tmp) / task
                out = data / "test.pth"
                for split in ("train", "test"):
                    for i, name in enumerate(labels):
                        folder = data / split / name
                        folder.mkdir(parents=True)
                        Image.new("RGB", (80, 64), (20 + i * 60, 50, 10 if split == "train" else 15)).save(folder / "sample.png")
                metrics = train(task, data, out, device, epochs=1, batch_size=4, pretrained=False)
                self.assertEqual(metrics["samples"], len(labels))
                models[task] = Classifier(out, task, device)
                self.assertIn(models[task](self.image)[0], labels)
            result = Pipeline(models["fruit"], models["freshness"], threshold=0)(self.image)
            self.assertIn(result.fruit, LABELS["fruit"])
