"""Optional YOLOv5 ONNX inference, one indicator for the highest-scoring box."""

import cv2
import numpy as np

from .protocol import FRUITS


def letterbox(image, size):
    width, height = image.size
    ratio = min(size / width, size / height)
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (size - w) // 2, (size - h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + h, left:left + w] = np.asarray(image.convert("RGB").resize((w, h)))
    return canvas, (left, top, w / width, h / height)


def best_crop(rows, labels, original, geometry):
    # Raw YOLOv5 output in pixel coordinates: [cx, cy, w, h, objectness, p0, ...].
    rows = np.asarray(rows)
    if rows.ndim != 3 or rows.shape[0] != 1 or rows.shape[2] != 5 + len(labels):
        raise ValueError("Expected raw YOLOv5 [1, N, 5 + number of classes] output")
    left, top, sx, sy = geometry
    background = ("others", 0.0, original)
    valid = rows[0][np.isfinite(rows[0]).all(axis=1)]
    if not len(valid):
        return background
    scores = valid[:, 4:5] * valid[:, 5:]
    row, cls = np.unravel_index(scores.argmax(), scores.shape)
    x, y, w, h = valid[row, :4]
    x0 = max(0, round((x - w / 2 - left) / sx))
    y0 = max(0, round((y - h / 2 - top) / sy))
    x1 = min(original.width, round((x + w / 2 - left) / sx))
    y1 = min(original.height, round((y + h / 2 - top) / sy))
    if x0 >= x1 or y0 >= y1 or scores[row, cls] <= 0:
        return background
    return labels[cls], float(scores[row, cls]), original.crop((x0, y0, x1, y1))


class Detector:
    def __init__(self, path, labels, size=640):
        if not labels or not set(labels) <= FRUITS.keys() or len(set(labels)) != len(labels):
            raise ValueError("Supply distinct YOLO class names in model order")
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.labels, self.size = labels, size

    def __call__(self, image):
        rgb, geometry = letterbox(image, self.size)
        self.net.setInput(cv2.dnn.blobFromImage(rgb, 1.0 / 255))
        return best_crop(self.net.forward(), self.labels, image, geometry)
