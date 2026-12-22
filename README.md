# Fruit recognition and freshness detection

A Python and Arduino project that turns a camera prediction into a physical signal.
**Colour indicates the fruit. Blinking indicates visible spoilage.** Uncertain readings turn the lights off.

[中文说明](docs/README.zh-CN.md) · [Wiring and protocol](docs/hardware.md) · [Training](#train-both-classifiers) · [Tests](#verification)

| Camera subject | Predicted good | Predicted rotten | Serial example |
| --- | --- | --- | --- |
| Apple | Red, steady | Red, blinking | `a,g` |
| Banana | Yellow, steady | Yellow, blinking | `b,r` |
| Orange | Green, steady | Green, blinking | `o,g` |
| Background or low confidence | All off | All off | `x` |

This personal project is a fresh implementation of a fruit inspection prototype.
It includes training, image and webcam inference, an optional YOLOv5 detector interface,
and an Arduino Uno sketch. It does not include a trained checkpoint or a dataset.
Visual appearance alone cannot establish food safety.

## Try the indicator protocol in 10 seconds

From the repository root, using Python 3.12, no packages or hardware required:

```sh
python main.py --demo
```

The demo sends **simulated** labels through the encoder. The default output is the terminal.
To test USB communication after wiring and flashing the board, add `--port COM3` or your actual port.

## How it works

```mermaid
flowchart LR
  A[Image or webcam] --> B{Fruit model}
  B --> C[ResNet18 on whole image]
  B --> D[YOLOv5 on scene]
  C --> E{Confident fruit?}
  D -->|Top crop| E
  E -->|No| F[Clear lights]
  E -->|Yes| G[Freshness ResNet18]
  G --> H[Confidence and stability checks]
  H --> I[Serial protocol]
  F --> I
  I --> J[Arduino Uno LEDs]
```

The two ResNets have different jobs. The first learns four categories including background.
Only accepted fruit images reach the second classifier, which estimates visible condition.
The webcam requires three matching positive readings by default and clears immediately
on a rejected reading. The board also clears stale signals if the PC stops responding.

## Install

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, use `python3.12 -m venv .venv` and `source .venv/bin/activate`.
Install Tk support for your Python interpreter if using the live window. The program
uses Tkinter for display, so the headless OpenCV package is sufficient.

## Train both classifiers

Supply labelled JPEG or PNG images with the following **exact lowercase folder names**.
Each split needs all listed classes, with images inside each class folder.

```text
data/
  fruit/
    train/   apple/   banana/   orange/   others/
    test/    apple/   banana/   orange/   others/
  freshness/
    train/   good/    rotten/
    test/    good/    rotten/
```

Include non-fruit objects and empty backgrounds in `others`. Keep images of the
same physical fruit or recording session together in a single split. If tuning thresholds,
set aside a separate validation set and reserve the test set for final evaluation.

```sh
python train.py fruit --epochs 10
python train.py freshness --epochs 10
```

These commands fine-tune ImageNet-initialized ResNet18s and write
`weights/fruit.pth` and `weights/freshness.pth`. The initial training run downloads
the torchvision weights. Use `--scratch` for offline training from random initialization.
Pass `--output` to preserve a previous checkpoint. Each run logs training metrics
and a final held-out test result separately. Class order and task are stored with the state dict.

## Inspect a photo or use the camera

```sh
python main.py --image sample.jpg --device cpu
python main.py --camera 0
python main.py --camera 0 --port COM3 --threshold 0.75 --stable 3
```

Camera mode opens a local preview. Press **Esc** or close the window to stop.
No frames are recorded or uploaded. Omit `--port` for preview only.
Select `--device auto`, `cpu` or `cuda` for PyTorch. CUDA requires a matching PyTorch build.
Thresholds are configuration defaults, not calibrated probabilities.

### Optional YOLOv5 route

Use a trusted custom **640 × 640 raw YOLOv5 ONNX export**, batch 1, RGB, pixel-scale
`[cx, cy, width, height, objectness, class scores...]` with shape `[1, N, 5+C]`.
Supply your class order explicitly. This route replaces only the fruit classifier.

```sh
python main.py --camera 0 --yolo weights/fruit.onnx --labels apple,banana,orange
python main.py --image apple.jpg --yolo weights/apple.onnx --labels apple
```

For a single LED display, the detector selects one box by objectness times class score.
The freshness model runs on the crop. Train it on representative crops for this use.
The adapter does not support post-NMS outputs or arbitrary COCO label orders.
YOLO training and export are external to this repository.

## Verification

```sh
python -m unittest discover -s tests -v
python main.py --demo --port loop://
```

| Tested locally on CPU | Still requires external validation |
| --- | --- |
| Serial encoding, confidence gates, stability and pySerial loopback | Physical wiring and USB timing |
| Both ResNet18 training and reload paths on synthetic fixtures | Accuracy on an independent fruit dataset |
| YOLOv5 raw output decoding and crop geometry | Inference with a real custom ONNX export |
| Simulated LED command sequence | Live camera and board together |

## Code map

| Path | Responsibility |
| --- | --- |
| [main.py](main.py) | CLI modes, model selection and device lifetime |
| [train.py](train.py) | Training and held-out evaluation |
| [src/vision.py](src/vision.py) | Transforms, model loading and classifier cascade |
| [src/yolo.py](src/yolo.py) | ONNX inference and box projection |
| [src/webcam.py](src/webcam.py) | Background capture, inference and Tkinter preview |
| [src/protocol.py](src/protocol.py) | Label validation, LED commands and heartbeat |
| [src/serial_led.py](src/serial_led.py) | Optional pySerial connection |
| [arduino/fruit_led/fruit_led.ino](arduino/fruit_led/fruit_led.ino) | Arduino command parser and LED timing |
