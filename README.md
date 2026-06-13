# 🔍 Object Detection System

Real-time object detection comparing three deep learning architectures — YOLOv3, Faster R-CNN, and SSD — via a live webcam feed with a GUI to switch between models.

## Overview

This project was built as a final-year computer vision thesis to benchmark and compare three state-of-the-art object detection models on the same hardware. YOLOv3 runs via OpenCV's DNN module using Darknet weights; Faster R-CNN and SSD use pretrained torchvision models. A Tkinter GUI lets you launch any model with one click and press `e` to stop.

## Architecture

```
object-detection-system/
├── core/
│   ├── base_detector.py      # Abstract BaseDetector (Strategy + Template Method)
│   ├── yolo_detector.py      # YOLODetector — OpenCV DNN + Darknet weights
│   ├── ssd_detector.py       # SSDDetector — SSDLite MobileNetV3 (torchvision)
│   └── rcnn_detector.py      # RCNNDetector — Faster R-CNN MobileNetV3 (torchvision)
├── utils/
│   ├── coco_names.py         # 80 COCO class label strings
│   └── visualization.py      # draw_predictions() helper
├── tests/
│   └── test_detectors.py     # pytest unit tests (no GPU or webcam needed)
├── models/                   # Place yolov3.cfg and yolov3.weights here
└── main.py                   # Tkinter GUI entry point
```

## Design Patterns

- **Strategy** — `YOLODetector`, `SSDDetector`, and `RCNNDetector` all implement `BaseDetector`; the GUI swaps between them without knowing their internals
- **Template Method** — `BaseDetector.run_camera()` defines the detect → draw → display loop; subclasses only override `load_model()` and `detect()`
- **Facade** — `main.py` hides detector instantiation and threading behind simple GUI buttons

## Tech Stack

- **Python 3.10+**
- **OpenCV 4.8** — YOLO inference via `cv2.dnn`, camera capture and display
- **PyTorch + torchvision** — SSD and Faster R-CNN pretrained models
- **Tkinter** — cross-platform desktop GUI
- **pytest** — unit testing

## Installation

```bash
git clone https://github.com/DaoudSabat/Object-Detection-System.git
cd Object-Detection-System
pip install -r requirements.txt
```

**YOLOv3 weights (required only for the YOLO model):** Download `yolov3.cfg` and `yolov3.weights` from [pjreddie.com](https://pjreddie.com/darknet/yolo/) and place them in `models/`. SSD and Faster R-CNN download their weights automatically.

## Usage

```bash
python main.py
```

Select a model from the GUI. Press **`e`** in the video window to stop detection and return to the menu.

## Tests

```bash
pytest tests/ -v
```

Tests cover the abstract base class, COCO label list, visualization helper, and threshold constants — no webcam or GPU required.

## License

MIT
