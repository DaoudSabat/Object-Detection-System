"""Entry point — choose a detector and run real-time object detection."""
import tkinter as tk
from tkinter import messagebox
import threading

from core.yolo_detector import YOLODetector
from core.ssd_detector import SSDDetector
from core.rcnn_detector import RCNNDetector

YOLO_CFG = "models/yolov3.cfg"
YOLO_WEIGHTS = "models/yolov3.weights"


def _run_in_thread(detector_cls, *args):
    """Instantiate and run a detector in a background thread."""
    def _target():
        det = detector_cls(*args)
        det.run_camera()
    t = threading.Thread(target=_target, daemon=True)
    t.start()


def launch_gui() -> None:
    window = tk.Tk()
    window.title("Object Detection System")
    window.geometry("600x400")

    tk.Label(window, text="Object Detection System", font=("Arial", 16, "bold")).pack(pady=20)
    tk.Label(window, text="Select a detection model:", font=("Arial", 12)).pack()

    models = [
        ("YOLOv3", lambda: _run_in_thread(YOLODetector, YOLO_CFG, YOLO_WEIGHTS)),
        ("Faster R-CNN", lambda: _run_in_thread(RCNNDetector)),
        ("SSD-MobileNetV3", lambda: _run_in_thread(SSDDetector)),
    ]
    for name, cmd in models:
        tk.Button(
            window, text=name, command=cmd,
            width=25, height=2, font=("Arial", 11), relief="solid"
        ).pack(pady=8)

    tk.Button(window, text="Exit", command=window.destroy,
              width=25, height=2, font=("Arial", 11)).pack(pady=10)
    window.mainloop()


if __name__ == "__main__":
    launch_gui()
