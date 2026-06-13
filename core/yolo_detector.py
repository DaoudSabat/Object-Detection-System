import cv2
import numpy as np

from utils.coco_names import COCO_CLASS_NAMES
from .base_detector import BaseDetector


class YOLODetector(BaseDetector):
    """YOLOv3 detector using OpenCV DNN (Strategy pattern)."""

    def __init__(self, cfg_path: str, weights_path: str) -> None:
        self.cfg_path = cfg_path
        self.weights_path = weights_path
        self._net = None
        self._layer_names: list[str] = []

    def load_model(self) -> None:
        self._net = cv2.dnn.readNetFromDarknet(self.cfg_path, self.weights_path)
        self._layer_names = self._net.getUnconnectedOutLayersNames()

    def detect(self, frame: np.ndarray) -> list[tuple]:
        if self._net is None:
            self.load_model()

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), swapRB=True, crop=False)
        self._net.setInput(blob)
        outs = self._net.forward(self._layer_names)

        class_ids, confidences, boxes = [], [], []
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence > self.CONFIDENCE_THRESHOLD:
                    cx, cy = int(detection[0] * w), int(detection[1] * h)
                    bw, bh = int(detection[2] * w), int(detection[3] * h)
                    boxes.append([cx - bw // 2, cy - bh // 2, bw, bh])
                    confidences.append(confidence)
                    class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.CONFIDENCE_THRESHOLD, self.NMS_THRESHOLD)
        flat = indices.flatten() if len(indices) > 0 else []
        return [
            (boxes[i], COCO_CLASS_NAMES[class_ids[i]], confidences[i])
            for i in flat
        ]
