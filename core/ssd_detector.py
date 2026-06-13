import numpy as np
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms import functional as F

from utils.coco_names import COCO_CLASS_NAMES
from .base_detector import BaseDetector


class SSDDetector(BaseDetector):
    """SSD-MobileNetV3 detector using torchvision pretrained weights."""

    def __init__(self) -> None:
        self._model = None

    def load_model(self) -> None:
        self._model = ssdlite320_mobilenet_v3_large(weights="DEFAULT").eval()

    def detect(self, frame: np.ndarray) -> list[tuple]:
        if self._model is None:
            self.load_model()

        tensor = F.to_tensor(frame).unsqueeze(0)
        with torch.no_grad():
            predictions = self._model(tensor)

        results = []
        for pred in predictions:
            for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
                if score.item() >= self.CONFIDENCE_THRESHOLD:
                    idx = label.item() - 1
                    if 0 <= idx < len(COCO_CLASS_NAMES):
                        b = box.int().tolist()
                        results.append(
                            ([b[0], b[1], b[2] - b[0], b[3] - b[1]],
                             COCO_CLASS_NAMES[idx],
                             score.item())
                        )
        return results
