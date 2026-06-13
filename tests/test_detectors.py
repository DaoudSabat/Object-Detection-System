"""Unit tests for object detection core — mocks all hardware/model dependencies."""
import numpy as np
import pytest

from core.base_detector import BaseDetector
from utils.coco_names import COCO_CLASS_NAMES
from utils.visualization import draw_predictions


class _StubDetector(BaseDetector):
    """Minimal concrete detector for testing the abstract base."""
    def load_model(self) -> None:
        pass

    def detect(self, frame: np.ndarray) -> list[tuple]:
        return []


# ---------- BaseDetector tests ----------

def test_draw_predictions_returns_same_shape():
    det = _StubDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = det.draw_predictions(frame, [([10, 10, 100, 100], "person", 0.9)])
    assert result.shape == (480, 640, 3)


def test_draw_predictions_empty_list_unchanged():
    det = _StubDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    original = frame.copy()
    det.draw_predictions(frame, [])
    assert np.array_equal(frame, original)


def test_confidence_threshold_default():
    assert _StubDetector.CONFIDENCE_THRESHOLD == 0.5


def test_nms_threshold_default():
    assert _StubDetector.NMS_THRESHOLD == 0.6


# ---------- COCO names ----------

def test_coco_names_length():
    assert len(COCO_CLASS_NAMES) == 80


def test_coco_names_first_entry():
    assert COCO_CLASS_NAMES[0] == "person"


def test_coco_names_last_entry():
    assert COCO_CLASS_NAMES[-1] == "toothbrush"


# ---------- visualization util ----------

def test_draw_predictions_util_multiple_boxes():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    preds = [
        ([50, 50, 200, 200], "car", 0.87),
        ([300, 100, 150, 150], "dog", 0.72),
    ]
    result = draw_predictions(frame, preds)
    assert result.shape == (480, 640, 3)
