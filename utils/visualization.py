import cv2
import numpy as np


def draw_predictions(frame: np.ndarray, predictions: list[tuple], color: tuple = (0, 255, 0)) -> np.ndarray:
    """Draw bounding boxes and labels on frame. Returns modified frame."""
    for box, label, confidence in predictions:
        x, y, w, h = box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            f"{label} {confidence:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
    return frame
