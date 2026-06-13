from abc import ABC, abstractmethod
import cv2
import numpy as np


class BaseDetector(ABC):
    """Abstract base class for all object detectors (Strategy pattern)."""

    CONFIDENCE_THRESHOLD: float = 0.5
    NMS_THRESHOLD: float = 0.6

    @abstractmethod
    def load_model(self) -> None:
        """Load and initialise the model weights."""
        ...

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[tuple]:
        """Run detection on a BGR frame.

        Returns list of (box, label, confidence) where box is [x, y, w, h].
        """
        ...

    def draw_predictions(self, frame: np.ndarray, predictions: list[tuple]) -> np.ndarray:
        """Overlay bounding boxes and labels on frame in-place."""
        for box, label, confidence in predictions:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
        return frame

    def run_camera(self, source: int = 0) -> None:
        """Run real-time detection loop on a camera source."""
        self.load_model()
        cap = cv2.VideoCapture(source)
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                predictions = self.detect(frame)
                frame = self.draw_predictions(frame, predictions)
                cv2.imshow(self.__class__.__name__, frame)
                if cv2.waitKey(1) & 0xFF == ord("e"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
