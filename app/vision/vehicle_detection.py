"""YOLO + OpenCV vehicle detection and classification (Module 8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# COCO class IDs for road vehicles
VEHICLE_CLASS_MAP: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class DetectedVehicle:
    """Single frame vehicle bounding box and classification."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class YOLOVehicleDetector:
    """Lazy-loading Ultralytics YOLO detector for video frames, recorded video, or webcam."""

    def __init__(
        self,
        model_path: str = settings.yolo_model_path,
        confidence_threshold: float = settings.cv_confidence_threshold,
        target_classes: Iterable[int] = VEHICLE_CLASS_MAP.keys(),
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.target_classes = set(target_classes)
        self._model = None

    def _ensure_model(self) -> object:
        if self._model is None:
            from ultralytics import YOLO  # type: ignore[import-untyped]

            logger.info("Loading YOLO weights from '%s'", self.model_path)
            self._model = YOLO(self.model_path)
        return self._model

    def detect_frame(self, frame: np.ndarray) -> list[DetectedVehicle]:
        """Detect vehicles in a single BGR OpenCV frame."""
        model = self._ensure_model()
        results = model(frame, conf=self.confidence_threshold, verbose=False)  # type: ignore[operator]
        detections: list[DetectedVehicle] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in self.target_classes:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(
                    DetectedVehicle(
                        bbox_xyxy=(x1, y1, x2, y2),
                        confidence=round(conf, 4),
                        class_id=cls_id,
                        class_name=VEHICLE_CLASS_MAP.get(cls_id, "vehicle"),
                    )
                )
        return detections
