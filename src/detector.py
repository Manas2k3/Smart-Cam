"""YOLO detection, persistent ByteTrack IDs, and gated package inference."""

from dataclasses import dataclass
import logging
import os
from time import monotonic

import cv2
import numpy as np
import torch

from .config import ROOT, Settings

# Keep configuration project-local and disable Ultralytics telemetry/autoinstall.
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO

LOG = logging.getLogger(__name__)
COCO_CATEGORIES = {
    "person": "person",
    "car": "vehicle", "motorcycle": "vehicle", "bus": "vehicle", "truck": "vehicle", "bicycle": "vehicle",
    "dog": "pet", "cat": "pet",
    "cow": "cow",
}
PACKAGE_NAMES = {"package", "parcel", "box", "cardboard box", "delivery package"}


def select_device():
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class Detection:
    category: str
    label: str
    bounds: tuple[int, int, int, int]
    track_id: tuple[str, int] | None
    subject: str | None = None
    delivery: bool = False

    @property
    def recognition_label(self):
        return self.subject or ("Possible milk delivery" if self.delivery else None)

    @property
    def is_local_recognition(self):
        return self.recognition_label is not None or self.category == "cow"

    @property
    def bottom_center(self):
        left, _, right, bottom = self.bounds
        return ((left + right) / 2, float(bottom))


class Detector:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = select_device()
        try:
            self.model = YOLO(str(ROOT / "yolo26n.pt"))
        except Exception as error:
            LOG.warning("YOLO26n could not load (%s). Trying YOLO11n.", type(error).__name__)
            self.model = YOLO(str(ROOT / "yolo11n.pt"))
        self.coco_categories = dict(COCO_CATEGORIES)
        if settings.package_proxies:
            self.coco_categories.update({"backpack": "package", "suitcase": "package"})
        self.package_model = None
        self.package_classes = []
        if settings.package_model is not None:
            self.package_model = YOLO(str(settings.package_model), task="detect")
            names = self.package_model.names
            self.package_classes = [index for index, name in names.items() if name.lower().strip() in PACKAGE_NAMES]
            if not self.package_classes and len(names) == 1:
                self.package_classes = list(names)
            if not self.package_classes:
                raise ValueError("The package checkpoint must have a package, parcel, or box class.")
        self._previous_gate_frame = None
        self._motion_mask = None
        self._package_active = False
        self._package_session = 0
        LOG.info("YOLO device: %s", self.device)
        self.recognition = None
        if settings.recognition_dir is not None:
            from .recognition import LocalRecognition

            self.recognition = LocalRecognition(settings.recognition_dir)
            if self.recognition.pets is not None:
                del self.coco_categories["dog"]
        self.coco_classes = [index for index, name in self.model.names.items() if name in self.coco_categories]

    @staticmethod
    def _reset(model):
        predictor = getattr(model, "predictor", None)
        for tracker in getattr(predictor, "trackers", ()):
            tracker.reset()

    def reset(self):
        """Drop stale ByteTrack state when the RTSP stream reconnects."""
        self._reset(self.model)
        self._reset(self.package_model)
        self._previous_gate_frame = None
        self._motion_mask = None
        self._package_active = False
        if self.recognition is not None:
            self.recognition.reset()

    def detect(self, image, zone, timestamp=None):
        detections = self._track(image, self.model, self.coco_classes, "coco", self.coco_categories)
        if self.recognition is not None:
            detections = self.recognition.update(image, detections, zone, monotonic() if timestamp is None else timestamp)
        if self.package_model is None:
            return detections

        motion = self._gate_motion(image, zone)
        person = any(item.category == "person" and zone.contains(item) for item in detections)
        if not (person or motion):
            self._package_active = False
            return detections

        if not self._package_active:
            self._reset(self.package_model)
            self._package_session += 1
            self._package_active = True
        return detections + self._track(
            image, self.package_model, self.package_classes, f"package-{self._package_session}",
        )

    def _track(self, image, model, classes, source, categories=None):
        result = model.track(
            image, persist=True, tracker="bytetrack.yaml", classes=classes, device=self.device,
            imgsz=self.settings.image_size, conf=self.settings.confidence, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or not len(boxes):
            return []

        boxes = boxes.cpu().numpy()
        ids = boxes.id
        height, width = image.shape[:2]
        detections = []
        for index, (bounds, category_id) in enumerate(zip(boxes.xyxy, boxes.cls)):
            name = result.names[int(category_id)]
            category = categories[name] if categories is not None else "package"
            label = f"possible package ({name})" if source == "coco" and category == "package" else name
            track_id = (source, int(ids[index])) if ids is not None else None
            x1, y1, x2, y2 = map(round, bounds)
            detections.append(Detection(category, label, (
                max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2),
            ), track_id))
        return detections

    def _gate_motion(self, image, zone):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self._motion_mask is None:
            self._motion_mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillPoly(self._motion_mask, [zone.pixels(320, 180)], 255)
        previous, self._previous_gate_frame = self._previous_gate_frame, gray
        if previous is None:
            return False
        difference = cv2.absdiff(previous, gray)
        moving_pixels = cv2.countNonZero(cv2.bitwise_and(
            cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)[1], self._motion_mask,
        ))
        return moving_pixels >= max(20, cv2.countNonZero(self._motion_mask) * 0.015)
