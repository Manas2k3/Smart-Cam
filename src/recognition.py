"""Local reference matching with confirmation on a continuous object track."""

from dataclasses import dataclass, replace
import logging
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from .detector import Detection
from .delivery_recognition import DELIVERY_CLASSES, DeliveryProfile, overlap

LOG = logging.getLogger(__name__)
FACE_THRESHOLD = 0.55
PET_THRESHOLD = 0.65
MIN_FACE_PIXELS = 24
MIN_PET_PIXELS = 36
CONFIRM_SECONDS = 1.25
FORGET_SECONDS = 10
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DOG_CLASS = 18  # Original COCO category ID used by RF-DETR.
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


def reference_photos(root):
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and not folder.name.startswith("."):
                for path in sorted(folder.iterdir()):
                    if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS:
                        yield folder.name, path


def unit_vector(values):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(values)
    return values / norm if np.isfinite(norm) and norm > 0 else None


def best_match(feature, references, threshold):
    if feature is None:
        return None
    scores = [max(float(feature @ vector) for vector in samples) for samples in references.values()]
    ordered = sorted(zip(scores, references), reverse=True)
    if not ordered or ordered[0][0] < threshold:
        return None
    if len(ordered) > 1 and ordered[0][0] - ordered[1][0] < 0.04:
        return None
    return ordered[0][1]


def open_model(path):
    import onnxruntime as ort

    if not path.is_file():
        raise FileNotFoundError(f"Add {path.name} to {path.parent}.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    ort.disable_telemetry_events()
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def normalized_rgb(image, size):
    resized = cv2.resize(image, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])


def clipped_box(bounds, width, height):
    left, top, right, bottom = map(round, bounds)
    return (max(0, left), max(0, top), min(width - 1, right), min(height - 1, bottom))


class DogTracker:
    def __init__(self, model):
        self.model = open_model(model)
        self.tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))

    def candidates(self, image, *, reference=False):
        threshold = 0.45 if reference else 0.40
        return [(bounds, score) for _, bounds, score in self.objects(
            image, {DOG_CLASS}, confidence=threshold, reference=reference,
        )]

    def objects(self, image, classes, *, confidence, reference=False):
        boxes, predictions = self.model.run(["dets", "labels"], {"input": normalized_rgb(image, 512)})
        logits = predictions[0]
        best = np.full(len(logits), DOG_CLASS) if reference else logits.argmax(axis=1)
        scores = logits[np.arange(len(best)), best]
        eligible = np.isin(best, list(classes)) & (scores >= math.log(confidence / (1 - confidence)))
        height, width = image.shape[:2]
        for category, (x, y, w, h), score in zip(best[eligible], boxes[0][eligible], scores[eligible]):
            bounds = clipped_box(((x - w / 2) * width, (y - h / 2) * height,
                                  (x + w / 2) * width, (y + h / 2) * height), width, height)
            if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                yield int(category), bounds, 1 / (1 + math.exp(-float(score)))

    def detect(self, image, observations):
        rows = [(*box, score, DOG_CLASS) for category, box, score in observations
                if category == DOG_CLASS and score >= 0.40]
        height, width = image.shape[:2]
        boxes = Boxes(np.asarray(rows, dtype=np.float32).reshape(-1, 6), (height, width))
        tracks = self.tracker.update(boxes, image)
        return [Detection("pet", "dog", clipped_box(row[:4], width, height), ("dog", int(row[4])))
                for row in tracks]


class PetMatcher:
    def __init__(self, models, photos, dogs):
        self.model = open_model(models / "pet-recognition-base.onnx")
        self.references = {}
        for name, path in photos:
            image = cv2.imread(str(path))
            boxes = dogs.candidates(image, reference=True) if image is not None else []
            if len(boxes) != 1:
                LOG.warning("Skipping %s: a pet reference needs one clear dog.", path.name)
                continue
            feature = self.embed(image, boxes[0][0])
            if feature is not None:
                self.references.setdefault(name, []).append(feature)

    def embed(self, image, bounds):
        left, top, right, bottom = bounds
        if min(right - left, bottom - top) < MIN_PET_PIXELS:
            return None
        tensor = normalized_rgb(image[top:bottom, left:right], 224)
        return unit_vector(self.model.run(["embedding"], {"input": tensor})[0])

    def match(self, image, bounds):
        return best_match(self.embed(image, bounds), self.references, PET_THRESHOLD)


class PersonMatcher:
    def __init__(self, models, photos):
        for name in ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"):
            if not (models / name).is_file():
                raise FileNotFoundError(f"Add {name} to {models}.")
        self.detector = cv2.FaceDetectorYN.create(
            str(models / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.75,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(models / "face_recognition_sface_2021dec.onnx"), "")
        self.references = {}
        for name, path in photos:
            image = cv2.imread(str(path))
            if image is None:
                LOG.warning("Skipping unreadable person reference %s.", path.name)
                continue
            # Existing reference crops are aligned SFace chips. Ordinary portraits use YuNet.
            if path.name.startswith("aligned-") and image.shape[:2] == (112, 112):
                feature = unit_vector(self.recognizer.feature(image))
            else:
                height, width = image.shape[:2]
                feature = self.embed(image, (0, 0, width, height), portrait=True)
            if feature is not None:
                self.references.setdefault(name, []).append(feature)
            else:
                LOG.warning("Skipping %s: a person reference needs one clear face.", path.name)

    def embed(self, image, bounds, *, portrait=False):
        left, top, right, bottom = bounds
        height, width = image.shape[:2]
        w, h = right - left, bottom - top
        x0, y0 = max(0, left - w // 3), max(0, top - h // 5)
        x1 = min(width, right + w // 3)
        y1 = bottom if portrait else min(height, top + 2 * h // 3)
        crop = image[y0:y1, x0:x1]
        if min(crop.shape[:2]) < MIN_FACE_PIXELS:
            return None
        self.detector.setInputSize((crop.shape[1], crop.shape[0]))
        _, faces = self.detector.detect(crop)
        if faces is None:
            return None
        matches = []
        for face in faces:
            x, y, fw, fh = face[:4]
            cx, cy = x0 + x + fw / 2, y0 + y + fh / 2
            if min(fw, fh) >= MIN_FACE_PIXELS and (portrait or (
                left <= cx <= right and top <= cy <= top + h / 2
            )):
                matches.append(face)
        if len(matches) != 1:
            return None
        aligned = self.recognizer.alignCrop(crop, matches[0])
        return unit_vector(self.recognizer.feature(aligned))

    def match(self, image, bounds):
        return best_match(self.embed(image, bounds), self.references, FACE_THRESHOLD)


@dataclass
class TrackMatch:
    last_seen: float
    candidate: str | None = None
    last_hit: float = float("-inf")
    subject: str | None = None
    delivery_hit: float = float("-inf")
    delivery_confirmed: bool = False

    def observe(self, name, timestamp):
        if name is None or self.subject is not None:
            return
        elapsed = timestamp - self.last_hit
        if name == self.candidate and 0 < elapsed <= CONFIRM_SECONDS:
            self.subject = name
        self.candidate, self.last_hit = name, timestamp

    def observe_delivery(self, timestamp):
        if 0 < timestamp - self.delivery_hit <= CONFIRM_SECONDS:
            self.delivery_confirmed = True
        self.delivery_hit = timestamp


class LocalRecognition:
    def __init__(self, directory: Path):
        models = directory / "models"
        pets = list(reference_photos(directory / "pets"))
        people = list(reference_photos(directory / "people"))
        self.pets = self.people = None
        profile = directory / "delivery-profile.json"
        self.delivery = DeliveryProfile.load(profile) if profile.is_file() else None
        self.dogs = DogTracker(models / "rfdetr-small.onnx") if pets or self.delivery else None
        if pets:
            self.pets = PetMatcher(models, pets, self.dogs)
        if people:
            self.people = PersonMatcher(models, people)
        self._tracks = {}
        if not self.delivery and not any(matcher and matcher.references for matcher in (self.pets, self.people)):
            raise ValueError("The local recognition directory needs at least one usable reference photo.")
        for kind, matcher in (("pet", self.pets), ("person", self.people)):
            if matcher:
                LOG.info("Enrolled %s local %s reference images.", sum(map(len, matcher.references.values())), kind)

    def reset(self):
        self._tracks.clear()
        if self.dogs:
            self.dogs.tracker.reset()

    def update(self, image, detections, zone, timestamp):
        delivery_people = []
        if self.dogs:
            has_gate_person = any(item.label == "person" and zone.contains(item) for item in detections)
            check_delivery = self.delivery and has_gate_person
            classes = ({DOG_CLASS} if self.pets else set()) | (DELIVERY_CLASSES if check_delivery else set())
            observations = list(self.dogs.objects(image, classes, confidence=0.15 if check_delivery else 0.40)) if classes else []
            if self.pets:
                detections = detections + self.dogs.detect(image, observations)
            if check_delivery:
                delivery_people = self.delivery.people_with_delivery_cues(image, observations)
        self._tracks = {track: state for track, state in self._tracks.items()
                        if timestamp - state.last_seen <= FORGET_SECONDS}
        result = []
        for item in detections:
            matcher = self.pets if item.label == "dog" else self.people if item.label == "person" else None
            if (matcher or (self.delivery and item.label == "person")) and item.track_id is not None:
                state = self._tracks.setdefault(item.track_id, TrackMatch(timestamp))
                state.last_seen = timestamp
                if zone.contains(item):
                    if matcher and state.subject is None:
                        state.observe(matcher.match(image, item.bounds), timestamp)
                    if item.label == "person" and not state.delivery_confirmed and any(
                        overlap(item.bounds, person) >= 0.40 for person in delivery_people
                    ):
                        state.observe_delivery(timestamp)
                if state.subject is not None or state.delivery_confirmed:
                    item = replace(item, subject=state.subject, delivery=state.delivery_confirmed)
            result.append(item)
        return result
