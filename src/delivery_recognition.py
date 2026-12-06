"""Match local bag-and-bottle delivery cues without relying on identity."""

from dataclasses import dataclass
import json
import math

import numpy as np

PERSON, BAG, BOTTLE = 1, 31, 44  # RF-DETR uses original COCO IDs.
DELIVERY_CLASSES = {PERSON, BAG, BOTTLE}
FEATURES = ["bag_confidence", "bottle_confidence", "light_bag_fraction", "light_bottle_fraction"]


def center(box):
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2


def nearby(box, person):
    x, y = center(box)
    left, top, right, bottom = person
    w, h = right - left, bottom - top
    return (left - w * 0.65 <= x <= right + w * 0.65 and top + h * 0.10 <= y <= bottom + h * 0.20
            and box[2] - box[0] <= w * 1.25 and box[3] - box[1] <= h * 0.85)


def light_fraction(image, box):
    left, top, right, bottom = box
    pixels = image[top:bottom, left:right]
    light = pixels.min(axis=2)
    return float(np.mean((light >= 120) & (pixels.max(axis=2) - light <= 60)))


def overlap(first, second):
    left, top, right, bottom = first
    x, y, x1, y1 = second
    intersection = max(0, min(right, x1) - max(left, x)) * max(0, min(bottom, y1) - max(top, y))
    if not intersection:
        return 0
    return intersection / ((right - left) * (bottom - top) + (x1 - x) * (y1 - y) - intersection)


@dataclass(frozen=True)
class DeliveryProfile:
    coefficients: tuple[float, ...]
    intercept: float
    threshold: float

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("features") != FEATURES:
            raise ValueError("Unexpected features in the local delivery profile.")
        try:
            coefficients = tuple(map(float, data["coefficients"]))
            intercept = float(data["intercept"])
            threshold = float(data["threshold"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid local delivery profile coefficients.") from error
        if len(coefficients) != len(FEATURES) or not all(map(math.isfinite, (*coefficients, intercept, threshold))):
            raise ValueError("Invalid local delivery profile coefficients.")
        return cls(coefficients, intercept, threshold)

    def people_with_delivery_cues(self, image, observations):
        bags = [(box, score) for category, box, score in observations if category == BAG]
        bottles = [(box, score) for category, box, score in observations if category == BOTTLE]
        if not bags or not bottles:
            return []
        people = [box for category, box, score in observations if category == PERSON and score >= 0.55]
        matches = []
        for person in people:
            extent = (person[2] - person[0]) * 0.18
            pairs = ((bag, bottle, b, v) for bag, b in bags if nearby(bag, person)
                     for bottle, v in bottles if nearby(bottle, person)
                     and math.dist(center(bag), center(bottle)) >= extent)
            best = max(pairs, default=None, key=lambda pair: pair[2] * pair[3])
            if best is None:
                continue
            bag, bottle, b, v = best
            features = (b, v, light_fraction(image, bag), light_fraction(image, bottle))
            score = self.intercept + sum(weight * value for weight, value in zip(self.coefficients, features))
            if score >= self.threshold:
                matches.append(person)
        return matches
