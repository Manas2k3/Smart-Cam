"""Polygon membership and per-track gate event rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .camera import Frame
    from .detector import Detection


class GateZone:
    def __init__(self, normalized):
        self.normalized = np.asarray(normalized, dtype=np.float32)
        self._size = None
        self.contour = None

    def pixels(self, width, height):
        return np.rint(self.normalized * [width - 1, height - 1]).astype(np.int32)

    def resize(self, width, height):
        if self._size != (width, height):
            self._size = (width, height)
            self.contour = self.pixels(width, height)

    def contains(self, item: Detection):
        return cv2.pointPolygonTest(self.contour, item.bottom_center, False) >= 0


@dataclass(frozen=True)
class GateEvent:
    frame: Frame
    detection: Detection
    dwell: float
    night_followup: bool


@dataclass
class TrackState:
    last_seen: float
    entered: float | None = None
    alerted: bool = False
    night_alerted: bool = False
    alerted_recognition: str | None = None


class AlertFilter:
    def __init__(self, zone, dwell, cooldown, global_cooldown, night_loiter):
        self.zone = zone
        self.dwell = dwell
        self.cooldown = cooldown
        self.global_cooldown = global_cooldown
        self.night_loiter = night_loiter
        self._tracks: dict[tuple[str, int], TrackState] = {}
        self._category_alerts: dict[tuple[str, str | None], float] = {}
        self._last_alert = float("-inf")
        self._last_frame = None

    def reset_tracks(self):
        self._tracks.clear()
        self._last_frame = None

    def update(self, frame: Frame, detections: list[Detection]) -> list[GateEvent]:
        height, width = frame.image.shape[:2]
        self.zone.resize(width, height)
        now = frame.monotime
        if self._last_frame is not None and now - self._last_frame > 1.5:
            # A long capture gap breaks observed dwell but keeps prior alerts deduplicated.
            for state in self._tracks.values():
                state.entered = None
        self._last_frame = now

        inside = set()
        candidates = []
        local_hour = frame.timestamp.astimezone().hour
        is_night = local_hour >= 22 or local_hour < 6
        for item in detections:
            if item.track_id is None:
                continue
            state = self._tracks.setdefault(item.track_id, TrackState(now))
            state.last_seen = now
            if not self.zone.contains(item):
                continue
            inside.add(item.track_id)
            if state.entered is None:
                state.entered = now
            duration = now - state.entered
            night_followup = bool(
                self.night_loiter and is_night and item.category == "person" and state.alerted
                and not state.night_alerted and duration >= self.night_loiter
            )
            recognition_label = item.recognition_label
            newly_recognized = recognition_label is not None and recognition_label != state.alerted_recognition
            if (duration >= self.dwell and (not state.alerted or newly_recognized)) or night_followup:
                candidates.append(GateEvent(frame, item, duration, night_followup))

        # Keep alerts for longer than ByteTrack keeps a lost ID, then reclaim state.
        for track_id, state in list(self._tracks.items()):
            if now - state.last_seen > 300:
                del self._tracks[track_id]
            elif track_id not in inside:
                state.entered = None

        events = []
        for event in sorted(candidates, key=lambda item: (
            item.night_followup, item.detection.recognition_label is not None, item.dwell,
        ), reverse=True):
            detection = event.detection
            label = detection.recognition_label
            key = (detection.category, label)
            last_class = self._category_alerts.get(key, float("-inf"))
            global_blocked = label is None and now - self._last_alert < self.global_cooldown
            if global_blocked or now - last_class < self.cooldown:
                continue
            state = self._tracks[detection.track_id]
            if event.night_followup:
                state.night_alerted = True
            state.alerted = True
            if label is not None:
                state.alerted_recognition = label
            self._category_alerts[key] = now
            if label is None:
                self._last_alert = now
            events.append(event)
        return events
