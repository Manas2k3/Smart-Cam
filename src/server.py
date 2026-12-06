"""Shared MJPEG feed, persisted alert history, and dashboard routes."""

import asyncio
from contextlib import closing, suppress
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import sqlite3
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

from .camera import Frame
import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
import numpy as np

from .config import STATIC_PATH
from .filter import GateZone

if TYPE_CHECKING:
    from .detector import Detection

LOG = logging.getLogger(__name__)
NO_CACHE = {"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"}
LIVE_VIEW_FPS = 20
MAX_OVERLAY_AGE = 1.5
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class OverlayBox:
    detection: "Detection"
    inside_gate: bool


@dataclass(frozen=True)
class Overlay:
    connection: int
    sequence: int
    captured_at: float
    size: tuple[int, int]
    boxes: tuple[OverlayBox, ...]


class OverlayCache:
    """Share one immutable detection result between the detector and renderer."""

    def __init__(self):
        self._lock = Lock()
        self._overlay: Overlay | None = None

    def publish(self, frame: Frame, detections, zone: GateZone):
        boxes = tuple(OverlayBox(item, zone.contains(item)) for item in detections)
        overlay = Overlay(frame.connection, frame.sequence, frame.monotime, frame.size, boxes)
        with self._lock:
            self._overlay = overlay

    def clear(self):
        with self._lock:
            self._overlay = None

    def boxes_for(self, frame: Frame) -> tuple[OverlayBox, ...]:
        with self._lock:
            overlay = self._overlay
        if (overlay is None or overlay.connection != frame.connection or overlay.size != frame.size
                or overlay.sequence > frame.sequence or frame.monotime - overlay.captured_at > MAX_OVERLAY_AGE):
            return ()
        return overlay.boxes


def jpeg_frame(image):
    height, width = image.shape[:2]
    if width > 960:
        image = cv2.resize(image, (960, max(1, round(960 * height / width))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise RuntimeError("Could not encode dashboard JPEG.")
    return encoded.tobytes()


def status_frame(message):
    image = np.full((352, 640, 3), (24, 20, 17), dtype=np.uint8)
    text_size, _ = cv2.getTextSize(message, FONT, 0.65, 1)
    cv2.putText(image, message, ((640 - text_size[0]) // 2, 180), FONT, 0.65, (235, 225, 222), 1, cv2.LINE_AA)
    return jpeg_frame(image)


def annotate(frame: Frame, zone: GateZone, boxes: tuple[OverlayBox, ...]):
    display = frame.image.copy()
    zone.resize(*frame.size)
    cv2.polylines(display, [zone.contour], True, (72, 226, 148), 2, cv2.LINE_AA)
    for box in boxes:
        item = box.detection
        color = (72, 226, 148) if box.inside_gate else (176, 185, 199)
        left, top, right, bottom = item.bounds
        cv2.rectangle(display, (left, top), (right, bottom), color, 2)
        name = f"{item.subject} (match)" if item.subject is not None else item.recognition_label or item.label
        label = name if item.track_id is None else f"{name} #{item.track_id[1]}"
        (width, height), baseline = cv2.getTextSize(label, FONT, 0.43, 1)
        text_y = max(height + 2, top - 3)
        cv2.rectangle(display, (left, text_y - height - 2), (left + width + 4, text_y + baseline), (20, 20, 20), -1)
        cv2.putText(display, label, (left + 2, text_y), FONT, 0.43, color, 1, cv2.LINE_AA)
    return jpeg_frame(display)


def render_frames(camera, overlays, normalized_zone, publish, stop):
    """Encode at most one new camera frame per tick for all HTTP clients."""
    zone = GateZone(normalized_zone)
    offline_jpeg = status_frame("Camera offline. Reconnecting...")
    last_sequence = None
    next_frame = monotonic()
    while not stop.wait(max(0, next_frame - monotonic())):
        next_frame = monotonic() + 1 / LIVE_VIEW_FPS
        frame = camera.latest()
        if frame is None:
            if last_sequence is not None:
                publish(offline_jpeg)
                last_sequence = None
            continue
        if frame.sequence == last_sequence:
            continue
        last_sequence = frame.sequence
        try:
            publish(annotate(frame, zone, overlays.boxes_for(frame)))
        except (cv2.error, RuntimeError):
            LOG.exception("Could not render the live frame. Retrying.")
            next_frame = monotonic() + 1


class AlertStore:
    def __init__(self, snapshots: Path):
        self.snapshots = snapshots
        self.database = snapshots / "alerts.sqlite3"
        snapshots.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database)) as database, database:
            database.execute("""CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, payload TEXT NOT NULL
            )""")
            database.execute("CREATE INDEX IF NOT EXISTS alerts_timestamp ON alerts(timestamp DESC, id DESC)")

    def add(self, alert):
        with closing(sqlite3.connect(self.database)) as database, database:
            database.execute("INSERT INTO alerts(timestamp, payload) VALUES (?, ?)",
                             (alert["timestamp"], json.dumps(alert)))

    def latest(self):
        with closing(sqlite3.connect(self.database)) as database:
            rows = database.execute("SELECT payload FROM alerts ORDER BY timestamp DESC, id DESC LIMIT 50")
            return [json.loads(row[0]) for row in rows]


class FrameFeed:
    """Share the latest JPEG with all clients and coalesce pending renderer updates."""

    def __init__(self, jpeg: bytes):
        self.jpeg = jpeg
        self._changed = asyncio.Event()
        self._pending_lock = Lock()
        self._pending: bytes | None = None

    def publish_from_thread(self, loop, jpeg):
        with self._pending_lock:
            schedule = self._pending is None
            self._pending = jpeg
        if schedule:
            loop.call_soon_threadsafe(self._publish_pending)

    def _publish_pending(self):
        with self._pending_lock:
            jpeg, self._pending = self._pending, None
        self.publish(jpeg)

    def publish(self, jpeg):
        self.jpeg = jpeg
        self._changed.set()
        self._changed = asyncio.Event()

    async def stream(self):
        while True:
            jpeg, changed = self.jpeg, self._changed
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n")
            # Re-send the status frame while an offline camera reconnects.
            with suppress(TimeoutError):
                await asyncio.wait_for(changed.wait(), timeout=3)


def create_app(feed: FrameFeed, alerts: AlertStore, lifespan=None):
    app = FastAPI(title="Smart-Cam", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/")
    def dashboard():
        return FileResponse(STATIC_PATH / "index.html", headers=NO_CACHE)

    @app.get("/video_feed")
    async def live_feed():
        return StreamingResponse(feed.stream(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={**NO_CACHE, "X-Accel-Buffering": "no"})

    @app.get("/frame.jpg")
    async def current_frame():
        return Response(feed.jpeg, media_type="image/jpeg", headers=NO_CACHE)

    @app.get("/api/alerts")
    def alert_feed():
        return JSONResponse(alerts.latest(), headers=NO_CACHE)

    @app.get("/snapshots/{filename}")
    def snapshot(filename: str):
        if re.fullmatch(r"[0-9a-f]{32}\.jpg", filename) is None:
            raise HTTPException(status_code=404)
        path = alerts.snapshots / filename
        if not path.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="image/jpeg", headers=NO_CACHE)

    return app
