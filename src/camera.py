"""Latest-frame RTSP capture and event-only HTTP Digest snapshots."""

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
from threading import Event, Lock, Thread
from time import monotonic

# Keep the camera on TCP and keep native FFmpeg diagnostics from printing camera URLs.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth

from .config import CameraSettings

LOG = logging.getLogger(__name__)
MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    sequence: int
    connection: int
    monotime: float
    timestamp: datetime

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.image.shape[:2]
        return width, height


class Camera:
    def __init__(self, settings: CameraSettings):
        self.settings = settings
        self._lock = Lock()
        self._stopping = Event()
        self._thread = Thread(target=self._read, name="camera-rtsp", daemon=True)
        self._frame: Frame | None = None

    def start(self):
        self._thread.start()

    def stop(self):
        self._stopping.set()
        self._thread.join(timeout=7)
        if self._thread.is_alive():
            LOG.warning("RTSP reader is still closing.")

    def latest(self) -> Frame | None:
        """Share the latest read-only capture with independently paced consumers."""
        with self._lock:
            frame = self._frame
        if frame is not None and monotonic() - frame.monotime < 4:
            return frame
        return None

    def _read(self):
        sequence = connection = 0
        retry_delay = 1
        while not self._stopping.is_set():
            capture = cv2.VideoCapture()
            try:
                opened = capture.open(self.settings.rtsp_url, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
                ])
                if opened:
                    # The FFmpeg backend may disregard this property. Only the newest frame is shared.
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    connection += 1
                    first_frame = True
                    while not self._stopping.is_set():
                        ok, image = capture.read()
                        if not ok or image is None or not image.size:
                            break
                        if first_frame:
                            LOG.info("Camera sub-stream connected.")
                            first_frame = False
                            retry_delay = 1
                        sequence += 1
                        image.setflags(write=False)
                        frame = Frame(image, sequence, connection, monotonic(), datetime.now(timezone.utc))
                        with self._lock:
                            self._frame = frame
            except cv2.error:
                LOG.warning("OpenCV could not read the camera sub-stream.")
            finally:
                with self._lock:
                    self._frame = None
                capture.release()

            if not self._stopping.is_set():
                LOG.warning("Camera stream unavailable. Reconnecting in %s seconds.", retry_delay)
                self._stopping.wait(retry_delay)
                retry_delay = min(retry_delay * 2, 15)

    def snapshot(self, fallback: np.ndarray) -> np.ndarray:
        """Get the main-resolution still, or use the exact event frame on failure."""
        try:
            with requests.Session() as session:
                session.trust_env = False
                auth = HTTPDigestAuth(self.settings.username, self.settings.safety_code)
                deadline = monotonic() + 8
                with session.get(self.settings.snapshot_url, auth=auth, timeout=(2, 4),
                                 stream=True, allow_redirects=False) as response:
                    if response.status_code != 200:
                        raise ValueError(f"HTTP {response.status_code}")
                    data = bytearray()
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        data.extend(chunk)
                        if len(data) > MAX_SNAPSHOT_BYTES or monotonic() > deadline:
                            raise ValueError("snapshot transfer limit exceeded")
            if not data.startswith(b"\xff\xd8"):
                raise ValueError("camera response is not a JPEG")
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None and image.size:
                return image
            raise ValueError("camera returned an undecodable JPEG")
        except (requests.RequestException, ValueError, cv2.error) as error:
            LOG.warning("Camera snapshot unavailable (%s). Using the event frame.", type(error).__name__)
            return fallback
