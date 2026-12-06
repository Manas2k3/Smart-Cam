"""Replay local clips through the live detector and gate alert rules."""

import argparse
from datetime import datetime, timedelta, timezone
import logging
import math
from pathlib import Path

from ..camera import Frame
import cv2

from ..config import Settings, load_zone
from ..detector import Detector
from ..filter import AlertFilter, GateZone

FULL_FRAME = ((0, 0), (1, 0), (1, 1), (0, 1))


def replay(path, detector, rules, sampling_fps, width=None):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open recording {path}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Could not read the recording frame rate for {path}.")
        detector.reset()
        clock = datetime.now(timezone.utc)
        next_sample = 0
        index = -1
        detected = set()
        alerts = []
        while capture.grab():
            index += 1
            timestamp = index / fps
            if timestamp + 1e-9 < next_sample:
                continue
            next_sample += 1 / sampling_fps
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(f"Could not decode {path.name} at {timestamp:.2f}s.")
            if width and image.shape[1] != width:
                height = max(1, round(image.shape[0] * width / image.shape[1]))
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            frame = Frame(image, index, 1, timestamp, clock + timedelta(seconds=timestamp))
            rules.zone.resize(*frame.size)
            detections = detector.detect(image, rules.zone, timestamp)
            for item in detections:
                if rules.zone.contains(item):
                    detected.add(item.recognition_label or item.label)
            for event in rules.update(frame, detections):
                label = event.detection.recognition_label or event.detection.label
                alerts.append(label)
                print(f"  {timestamp:6.2f}s  {label}", flush=True)
        print("  Seen in zone:", ", ".join(sorted(detected)) or "none", flush=True)
        return alerts
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--full-frame", action="store_true", help="use the whole frame in place of the saved gate")
    parser.add_argument("--width", type=int, help="resize replay frames to this width before detection")
    args = parser.parse_args()
    if args.width is not None and args.width < 64:
        parser.error("--width must be at least 64.")
    if any(not clip.is_file() for clip in args.clips):
        parser.error("Each clip must be a local video file.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings.load()
    detector = Detector(settings)
    zone = FULL_FRAME if args.full_frame else load_zone()
    for clip in args.clips:
        print(clip.name, flush=True)
        rules = AlertFilter(GateZone(zone), settings.dwell, settings.cooldown,
                            settings.global_cooldown, 0)
        if not replay(clip, detector, rules, settings.fps, args.width):
            print("  No gate alerts.", flush=True)


if __name__ == "__main__":
    main()
