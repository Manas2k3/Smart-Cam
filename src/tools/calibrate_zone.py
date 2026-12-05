"""Draw and save a front-gate polygon on the live camera sub-stream."""

import logging

from ..camera import Camera
import cv2
import numpy as np
from ..config import CameraSettings, ZONES_PATH, load_zone, save_zone

WINDOW = "Smart-Cam Gate Calibration"


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    camera = Camera(CameraSettings.load())
    try:
        points = list(load_zone())
    except ValueError:
        points = []

    frame_size = None
    message = "Waiting for camera..."

    def mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
        elif event == cv2.EVENT_LBUTTONDOWN and frame_size is not None:
            width, height = frame_size
            if 0 <= x < width and 0 <= y < height:
                points.append((x / (width - 1), y / (height - 1)))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, mouse)
    camera.start()
    try:
        while True:
            current = camera.latest()
            if current is None:
                frame_size = None
                image = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(image, "Waiting for camera...", (18, 100), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (240, 240, 240), 1, cv2.LINE_AA)
            else:
                image = current.image.copy()
                height, width = image.shape[:2]
                frame_size = (width, height)
                vertices = np.array([(round(x * (width - 1)), round(y * (height - 1)))
                                     for x, y in points], dtype=np.int32)
                if len(vertices) >= 3:
                    overlay = image.copy()
                    cv2.fillPoly(overlay, [vertices], (0, 255, 100))
                    cv2.addWeighted(overlay, 0.25, image, 0.75, 0, image)
                if len(vertices) >= 2:
                    cv2.polylines(image, [vertices], len(vertices) >= 3, (50, 255, 130), 2)
                for vertex in vertices:
                    cv2.circle(image, tuple(vertex), 4, (50, 255, 130), -1)
                if message == "Waiting for camera...":
                    message = "Draw the area where objects should trigger alerts."

            cv2.rectangle(image, (0, 0), (image.shape[1], 59), (18, 24, 21), -1)
            for line, y in (("Left: add   Right: undo   C: clear   S: save   Q: quit", 23), (message, 46)):
                cv2.putText(image, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, image)
            key = cv2.waitKey(30) & 0xFF
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                points.clear()
                message = "Vertices cleared."
            if key in (ord("s"), ord("S")):
                if frame_size is None:
                    message = "Wait for a live frame before saving."
                    continue
                try:
                    save_zone(points, *frame_size)
                    message = "Saved front_gate to config/zones.json."
                    print(f"Saved front_gate to {ZONES_PATH}", flush=True)
                except (ValueError, OSError) as error:
                    message = str(error)
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, cv2.error) as error:
        raise SystemExit(f"Calibration could not start: {error}") from None
