"""Run the camera, detection worker, alert processor, and HTTP server."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager, suppress
import logging
from threading import Event, Thread
from time import monotonic

from .camera import Camera
from openai import AsyncOpenAI
import uvicorn

from .config import SNAPSHOTS_PATH, Settings, load_zone
from .detector import Detector
from .filter import AlertFilter, GateZone
from .server import AlertStore, FrameFeed, OverlayCache, create_app, render_frames, status_frame
from .vlm_analyzer import VLMAnalyzer

LOG = logging.getLogger(__name__)


def detect_frames(camera, detector, rules, fps, overlays, submit, stop):
    last_sequence = connection = None
    next_sample = monotonic()
    while not stop.wait(max(0, next_sample - monotonic())):
        next_sample = monotonic() + 1 / fps
        frame = camera.latest()
        if frame is None or frame.sequence == last_sequence:
            continue
        last_sequence = frame.sequence

        try:
            if connection != frame.connection:
                detector.reset()
                rules.reset_tracks()
                connection = frame.connection

            rules.zone.resize(*frame.size)
            detections = detector.detect(frame.image, rules.zone, frame.monotime)
            overlays.publish(frame, detections, rules.zone)
            for event in rules.update(frame, detections):
                submit(event)
        except Exception:
            LOG.exception("Detection failed. Retrying with the next camera frame.")
            overlays.clear()
            next_sample = monotonic() + 2


async def record_alerts(queue, analyzer, store):
    while True:
        event = await queue.get()
        try:
            alert = await analyzer.process(event)
            await asyncio.to_thread(store.add, alert)
        except Exception:
            LOG.exception("Could not record the gate event.")
        finally:
            queue.task_done()


def build_app(settings, detector, zone, snapshots=SNAPSHOTS_PATH):
    camera = Camera(settings.camera)
    store = AlertStore(snapshots)
    feed = FrameFeed(status_frame("Waiting for camera..."))
    overlays = OverlayCache()
    rules = AlertFilter(GateZone(zone), settings.dwell, settings.cooldown, settings.global_cooldown, settings.night_loiter)

    @asynccontextmanager
    async def lifespan(_app):
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue(maxsize=8)
        local_queue = asyncio.Queue(maxsize=8)
        stop = Event()

        def enqueue(event):
            destination = local_queue if event.detection.is_local_recognition else queue
            try:
                destination.put_nowait(event)
            except asyncio.QueueFull:
                LOG.warning("Alert queue is full. Dropping a %s event.", event.detection.category)

        def publish(jpeg):
            if not stop.is_set():
                feed.publish_from_thread(loop, jpeg)

        def submit(event):
            if not stop.is_set():
                loop.call_soon_threadsafe(enqueue, event)

        async with AsyncExitStack() as stack:
            client = None
            if settings.vlm_key:
                client = await stack.enter_async_context(AsyncOpenAI(
                    api_key=settings.vlm_key, base_url=settings.vlm_base_url,
                    timeout=settings.vlm_timeout, max_retries=0,
                ))
            analyzer = VLMAnalyzer(settings, camera, client, snapshots)
            alert_tasks = [asyncio.create_task(record_alerts(pending, analyzer, store))
                           for pending in (queue, local_queue)]
            detector_worker = Thread(target=detect_frames, name="gate-detector", daemon=True, args=(
                camera, detector, rules, settings.fps, overlays, submit, stop,
            ))
            live_worker = Thread(target=render_frames, name="camera-live-view", daemon=True, args=(
                camera, overlays, zone, publish, stop,
            ))
            camera.start()
            detector_worker.start()
            live_worker.start()
            try:
                yield
            finally:
                stop.set()
                await asyncio.gather(
                    asyncio.to_thread(camera.stop),
                    asyncio.to_thread(detector_worker.join, 8),
                    asyncio.to_thread(live_worker.join, 2),
                )
                for worker in (detector_worker, live_worker):
                    if worker.is_alive():
                        LOG.warning("Worker %s is still closing.", worker.name)
                with suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.gather(queue.join(), local_queue.join()), timeout=8)
                for task in alert_tasks:
                    task.cancel()
                with suppress(asyncio.CancelledError):
                    await asyncio.gather(*alert_tasks)

    return create_app(feed, store, lifespan=lifespan)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings.load()
    zone = load_zone()
    app = build_app(settings, Detector(settings), zone)
    LOG.info("Cloud vision analysis %s.", "enabled" if settings.vlm_key else "disabled (local alerts)")
    uvicorn.run(app, host=settings.host, port=settings.port, timeout_graceful_shutdown=5, access_log=False)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(f"Smart-Cam could not start: {error}") from None
