from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock

import numpy as np

from src.camera import Frame
from src.detector import Detection
from src.filter import AlertFilter, GateEvent, GateZone
from src.recognition import TrackMatch, best_match
from src.vlm_analyzer import VLMAnalyzer


IMAGE = np.zeros((100, 100, 3), dtype=np.uint8)
ZONE = ((0, 0), (1, 0), (1, 1), (0, 1))
PERSON = Detection("person", "person", (20, 20, 80, 80), ("coco", 1))


def frame(timestamp):
    return Frame(IMAGE, int(timestamp * 10), 1, timestamp, datetime.now(timezone.utc))


class RecognitionTests(TestCase):
    def test_observations_must_agree_and_be_close_in_time(self):
        track = TrackMatch(0)
        track.observe("Visitor", 0)
        track.observe("Visitor", 2)
        self.assertIsNone(track.subject)
        track.observe("Different visitor", 2.2)
        track.observe("Visitor", 2.4)
        self.assertIsNone(track.subject)
        track.observe("Visitor", 2.6)
        self.assertEqual(track.subject, "Visitor")

    def test_ambiguous_reference_keeps_generic_label(self):
        vector = np.array((1.0, 0.0), dtype=np.float32)
        self.assertIsNone(best_match(vector, {"A": [vector], "B": [vector]}, 0.65))
        self.assertEqual(best_match(vector, {"A": [vector]}, 0.65), "A")

    def test_generic_visit_can_gain_delivery_and_identity_once(self):
        rules = AlertFilter(GateZone(ZONE), dwell=1, cooldown=45, global_cooldown=45, night_loiter=0)
        self.assertFalse(rules.update(frame(0), [PERSON]))
        self.assertEqual(rules.update(frame(1), [PERSON])[0].detection, PERSON)
        with_delivery = replace(PERSON, delivery=True)
        self.assertEqual(rules.update(frame(1.2), [with_delivery])[0].detection, with_delivery)
        named = replace(with_delivery, subject="Visitor")
        self.assertEqual(rules.update(frame(1.4), [named])[0].detection, named)
        self.assertFalse(rules.update(frame(1.6), [named]))


class LocalRecognitionAlertTests(IsolatedAsyncioTestCase):
    async def test_named_delivery_and_cow_evidence_skip_cloud(self):
        camera, client = Mock(), Mock()
        with TemporaryDirectory() as directory:
            analyzer = VLMAnalyzer(Mock(), camera, client, Path(directory))
            cow = Detection("cow", "cow", (10, 10, 90, 90), ("coco", 2))
            for detection in (replace(PERSON, subject="Visitor"), replace(PERSON, delivery=True), cow):
                event = GateEvent(frame(2), detection, 2, False)
                alert = await analyzer.process(event)
                self.assertEqual(alert["source"], "local")
                self.assertEqual(alert["category"], detection.category)
                self.assertEqual(alert["subject"], detection.subject)
                self.assertTrue((Path(directory) / alert["snapshot_url"].split("/")[-1]).is_file())
        camera.snapshot.assert_not_called()
        client.chat.completions.create.assert_not_called()
