"""Regression tests for release decisions and the class-aware postprocessor."""

import json
import unittest

import numpy as np
import torch

from accept_final import EVIDENCE, evaluate
from phase_final import CONF, postprocess
from sparse.evaluate import detections


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        ref = self.ref = json.loads(EVIDENCE.read_bytes())
        self.report = dict(
            ref["settings"], sha256=ref["weights"]["three-head"], device="test GPU", smoke=False, quality={}, rounds=[]
        )
        for split, key in (("val", "val"), ("test-dev", "score")):
            quality = ref[key]["quality"]["static"]
            self.report["quality"][split] = dict(
                exact_images=ref[key]["images"], scores=quality["scores"].copy(), crowded=quality["crowded"].copy()
            )
        for _ in range(3):
            self.report["rounds"].append(
                dict(samples_ms=[dict(image=f"{i}.jpg", stock=10, final=9) for i in range(1610)])
            )

    def test_pass(self):
        self.assertTrue(evaluate(self.report, self.ref)["passed"])

    def test_one_slow_round(self):
        for s in self.report["rounds"][0]["samples_ms"]:
            s["final"] = 11
        self.assertFalse(evaluate(self.report, self.ref)["passed"])

    def test_small_target_drop(self):
        self.report["quality"]["test-dev"]["scores"]["AP_S"] -= 0.001
        self.assertFalse(evaluate(self.report, self.ref)["passed"])

    def test_smoke(self):
        self.report["smoke"] = True
        with self.assertRaises(ValueError):
            evaluate(self.report, self.ref)

    def test_repeated_image(self):
        self.report["rounds"][1]["samples_ms"][0]["image"] = "1.jpg"
        with self.assertRaises(ValueError):
            evaluate(self.report, self.ref)


class Postprocessing(unittest.TestCase):
    def test_threshold_and_overlapping_classes(self):
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            raw = torch.zeros(1, 14, 33600, device=device)
            raw[0, :4, :4] = torch.tensor([320, 320, 128, 96], device=device)[:, None]
            raw[0, 4, 0] = CONF
            shape = (721, 1281, 3)
            self.assertEqual(postprocess(raw, shape).shape, (0, 6))
            raw[0, 4, 1] = 0.75
            raw[0, 4, 2] = 0.9
            raw[0, 13, 3] = 0.8
            actual = postprocess(raw, shape)
            np.testing.assert_array_equal(actual[:, 5], [1, 10])
            np.testing.assert_array_equal(actual, detections(raw.clone(), shape))

    def test_max_det(self):
        raw = torch.zeros(1, 14, 33600)
        idx = torch.arange(600)
        raw[0, 0, :600] = idx % 30 * 20 + 10
        raw[0, 1, :600] = idx // 30 * 20 + 10
        raw[0, 2:4, :600] = 8
        raw[0, 4, :600] = torch.linspace(0.1, 0.99, 600)
        shape = (640, 640, 3)
        actual = postprocess(raw, shape)
        self.assertEqual(len(actual), 500)
        np.testing.assert_array_equal(actual, detections(raw.clone(), shape))


if __name__ == "__main__":
    unittest.main()
