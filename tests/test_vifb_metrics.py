"""Unit tests for VIFB-compatible fusion metrics."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from vifb_metrics import (
    METRICS,
    METRIC_PROTOCOL,
    average_gradient,
    chen_blum_qcb,
    cross_entropy,
    entropy,
    metric_row,
    mutual_information,
    structural_similarity,
    to_uint8,
)


class VifbMetricTests(unittest.TestCase):
    def test_protocol_and_metric_names(self):
        self.assertEqual(METRIC_PROTOCOL, "VIFB")
        self.assertEqual(METRICS, ["CE", "EN", "MI", "AG", "SSIM", "QCB"])

    def test_unit_range_conversion_preserves_original_intensity_scale(self):
        expected = np.arange(256, dtype=np.uint8).reshape(16, 16)
        image = expected.astype(np.float32) / 255.0
        np.testing.assert_array_equal(to_uint8(image), expected)

    def test_information_metrics_on_identical_binary_sources(self):
        image = np.zeros((16, 16), dtype=np.uint8)
        image[:, 8:] = 255
        self.assertAlmostEqual(cross_entropy(image, image, image), 0.0, places=12)
        self.assertAlmostEqual(entropy(image), 1.0, places=12)
        self.assertAlmostEqual(
            mutual_information(image, image, image),
            2.0 * np.log(2.0),
            places=12,
        )

    def test_cross_entropy_uses_vifb_source_to_fusion_divergence(self):
        source = np.array([[0, 0], [255, 255]], dtype=np.uint8)
        fused = np.array([[0, 0], [0, 255]], dtype=np.uint8)
        expected = 0.5 * np.log2(0.5 / 0.75) + 0.5 * np.log2(0.5 / 0.25)
        self.assertAlmostEqual(cross_entropy(source, source, fused), expected, places=12)

    def test_average_gradient_matches_matlab_gradient_convention(self):
        ramp = np.tile(np.arange(3, dtype=np.uint8), (3, 1))
        expected = 9.0 / (4.0 * np.sqrt(2.0))
        self.assertAlmostEqual(average_gradient(ramp), expected, places=12)

    def test_ssim_sums_both_source_comparisons(self):
        image = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
        self.assertAlmostEqual(structural_similarity(image, image, image), 2.0, places=12)

    def test_metric_row_returns_finite_vifb_metrics(self):
        y, x = np.mgrid[0:32, 0:32]
        vis = np.clip((x * 5) + (y * 2), 0, 255).astype(np.uint8)
        ir = np.clip((255 - x * 3) + y, 0, 255).astype(np.uint8)
        fused = ((vis.astype(np.uint16) + ir.astype(np.uint16)) // 2).astype(np.uint8)

        values = metric_row(fused, vis, ir)
        self.assertEqual(set(values), set(METRICS))
        self.assertTrue(all(np.isfinite(value) for value in values.values()))
        self.assertAlmostEqual(chen_blum_qcb(vis, vis, vis), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
