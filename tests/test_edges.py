import unittest

import cv2
import numpy as np

from scripts.edges import compare, edges


def mask(*points):
    out = np.zeros((20, 32), dtype=np.uint8)
    for y, x in points:
        out[y, x] = 255
    return out


class TestEdges(unittest.TestCase):
    def test_rgb_canny(self):
        rgb = np.zeros((30, 40, 3), dtype=np.uint8)
        rgb[:, 20:, 0] = 255  # Red is bright enough here, blue would not be.
        actual = edges(rgb)
        expected = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, rgb.shape[:2])
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(set(np.unique(actual)), {0, 255})

    def test_disk_boundary_and_no_wrap(self):
        ref = mask((5, 0))
        self.assertEqual(compare(ref, mask((5, 2)))["f1"], 1.0)
        self.assertEqual(compare(ref, mask((6, 2)))["f1"], 0.0)
        self.assertEqual(compare(ref, mask((5, 31)))["f1"], 0.0)
        self.assertEqual(compare(ref, mask((5, 1)), 0)["f1"], 0.0)
        self.assertEqual(compare(ref, ref, 0)["f1"], 1.0)

    def test_independent_matches_and_densities(self):
        ref = mask((5, 5), (15, 15))
        gen = mask((5, 4), (5, 6), (15, 25))
        scores = compare(ref, gen, 1)
        self.assertAlmostEqual(scores["precision"], 2 / 3)
        self.assertAlmostEqual(scores["recall"], 1 / 2)
        self.assertAlmostEqual(scores["f1"], 4 / 7)
        self.assertEqual(scores["target_density"], 2 / 640)
        self.assertEqual(scores["pred_density"], 3 / 640)
        self.assertTrue(all(type(v) is float for v in scores.values()))
        reverse = compare(gen, ref, 1)
        self.assertEqual(reverse["precision"], scores["recall"])
        self.assertEqual(reverse["recall"], scores["precision"])

    def test_shifts_and_signed_excess(self):
        gen = mask((0, 0))
        for point in [(0, 8), (5, 0), (15, 24), (5, 8)]:
            with self.subTest(point=point):
                scores = compare(mask(point), gen, 0)
                self.assertEqual(scores["shift_f1"], 0.25)
                self.assertEqual(scores["excess_f1"], -0.25)
        dense = np.ones_like(gen, dtype=bool)
        self.assertEqual(compare(dense, dense)["shift_f1"], 1.0)
        self.assertEqual(compare(dense, dense)["excess_f1"], 0.0)

    def test_no_evidence_scores_zero(self):
        empty, point = mask(), mask((7, 4))
        for ref, gen in [(empty, empty), (empty, point), (point, empty)]:
            scores = compare(ref, gen)
            for key in ("precision", "recall", "f1", "shift_f1", "excess_f1"):
                self.assertEqual(scores[key], 0.0)
            self.assertEqual(scores["target_density"], np.count_nonzero(ref) / ref.size)
            self.assertEqual(scores["pred_density"], np.count_nonzero(gen) / gen.size)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            edges(mask())
        with self.assertRaises(ValueError):
            compare(mask(), mask()[:-1])
        with self.assertRaises(ValueError):
            compare(mask(), mask(), -1)
        with self.assertRaises(ValueError):
            compare(mask(), mask(), 1.5)


if __name__ == "__main__":
    unittest.main()
