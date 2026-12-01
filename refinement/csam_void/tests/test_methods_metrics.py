import unittest

import numpy as np

from refinement.config import resolve
from refinement.data import Entry, Sample
from refinement.features import fit_scales, response
from refinement.methods.classical import (
    Classical,
    Prediction,
    cut,
    fusion,
    guided,
    hysteresis,
    walk,
)
from refinement.metrics import basic, detail_metrics
from refinement.registry import methods
from refinement.selection import operating


def entry(gt, label=1):
    x = gt.astype(np.float32) if gt is not None else np.zeros((8, 9), np.float32)
    s = Sample("test", x, None, x, gt, "raw_npy")
    r = {
        "gt_raw": "abnormal" if label else "normal",
        "rootlot": "00001",
        "equipment": "e",
        "capture_resolution_um": "100",
        "pixel_gt_status": "annotated" if gt is not None else "missing",
    }
    return Entry(r, s, label, gt)


class Methods(unittest.TestCase):
    def setUp(self):
        self.cfg, _ = resolve(["--out", "unused"])
        self.g = np.zeros((8, 9), bool)
        self.g[4, 3] = 1
        self.e = entry(self.g)

    def test_connectivity_ties_and_no_seed(self):
        a = np.diag([1, 0.5, 0.5])
        domain = np.ones_like(a, bool)
        self.assertEqual(hysteresis(a, domain, 0.5, 1, 4).sum(), 1)
        self.assertEqual(hysteresis(a, domain, 0.5, 1, 8).sum(), 3)
        self.assertEqual(hysteresis(a, domain, 0.5, 1.1).sum(), 0)
        with self.assertRaises(ValueError):
            hysteresis(a, domain, 0.6, 0.5)

    def test_hard_domains_blob_and_constant_guide(self):
        s = self.e.sample
        ctx = {"scales": fit_scales([s], self.cfg)}
        one = Classical("S1", {"low": 0.2, "high": 0.5}).predict(s, ctx)
        two = Classical("S2", {"low": 0.2, "high": 0.5, "radius": 0}).predict(s, ctx)
        np.testing.assert_equal(one.mask, two.mask)
        dil = Classical("S2", {"low": 0.2, "high": 0.5, "radius": 2}).predict(s, ctx)
        self.assertTrue((dil.roi | one.roi == dil.roi).all())
        for k in ("top", "log"):
            blob = response(s, k, 1)
            self.assertGreater(blob[4, 3], blob[0, 0])
        np.testing.assert_allclose(
            guided(s.image * 0, np.ones_like(s.image), 2, 0.01), 1
        )
        np.testing.assert_equal(fusion(s, ctx, [1, 0, 0, 0]), s.normalized_map)
        with self.assertRaises(ValueError):
            fusion(s, ctx, [2, 0, 0, 0])
        s.pred_mask = np.zeros_like(self.g)
        self.assertFalse(
            Classical("S1", {"low": 0, "high": 0}).predict(s, ctx).mask.any()
        )

    def test_random_walker_and_graph_energy(self):
        x = np.array([[0, 0.5, 1]], np.float32)
        p, _ = walk(x, x == 1, x == 0, 1, 4)
        np.testing.assert_allclose(p, x)
        for fg, bg in [(x > 2, x == 0), (x == 1, x < 0)]:
            np.testing.assert_equal(walk(x, fg, bg, 10, 8)[0], fg)
        prob = np.array([[0.1, 0.8, 0.1]], np.float32)
        np.testing.assert_equal(cut(x, prob, 0, 0), prob > 0.5)
        self.assertFalse(cut(x, prob, 10, 0).any())

    def test_matching_merge_split_distance(self):
        gt = self.g.copy()
        gt[4, 5] = 1
        merged = gt.copy()
        merged[4, 4] = 1
        r, _ = basic(entry(gt), Prediction(merged, merged))
        self.assertEqual((r["matched"], r["merges"], r["unmatched"]), (1, 1, 0))
        r, _c = basic(entry(merged), Prediction(gt, gt))
        self.assertEqual((r["matched"], r["splits"], r["unmatched"]), (1, 1, 1))
        shifted = np.roll(self.g, 1, axis=1)
        r, _ = basic(self.e, Prediction(shifted, shifted))
        self.assertEqual((r["matched"], r["tolerant"]), (0, 1))
        shifted = np.roll(shifted, 1, axis=0)
        self.assertEqual(basic(self.e, Prediction(shifted, shifted))[0]["tolerant"], 0)

    def test_metric_oracle_and_denominators(self):
        zero = np.zeros_like(self.g)
        preds = [
            Prediction(self.g.astype(float), self.g, self.g),
            Prediction(zero.astype(float), zero, zero),
            Prediction(zero.astype(float), zero),
        ]
        m, _, _ = detail_metrics(
            [self.e, entry(zero, 0), entry(None)], preds, False, 0, 1
        )
        self.assertEqual((m["n_image"], m["n_pixel"], m["image_recall"]), (3, 2, 0.5))
        for k in (
            "dice",
            "iou",
            "aupro",
            "pixel_ap",
            "pixel_auroc",
            "roi_coverage",
            "defect_macro_dice",
        ):
            self.assertAlmostEqual(m[k], 1)
        m, _, _ = detail_metrics([entry(zero, 0)], [preds[1]], True, 10, 1)
        self.assertIsNone(m["dice"])
        self.assertIsNone(m["rootlot_recall_ci95"])
        self.assertEqual(m["score_kind"], "binary")

    def test_registry_and_infeasible_point(self):
        self.assertEqual(len(methods("all")), 16)
        for arg in ("S1,S1", "X1", ""):
            with self.assertRaises(ValueError):
                methods(arg)
        trial = {
            "trial": 0,
            "tiny_recall": None,
            "tiny_count": 0,
            "void_recall": 1,
            "dice": 0.8,
            "fp_per_image": 1.5,
        }
        pts = operating([trial], self.cfg)
        self.assertFalse(pts["fp@0.5"]["feasible"])
        self.assertFalse(pts["tiny_target"]["feasible"])
        self.assertTrue(pts["dice_best"]["feasible"])
