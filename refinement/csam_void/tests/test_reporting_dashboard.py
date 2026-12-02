"""Regression coverage for report-only visualization changes."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from refinement.io_utils import table
from refinement.methods.classical import Prediction
from refinement.reporting import extra_series, gallery, panel


class ReportingDashboardTests(unittest.TestCase):
    def test_native_panel_matches_or_projection_and_preserves_missing_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            fold = Path(tmp) / "pooled"
            dest = fold / "S1" / "test" / "panels"
            image = np.zeros((8, 12), np.float32)
            mask = np.zeros_like(image, dtype=bool)
            mask[1, 1] = True
            mask[5, 9] = True
            gt = np.zeros_like(mask)
            gt[:4, :4] = True
            gt[:4, 4:8] = True
            for sid, truth in (("annotated", gt), ("missing", None)):
                sample = SimpleNamespace(id=sid, image=image,
                    normalized_map=mask.astype(np.float32), pred_mask=mask)
                entry = SimpleNamespace(sample=sample, gt=truth,
                    row={"processing_scale": 4, "native_shape": [2, 3]})
                panel(dest, entry, Prediction(mask.astype(np.float32), mask),
                    {"fold_dir": fold})
                working = cv2.imread(str(dest / (sid + ".png")))
                native = cv2.imread(str(dest.parent / "native_panels" / (sid + ".png")))
                panes = 3 if truth is not None else 2
                self.assertEqual(working.shape, (8, 12 * panes, 3))
                self.assertEqual(native.shape, (2, 3 * panes, 3))
                np.testing.assert_array_equal(native[:, 3:6, 0] > 0,
                    mask.reshape(2, 4, 3, 4).max(axis=(1, 3)))
                if truth is not None:
                    self.assertEqual(tuple(native[0, 6]), (75, 220, 40))
                    self.assertEqual(tuple(native[0, 7]), (255, 180, 30))
                    self.assertEqual(tuple(native[1, 8]), (40, 50, 255))
                else:
                    self.assertFalse((fold / "gallery" / sid / "native/gt.png").exists())

    def test_gallery_pages_keep_every_chip_and_escape_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [(sid, {"gt_raw": "abnormal", "rootlot": "ABCDE",
                "equipment": "eq1", "pixel_gt_status": "missing"}, ["lost"])
                for sid in ("a", "b", "c")]
            table(out / "pooled" / "manifest.csv",
                [{"sample_id": "a", "chip": "chip_<test>.png", "processing_scale": 4}])
            with patch("refinement.reporting.comparison",
                       return_value=(rows, {"lost": {"a", "b", "c"}})):
                html = gallery(out, "pooled", ["S1"], 1, "")
            self.assertEqual(html.count('class="chip-case"'), 3)
            self.assertIn('data-page-size="1"', html)
            self.assertIn("chip_&lt;test&gt;.png", html)
            self.assertIn("GT not annotated", html)
            self.assertIn("Native panels unavailable", html)

    def test_extra_series_reads_only_existing_success_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            base = out / "pooled" / "S12"
            table(base / "val" / "curves.csv",
                [{"source": "validation search", "trial": 0, "fp_per_image": 0,
                  "void_recall": 0.8, "dice": 0.6}])
            table(base / "history.csv", [{"epoch": 1, "train_loss": 0.5}])
            result = extra_series(out, [
                {"status": "ok", "fold": "pooled", "method": "S12"},
                {"status": "blocked", "fold": "pooled", "method": "S15"}])
            self.assertEqual(len(result["trials"]), 1)
            self.assertEqual(result["trials"][0]["split"], "val")
            self.assertEqual(result["trials"][0]["fp_per_image"], "0")
            self.assertEqual(result["histories"][0]["method"], "S12")


if __name__ == "__main__":
    unittest.main()
