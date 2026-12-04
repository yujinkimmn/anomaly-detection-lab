"""Regression coverage for report-only visualization changes."""
import base64
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from refinement.io_utils import dump, table
from refinement.methods.classical import Prediction
from refinement.reporting import build_report, extra_series, gallery, panel, write_portable_report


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

    def test_index_is_portable_but_fold_report_keeps_local_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            fold = out / "pooled"
            method = fold / "S1"
            dump(out / "config.json", {"gallery_limit": 12, "search": {"primary_fp": 0.5}})
            dump(out / "results.json", [])
            dump(out / "run_status.json", [{"fold": "pooled", "method": "S1", "status": "ok"}])
            dump(method / "params.json", {"primary": "fixed"})
            table(method / "test/per_image.csv", [{"sample_id": "a", "operating_point": "fixed",
                "label": 1, "gt_raw": "abnormal", "pixel_gt_status": "missing"}])
            table(method / "test/components.csv", [], ["sample_id", "operating_point", "gt_id"])
            image = np.arange(12, dtype=np.uint8).reshape(3, 4)
            sample = SimpleNamespace(id="a", image=image.astype(np.float32) / 255,
                normalized_map=None, pred_mask=None)
            entry = SimpleNamespace(sample=sample, gt=None, row={})
            panel(method / "test/panels", entry,
                Prediction(np.zeros_like(image, dtype=np.float32), image > 6),
                {"fold_dir": fold})
            expected = [(fold / "gallery/a/original.png").read_bytes(),
                        (method / "test/panels/a.png").read_bytes()]
            build_report(out)
            moved = root / "copied.html"
            shutil.copy2(out / "index.html", moved)
            linked = (fold / "report.html").read_text(encoding="utf-8")
            shutil.rmtree(out)
            html = moved.read_text(encoding="utf-8")
            encoded = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
            self.assertEqual([base64.b64decode(x) for x in encoded], expected)
            self.assertRegex(html, r'<details class="chip-case"[^>]* open>')
            self.assertNotRegex(html, r'<details class="chip-case"[^>]* hidden>')
            self.assertIn("1/1 chips with saved images", html)
            self.assertNotIn('data-src="', html)
            self.assertEqual(re.findall(r'href="([^"]+)"', html), ["#gallery-pooled"])
            self.assertIn('src="../pooled/gallery/a/original.png"', linked)
            self.assertIn('src="../pooled/S1/test/panels/a.png"', linked)

    def test_gallery_reports_missing_images_and_prioritizes_first_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [(sid, {"gt_raw": "abnormal", "pixel_gt_status": "missing"}, [])
                    for sid in ("a", "b")]
            folder = out / "pooled/gallery/b"
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder / "original.png"), np.zeros((3, 4), dtype=np.uint8))
            with patch("refinement.reporting.comparison", return_value=(rows, {})):
                html = gallery(out, "pooled", ["S1"], 1, "")
            self.assertIn("1/2 chips with saved images", html)
            self.assertIn("PNG not saved in this run", html)
            first = re.search(r'<details class="chip-case"[^>]*>', html).group()
            self.assertIn('data-search="b ', first)
            self.assertIn(" open>", first)
            with patch("refinement.reporting.comparison", return_value=([], {})):
                empty = gallery(out, "pooled", [], 1, "")
            self.assertIn("No successful methods", empty)

    def test_fixed_references_and_method_selection_markup(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [("a", {"gt_raw": "abnormal", "pixel_gt_status": "annotated"}, [])]
            folder = out / "pooled/gallery/a"
            folder.mkdir(parents=True)
            for name in ("original", "gt", "prior", "ad_roi"):
                cv2.imwrite(str(folder / (name + ".png")), np.zeros((3, 4), dtype=np.uint8))
            for method in ("S0", "S1", "S12"):
                panels = out / "pooled" / method / "test/panels"
                panels.mkdir(parents=True)
                cv2.imwrite(str(panels / "a.png"), np.zeros((3, 12), dtype=np.uint8))
            with patch("refinement.reporting.comparison", return_value=(rows, {})):
                html = gallery(out, "pooled", ["S0", "S1", "S12"], 1, "")
            self.assertEqual(html.count('class="method-choice"'), 16)
            self.assertIn('value="S12" checked', html)
            self.assertIn('value="S15" disabled', html)
            self.assertIn('class="paired-grid"', html)
            self.assertIn('class="common-grid"><h5>Fixed reference</h5>', html)
            self.assertIn('class="method-grid" tabindex="0"', html)
            self.assertIn('class="reference-extra"', html)
            self.assertIn('AD anomaly map (normalized)', html)

    def test_portable_writer_does_not_replace_report_on_missing_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = out / "index.html"
            report.write_text("existing report", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                write_portable_report(report,
                    '<img loading="lazy" data-panes="1" data-src="missing.png">', out)
            self.assertEqual(report.read_text(encoding="utf-8"), "existing report")
            self.assertEqual(list(out.iterdir()), [report])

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
