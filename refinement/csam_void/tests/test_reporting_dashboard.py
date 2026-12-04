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
from refinement.reporting import (build_report, extra_series, gallery, panel,
                                  portable_image_cost, representative_order, write_portable_report)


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
                [{"sample_id": "a", "chip": "chip_<test>.png", "rootlot": "ABCDE", "wafer": "07", "processing_scale": 4}])
            with patch("refinement.reporting.comparison",
                       return_value=(rows, {"lost": {"a", "b", "c"}})):
                html = gallery(out, "pooled", ["S1"], 1, "")
            self.assertEqual(html.count('class="chip-case"'), 3)
            self.assertIn('data-page-size="1"', html)
            self.assertIn("chip_&lt;test&gt;.png", html)
            self.assertIn("Lot ABCDE · Wafer 07 · chip_&lt;test&gt;.png", html)
            self.assertIn("<b>Wafer:</b> 07", html)
            self.assertIn("Wafer N/A", html)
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
            self.assertIn("Portable gallery: 1/1 test chips included", html)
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
            self.assertIn('class="method-grid" style="display:block" tabindex="0"', html)
            self.assertIn('<table class="method-row-table" aria-label="One method per row"><tbody>', html)
            self.assertEqual(re.findall(r'<tr class="method-row" data-method="(S\d+)">', html),
                             ["S0", "S1", "S12"])
            self.assertEqual(html.count('</td></tr>'), 3)
            self.assertIn('class="reference-extra"', html)
            self.assertIn('AD anomaly map (normalized)', html)

    def test_representative_order_and_portable_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [(sid, {"gt_raw": "abnormal", "pixel_gt_status": "missing",
                           "equipment": eq}, cats)
                    for sid, eq, cats in (("a", "E1", []), ("b", "E1", ["lost"]),
                                          ("c", "E2", ["new"]), ("d", "E1", ["new"]))]
            groups = {"lost": {"b"}, "new": {"c", "d"}}
            self.assertEqual([r[0] for r in representative_order(rows, groups)][:2], ["b", "c"])
            for sid, _, _ in rows:
                folder = out / "pooled/gallery" / sid
                folder.mkdir(parents=True)
                cv2.imwrite(str(folder / "original.png"), np.zeros((30, 40), dtype=np.uint8))
            with patch("refinement.reporting.comparison", return_value=(rows, groups)):
                html = gallery(out, "pooled", ["S1"], 12, "", portable=(10000, 9600, 2))
                self.assertIn("Portable gallery: 2/4 test chips included", html)
                self.assertEqual(html.count('class="chip-case"'), 2)
                self.assertIn('data-search="b ', html)
                self.assertIn('data-search="c ', html)
                self.assertLessEqual(portable_image_cost(html, out)[0], 10000)
                self.assertEqual(portable_image_cost(html, out)[1], 9600)
                limited = gallery(out, "pooled", ["S1"], 12, "", portable=(10000, 4800, 24))
                self.assertEqual(limited.count('class="chip-case"'), 1)
                targeted = gallery(out, "pooled", ["S1"], 12, "",
                                   portable=(10000, 9600, 2), chip_query="d")
                self.assertEqual(targeted.count('class="chip-case"'), 1)
                self.assertIn('data-search="d ', targeted)

    def test_native_only_uses_native_png_when_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [("a", {"gt_raw": "abnormal", "pixel_gt_status": "missing"}, [])]
            folder = out / "pooled/gallery/a"
            (folder / "native").mkdir(parents=True)
            cv2.imwrite(str(folder / "original.png"), np.zeros((120, 160), dtype=np.uint8))
            cv2.imwrite(str(folder / "native/original.png"), np.zeros((30, 40), dtype=np.uint8))
            with patch("refinement.reporting.comparison", return_value=(rows, {})):
                html = gallery(out, "pooled", ["S1"], 12, "",
                               portable=(10000, 4800, 1), native_only=True)
            self.assertIn("Portable gallery: 1/1 test chips included", html)
            self.assertIn("Working grid not embedded", html)
            self.assertIn('src="pooled/gallery/a/native/original.png"', html)
            self.assertNotIn('src="pooled/gallery/a/original.png"', html)
            self.assertEqual(portable_image_cost(html, out)[1], 4800)

    def test_native_only_retains_working_when_method_native_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [("a", {"gt_raw": "abnormal", "pixel_gt_status": "missing"}, [])]
            folder = out / "pooled/gallery/a"
            (folder / "native").mkdir(parents=True)
            cv2.imwrite(str(folder / "original.png"), np.zeros((12, 16), dtype=np.uint8))
            cv2.imwrite(str(folder / "native/original.png"), np.zeros((3, 4), dtype=np.uint8))
            panels = out / "pooled/S1/test/panels"
            panels.mkdir(parents=True)
            cv2.imwrite(str(panels / "a.png"), np.zeros((12, 32), dtype=np.uint8))
            with patch("refinement.reporting.comparison", return_value=(rows, {})):
                html = gallery(out, "pooled", ["S1"], 12, "",
                               portable=(10000, 10000, 200), native_only=True)
                self.assertIn('src="pooled/S1/test/panels/a.png"', html)
                self.assertIn("working retained where native is incomplete: 1", html)
                self.assertNotIn("Working grid not embedded", html)
                too_small = gallery(out, "pooled", ["S1"], 12, "",
                                    portable=(10000, 1, 200), native_only=True)
                self.assertIn("decoded budget: 1", too_small)
                self.assertIn("Portable gallery: 0/1 test chips included", too_small)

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
