import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from refinement.config import resolve
from refinement.data import (
    align,
    binary,
    discover,
    float_map,
    fold_entries,
    gray,
    load_rows,
    normalize,
)
from refinement.heatmap import DecodeError, decode, palette
from refinement.io_utils import table
from tools.make_demo import make, write_png
from tools.prepare_ad_manifest import convert


class Dataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.demo = Path(cls.temp.name) / "fixture unicode 공백"
        cls.yaml = make(cls.demo, False)
        cls.config, _ = resolve(["--config", str(cls.yaml), "--out", cls.temp.name])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_scope_filters_and_equivalent_cli(self):
        cfg = deepcopy(self.config)
        cfg["dataset"]["capture_resolutions"] = ["100"]
        rows = discover(cfg, [])
        paths = [
            str(self.demo / "captures" / "DEMO-0"),
            str(self.demo / "captures" / "DEMO-0/01/100"),
        ]
        limited, _ = resolve(
            [
                "--config",
                str(self.yaml),
                "--dataset-path",
                paths[0],
                "--dataset-path",
                paths[1],
                "--capture-resolution",
                "100",
                "--out",
                self.temp.name,
            ]
        )
        self.assertEqual(
            discover(limited, []), [r for r in rows if r["lot_dir"] == "DEMO-0"]
        )
        cli, _ = resolve(
            [
                "--data-root",
                str(self.demo / "captures"),
                "--ad-model",
                "demoAD",
                "--capture-resolution",
                "100",
                "--out",
                self.temp.name,
            ]
        )
        self.assertEqual(
            [r["sample_id"] for r in discover(cli, [])], [r["sample_id"] for r in rows]
        )
        self.assertEqual(len({r["sample_id"] for r in rows}), 42)
        self.assertTrue(all(r["equipment"] not in ("100", "50") for r in rows))

    def test_gt_subset_and_split(self):
        rows = discover(self.config, [])
        entries, _ = load_rows(rows, self.config, [])
        self.assertEqual(len(entries), 49)
        self.assertEqual(sum(e.label == 1 and e.gt is None for e in entries), 7)
        self.assertEqual(sum(e.label == -1 and e.gt is None for e in entries), 14)
        parts = fold_entries(entries, self.config)
        sets = [{e.row["rootlot"] for e in v} for v in parts.values()]
        self.assertFalse(sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])
        self.assertIn("00001", sets[0])
        hold = fold_entries(entries, self.config, "demo-A")
        testlots = {e.row["rootlot"] for e in hold["test"]}
        self.assertFalse(
            any(e.row["rootlot"] in testlots for e in hold["train"] + hold["val"])
        )
        self.assertTrue(all(e.row["equipment"] == "demo-A" for e in hold["test"]))

    def test_leakage_duplicates_and_conflicts(self):
        rows = discover(self.config, [])
        entries, _ = load_rows(rows, self.config, [])
        entries[0].row["split"] = "test"
        with self.assertRaisesRegex(ValueError, "leakage"):
            fold_entries(entries, self.config)
        bad = deepcopy(rows[0])
        bad["sample_id"] = "unique"
        with self.assertRaisesRegex(ValueError, "duplicate image"):
            load_rows([rows[0], bad], self.config, [])
        row = deepcopy(rows[1])
        row.pop("label")
        row["gt_raw"] = "normal"
        audit = []
        e = load_rows([row], self.config, audit)[0][0]
        self.assertIsNone(e.gt)
        self.assertEqual(e.row["pixel_gt_status"], "conflict")
        self.assertEqual(audit[0]["severity"], "error")

    def test_bom_orphans_and_ambiguous_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = deepcopy(self.config)
            cap = Path(tmp) / "alias/02/100"
            cfg["dataset"]["root"] = tmp
            chip = "chip_X01_Y2.png"
            write_png(cap / "target" / chip, np.ones((4, 7), np.uint8))
            review = cap / "review/gt.csv"
            review.parent.mkdir()
            review.write_text(
                " rootlot ,wafer,chip,gt\n00007,02,"
                + chip
                + ", abnormal \n00007,02,orphan.png,normal\n",
                encoding="utf-8-sig",
            )
            audit = []
            rows = discover(cfg, audit)
            self.assertEqual(
                (rows[0]["rootlot"], rows[0]["wafer"], rows[0]["gt_raw"]),
                ("00007", "02", "abnormal"),
            )
            self.assertTrue(any("orphan" in a["issue"] for a in audit))
            with review.open("a") as f:
                f.write("00007,2," + chip + ",normal\n")
            audit = []
            discover(cfg, audit)
            self.assertTrue(any(a["severity"] == "fatal" for a in audit))

    def test_alphanumeric_rootlot_discovery_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = deepcopy(self.config)
            cfg["dataset"]["root"] = tmp
            cap = Path(tmp) / "alias/02/100"
            chip = "chip_X01_Y2.png"
            write_png(cap / "target" / chip, np.ones((4, 7), np.uint8))
            review = cap / "review/gt.csv"
            review.parent.mkdir()
            for rootlot in ("0aB01", "AB123", "00123"):
                with self.subTest(rootlot=rootlot):
                    review.write_text(
                        f"rootlot,wafer,chip,gt\n{rootlot},02,{chip},normal\n",
                        encoding="utf-8",
                    )
                    audit = []
                    rows = discover(cfg, audit)
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["rootlot"], rootlot)
                    self.assertFalse(any(a["severity"] == "fatal" for a in audit))
                    entries, _ = load_rows(rows, cfg, [])
                    self.assertEqual(entries[0].row["rootlot"], rootlot)
                    invalid = dict(rows[0], rootlot="AB-12")
                    with self.assertRaisesRegex(ValueError, "invalid rootlot"):
                        load_rows([invalid], cfg, [])
            for rootlot in ("AB-12", "AB1234", "AB12"):
                with self.subTest(invalid_rootlot=rootlot):
                    review.write_text(
                        f"rootlot,wafer,chip,gt\n{rootlot},02,{chip},normal\n",
                        encoding="utf-8",
                    )
                    audit = []
                    self.assertEqual(discover(cfg, audit), [])
                    self.assertTrue(any(a["severity"] == "fatal" for a in audit))

    def test_partial_masks_and_binary_encoding(self):
        row = discover(self.config, [])[1]
        row["mask_completeness"] = "partial"
        row["ignore_mask"] = row["mask"]
        entry = load_rows([row], self.config, [])[0][0]
        self.assertIsNone(entry.gt)
        self.assertIsNotNone(entry.partial)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.png"
            write_png(p, np.full((3, 4), 17, np.uint8))
            with self.assertRaises(ValueError):
                binary(p)
            write_png(p, np.zeros((3, 4, 3), np.uint8))
            with self.assertRaises(ValueError):
                gray(p)

    def test_lut_exact_tolerant_tie_and_overlay(self):
        lut = palette("opencv_jet")
        rgb = lut.reshape(16, 16, 3)
        values, name, stats = decode(
            rgb, {"colormap": ["opencv_jet", "matplotlib_jet"]}
        )
        np.testing.assert_allclose(values, np.arange(256).reshape(16, 16) / 255)
        self.assertEqual(stats[name]["exact"], 1)
        reverse, _, _ = decode(rgb[..., ::-1], {"color_order": "BGR"})
        np.testing.assert_equal(reverse, values)
        changed = rgb.copy()
        changed[0, 0, 1] += 1
        with self.assertRaises(DecodeError):
            decode(changed, {})
        self.assertLess(decode(changed, {"tolerance": 1})[2][name]["exact"], 1)
        with self.assertRaises(DecodeError):
            decode(np.zeros_like(rgb), {})
        with self.assertRaisesRegex(DecodeError, "ambiguous LUT"):
            decode(rgb, {"colormap": [name, name]})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "palette.npy"
            np.save(p, np.array([[0, 0, 0], [0, 0, 0], [1, 2, 3]], np.uint8))
            with self.assertRaises(DecodeError):
                decode(np.zeros((1, 1, 3), np.uint8), {"colormap": str(p)})

    def test_opt_in_adjacent_heatmap_ties(self):
        lut = palette("opencv_jet")
        rgb = np.array([[[0, 0, 130]]], dtype=np.uint8)
        self.assertEqual(lut[0].tolist(), [0, 0, 128])
        self.assertEqual(lut[1].tolist(), [0, 0, 132])
        with self.assertRaises(DecodeError):
            decode(rgb, {"tolerance": 2})
        opts = {"tolerance": 2, "allow_adjacent_ties": True}
        values, name, stats = decode(rgb, opts)
        np.testing.assert_allclose(values, [[0.5 / 255]])
        self.assertEqual(stats[name]["resolved_adjacent"], 1)
        self.assertEqual(stats[name]["unresolved_ambiguous"], 0)
        with self.assertRaises(DecodeError):
            decode(rgb, dict(opts, tolerance=1))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nonadjacent.npy"
            np.save(p, np.array([[0, 0, 128], [255, 0, 0], [0, 0, 132]], np.uint8))
            with self.assertRaises(DecodeError):
                decode(rgb, dict(opts, colormap=str(p)))

    def test_float_npy_native_and_upsampled_grids(self):
        from refinement.metrics import basic, native_prediction
        from refinement.methods.classical import Prediction

        with tempfile.TemporaryDirectory() as tmp:
            cfg = deepcopy(self.config)
            cap = Path(tmp) / "alias/02/100"
            chip = "chip_X01_Y2.png"
            stem = Path(chip).stem
            native = np.arange(12, dtype=np.uint8).reshape(3, 4)
            gt = np.zeros((3, 4), np.uint8)
            gt[1, 2] = 255
            write_png(cap / "target" / chip, native)
            write_png(cap / "review/masks" / chip, gt)
            (cap / "review/gt.csv").write_text(
                f"rootlot,wafer,chip,gt\nAB123,02,{chip},abnormal\n",
                encoding="utf-8",
            )
            work = np.linspace(0, 1, 12 * 16, dtype=np.float32).reshape(12, 16)
            image_path = cap / "target_float" / (stem + ".npy")
            image_path.parent.mkdir()
            np.save(image_path, work)
            map_path = cap / "results_demoAD/images/target/proc" / (stem + ".npy")
            map_path.parent.mkdir(parents=True)
            np.save(map_path, work)
            ds = cfg["dataset"]
            ds["root"] = tmp
            ds["ad_model"] = "demoAD"
            ds["image_input"] = {"kind": "float_npy", "scale": 4, "template": "target_float/{stem}.npy"}
            ds["ad_output"].update(kind="normalized_npy", spatial_scale=4)
            ds["gt_policy"]["masks_complete"] = True
            for grid in ("native", "upsampled"):
                with self.subTest(grid=grid):
                    ds["processing_grid"] = grid
                    rows = discover(cfg, [])
                    entries, hashes = load_rows(rows, cfg, [])
                    e = entries[0]
                    self.assertIn(str(image_path), hashes)
                    self.assertIn(str(map_path), hashes)
                    if grid == "native":
                        expected = work.reshape(3, 4, 4, 4).mean(axis=(1, 3))
                        np.testing.assert_allclose(e.sample.image, expected, atol=1e-7)
                        np.testing.assert_allclose(e.sample.normalized_map, expected, atol=1e-7)
                        self.assertEqual(int(e.gt.sum()), 1)
                    else:
                        np.testing.assert_array_equal(e.sample.image, work)
                        np.testing.assert_array_equal(e.sample.normalized_map, work)
                        self.assertEqual(int(e.gt.sum()), 16)
                        mask = np.zeros_like(e.gt)
                        mask[7, 11] = True
                        pred = Prediction(work, mask)
                        projected = native_prediction(e, pred)
                        self.assertEqual(projected.mask.shape, (3, 4))
                        self.assertEqual(int(projected.mask.sum()), 1)
                        self.assertTrue(projected.mask[1, 2])
                        row, _ = basic(e, pred)
                        self.assertEqual((row["tp"], row["fp"], row["fn"], row["tiny"]), (1, 0, 0, 1))
            np.save(map_path, np.full_like(work, 1.1))
            audit = []
            entries, _ = load_rows(discover(cfg, []), cfg, audit)
            self.assertIsNone(entries[0].sample.normalized_map)
            self.assertTrue(any("in [0,1]" in a["issue"] for a in audit))

    def test_float_only_cohort_and_stale_csv_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = deepcopy(self.config)
            cap = Path(tmp) / "alias/02/100"
            ds = cfg["dataset"]
            ds.pop("root", None)
            ds["paths"] = [str(cap), str(cap.parent)]
            ds["image_input"] = {
                "kind": "float_npy", "scale": 4,
                "template": "new_images/{stem}.npy", "native_shape": [3, 4],
            }
            ds["processing_grid"] = "upsampled"
            ds["gt_mask_template"] = "new_masks/{chip}"
            ds["gt_policy"]["masks_complete"] = True
            ds["ad_output"].update(
                kind="normalized_npy", spatial_scale=4,
                anomaly_map_template="new_ad/{stem}.npy",
            )
            for folder in ("new_images", "new_ad", "review"):
                (cap / folder).mkdir(parents=True)
            a = np.linspace(0, 1, 192, dtype=np.float32).reshape(12, 16)
            for stem, values in (("chip_X1_Y2", a), ("chip_X3_Y4", 1 - a)):
                np.save(cap / "new_images" / (stem + ".npy"), values)
                np.save(cap / "new_ad" / (stem + ".npy"), values)
            np.save(cap / "new_ad/chip_X9_Y9.npy", a)
            gt = np.zeros((3, 4), np.uint8)
            gt[1, 2] = 255
            write_png(cap / "new_masks/chip_X1_Y2.png", gt)
            review = cap / "review/gt.csv"
            review.write_text(
                "rootlot,wafer,chip,gt,path\n"
                "AB123,02,D:\\old\\chip_X1_Y2.png,abnormal,D:\\missing\\a.png\n"
                "AB123,02,/old/chip_X3_Y4.npy,abnormal,/missing/b.npy\n"
                "CD456,99,/old/chip_X9_Y9.png,normal,/missing/c.png\n",
                encoding="utf-8",
            )
            audit = []
            rows = discover(cfg, audit)
            self.assertFalse((cap / "target").exists())
            self.assertEqual([r["chip"] for r in rows], ["chip_X1_Y2.png", "chip_X3_Y4.png"])
            self.assertTrue(all(r["image"] == r["image_float"] for r in rows))
            self.assertTrue(all(r["rootlot"] == "AB123" for r in rows))
            self.assertFalse(any(x["severity"] in ("error", "fatal") for x in audit))
            self.assertTrue(any("orphan AD" in x["issue"] for x in audit))
            entries, _ = load_rows(rows, cfg, audit)
            self.assertEqual(entries[0].row["native_shape"], [3, 4])
            self.assertEqual(int(entries[0].gt.sum()), 16)
            self.assertEqual(entries[1].label, 1)
            self.assertIsNone(entries[1].gt)
            np.testing.assert_array_equal(entries[0].sample.image, a)
            np.testing.assert_array_equal(entries[0].sample.normalized_map, a)
            manifest = Path(tmp) / "manifest.csv"
            table(manifest, rows)
            reuse = deepcopy(cfg)
            reuse["dataset"].pop("paths")
            reuse["manifest"] = str(manifest)
            self.assertEqual(len(load_rows(discover(reuse, []), reuse, [])[0]), 2)
            ds["processing_grid"] = "native"
            entries, _ = load_rows(discover(cfg, []), cfg, [])
            self.assertEqual(entries[0].sample.image.shape, (3, 4))
            self.assertEqual(int(entries[0].gt.sum()), 1)
            ds["image_input"]["native_shape"] = [4, 3]
            with self.assertRaisesRegex(ValueError, "native shape mismatch"):
                load_rows(discover(cfg, []), cfg, [])
            ds["image_input"].pop("native_shape")
            np.save(cap / "new_images/chip_X1_Y2.npy", a[:11])
            with self.assertRaisesRegex(ValueError, "not divisible"):
                load_rows(discover(cfg, []), cfg, [])
            np.save(cap / "new_images/chip_X1_Y2.npy", a)
            write_png(cap / "new_masks/chip_X1_Y2.png", np.zeros((4, 3), np.uint8))
            with self.assertRaisesRegex(ValueError, "native GT shape mismatch"):
                load_rows(discover(cfg, []), cfg, [])
            with review.open("a") as f:
                f.write("AB123,02,/another/chip_X1_Y2.npy,normal,/missing/d.npy\n")
            audit = []
            discover(cfg, audit)
            self.assertTrue(any(x["severity"] == "fatal" for x in audit))

    def test_geometry_calibration_and_finite(self):
        raw = np.arange(24, dtype=np.float32).reshape(4, 6)
        with self.assertRaises(ValueError):
            align(raw, (6, 4), None)
        geom = {
            "encoded_shape": [4, 6],
            "native_shape": [2, 4],
            "padding": [1, 1, 1, 1],
        }
        np.testing.assert_equal(align(raw, (2, 4), geom), raw[1:-1, 1:-1])
        np.testing.assert_equal(
            align(raw > 12, (2, 4), geom, True), raw[1:-1, 1:-1] > 12
        )
        for lo, hi in [(1, 1), (0, 2)]:
            n = normalize(
                np.array([0, 1, 2], np.float32),
                {"pixel_threshold": 1, "pixel_min": lo, "pixel_max": hi},
            )
            np.testing.assert_equal(n, [0, 0.5, 1])
            np.testing.assert_equal(n > 0.5, [False, False, True])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.npy"
            np.save(p, np.array([[np.inf]]))
            with self.assertRaises(ValueError):
                float_map(p)

    def test_legacy_ad_adapter(self):
        from refinement.io_utils import dump

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exp = d / "PaDiM"
            img = d / "01" / "original.png"
            write_png(img, np.arange(6, dtype=np.uint8).reshape(2, 3))
            item = {
                "image": str(img),
                "mask": "",
                "label": "0",
                "split": "test",
                "equipment": "a",
                "lot": "00009",
                "wafer": "01",
            }
            table(d / "src.csv", [item])
            member = dict(item, id="2", image="Z:/old/01/original.png")
            dump(d / "audit.json", {"test": [member]})
            table(exp / "test/scores.csv", [dict(member, prediction="0")])
            raw = np.arange(6, dtype=np.float32).reshape(2, 3)
            np.save(exp / "test/2.npy", raw)
            dump(
                exp / "threshold.json",
                {"pixel_threshold": 2, "pixel_min": 0, "pixel_max": 5},
            )
            rows = convert(d / "src.csv", exp, d / "audit.json", {"Z:/old": tmp})
            e = load_rows(rows, self.config, [])[0][0]
            np.testing.assert_equal(e.sample.pred_mask, raw > 2)
            norm = np.full_like(raw, 0.5)
            np.save(exp / "test/2_normalized.npy", norm)
            self.assertFalse(
                load_rows(
                    convert(d / "src.csv", exp, d / "audit.json", {"Z:/old": tmp}),
                    self.config,
                    [],
                )[0][0].sample.pred_mask.any()
            )
            table(
                exp / "test/scores.csv", [dict(member, image="wrong", prediction="0")]
            )
            with self.assertRaisesRegex(ValueError, "mismatch"):
                convert(d / "src.csv", exp, d / "audit.json", {"Z:/old": tmp})
