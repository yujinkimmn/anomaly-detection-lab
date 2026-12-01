"""Exercise public CLI, real learning backends and the serialised reports on invented data."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from refinement.config import BASE, resolve
from refinement.data import binary
from refinement.io_utils import read_csv, read_json, sha
from refinement.registry import REGISTRY
from refinement.runner import run
from tools.make_demo import make, write_png


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.data = False
        self.records = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ("img", "a"):
            self.urls.append(attrs["src" if tag == "img" else "href"])
        self.data = tag == "script" and attrs.get("id") == "data"

    def handle_endtag(self, tag):
        if tag == "script":
            self.data = False

    def handle_data(self, data):
        if self.data:
            self.records = json.loads(data)


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.temp.name)
        cls.yaml = make(cls.d / "demo")
        cls.out = cls.d / "all"
        cls.result = subprocess.run(
            [
                sys.executable,
                "refinement/csam_void/run.py",
                "--config",
                str(cls.yaml),
                "--methods",
                "all",
                "--out",
                str(cls.out),
                "--save-maps",
            ],
            check=False,
            cwd=BASE.parents[1],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=240,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def execute(self, name, *args, override=None):
        out = self.d / name
        cfg, _ = resolve(["--config", str(self.yaml), "--out", str(out), *args])
        if override:
            override(cfg)
        with redirect_stdout(io.StringIO()):
            code = run(cfg, out)
        return code, out

    def test_all_native_outputs_and_status(self):
        self.assertEqual(self.result.returncode, 2, self.result.stdout)
        state = {s["method"]: s for s in read_json(self.out / "run_status.json")}
        self.assertEqual(set(state), set(REGISTRY))
        self.assertEqual(
            {m for m, s in state.items() if s["status"] == "ok"},
            set(REGISTRY) - {"S15"},
            self.result.stdout,
        )
        self.assertIn("checkpoint", state["S15"]["reason"].lower())
        manifest = read_csv(self.out / "manifest.csv")
        self.assertEqual(len(manifest), 49)
        for m in set(REGISTRY) - {"S15"}:
            base = self.out / "pooled" / m
            params = read_json(base / "params.json")
            metrics = read_json(base / "test/metrics.json")[params["primary"]]
            self.assertEqual(
                (metrics["n_image"], metrics["n_pixel"], metrics["image_positive"]),
                (10, 8, 6),
            )
            for r in manifest:
                if r["split"] != "test":
                    continue
                prefix = base / "test/maps" / r["sample_id"]
                arr = np.load(str(prefix) + "_score.npy")
                self.assertEqual(arr.shape, (24, 32))
                self.assertTrue(np.isfinite(arr).all())
                self.assertEqual(binary(str(prefix) + "_mask.png").shape, arr.shape)
                if r["label"] == "1" and r["pixel_gt_status"] == "missing":
                    self.assertFalse(
                        (
                            self.out / "pooled/gallery" / r["sample_id"] / "gt.png"
                        ).exists()
                    )
            self.assertTrue(
                (base / "val/trials.csv").is_file() or (base / "trials.csv").is_file()
            )
        history = read_csv(self.out / "pooled/S14/history.csv")
        self.assertEqual(
            {r["stage"] for r in history}, {"synthetic_pretrain", "fine_tune"}
        )
        synthetic = read_csv(self.out / "pooled/S14/synthetic.csv")
        self.assertTrue(
            {r["parent_id"] for r in synthetic}
            <= {
                r["sample_id"]
                for r in manifest
                if r["split"] == "train" and r["label"] == "0"
            }
        )

    def test_offline_report_and_numbers(self):
        results = read_json(self.out / "results.json")
        csv = read_csv(self.out / "summary.csv")
        self.assertEqual(len(results), len(csv))
        for file in ("index.html", "pooled/report.html"):
            parser = Links()
            path = self.out / file
            parser.feed(path.read_text(encoding="utf-8"))
            self.assertGreater(len(parser.urls), 20)
            self.assertTrue(all((path.parent / url).is_file() for url in parser.urls))
            for record in parser.records:
                if record["size"] == "All" and record["equipment"] == "All":
                    matched = next(
                        r
                        for r in results
                        if all(
                            r[k] == record[k]
                            for k in ("method", "split", "operating_point", "fold")
                        )
                    )
                    self.assertEqual(record["dice"], matched["dice"])
        for i, r in enumerate(results):
            if r["status"] == "ok":
                self.assertAlmostEqual(float(csv[i]["dice"]), r["dice"])

    def test_strict_partial_missing_and_holdout(self):
        code, out = self.execute("strict", "--strict", "--methods", "S0,S15")
        self.assertEqual(code, 2)
        self.assertEqual(
            [r["status"] for r in read_json(out / "run_status.json")],
            ["skipped", "blocked"],
        )
        code, out = self.execute(
            "holdout",
            "--protocol",
            "holdout",
            "--methods",
            "S0",
            "--holdout-equipment",
            "absent",
        )
        self.assertEqual(code, 2)
        self.assertEqual(read_json(out / "run_status.json")[0]["status"], "blocked")
        code, out = self.execute(
            "both",
            "--protocol",
            "both",
            "--methods",
            "S1",
            "--holdout-equipment",
            "demo-A",
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(read_json(out / "split_audit.json")), 2)

    def test_repeatability_frozen_threshold_and_reloaded_checkpoints(self):
        code, out = self.execute("repeat", "--methods", "S1,S10,S12", "--save-maps")
        self.assertEqual(code, 0)
        for m in ("S1", "S10", "S12"):
            for path in (out / "pooled" / m / "test/maps").glob("*"):
                original = self.out / path.relative_to(out)
                self.assertEqual(sha(path), sha(original))

        def test_only(cfg):
            cfg["dataset"]["paths"] = [
                str(self.d / "demo/captures" / f"DEMO-{i}") for i in [4, 5]
            ]
            cfg["dataset"].pop("root")

        code, frozen = self.execute(
            "frozen",
            "--methods",
            "S1,S10,S12",
            "--save-maps",
            "--frozen-run",
            str(out),
            override=test_only,
        )
        self.assertEqual(code, 0)
        for path in (frozen / "pooled").glob("S*/test/maps/*"):
            self.assertEqual(sha(path), sha(out / path.relative_to(frozen)))

    def test_test_gt_perturbation_and_resume(self):
        # Change only a held-out GT mask. A fresh run must keep validation decisions and test predictions.
        data = make(self.d / "perturb", False)
        cfg, out = resolve(
            [
                "--config",
                str(data),
                "--methods",
                "S1",
                "--save-maps",
                "--out",
                str(self.d / "before"),
            ]
        )
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run(cfg, out), 0)
            self.assertEqual(run(dict(cfg, resume=True), out), 0)
        before = sha(out / "index.html")
        mask = data.parent / "captures/DEMO-4/01/100/review/masks/chip_X001_Y001.png"
        g = binary(mask)
        write_png(mask, np.roll(g, 5, axis=1).astype(np.uint8))
        with (
            self.assertRaisesRegex(ValueError, "fingerprint"),
            redirect_stdout(io.StringIO()),
        ):
            run(dict(cfg, resume=True), out)
        self.assertEqual(before, sha(out / "index.html"))
        after = self.d / "after"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run(cfg, after), 0)
        for path in (out / "pooled/S1/test/maps").glob("*"):
            self.assertEqual(sha(path), sha(after / path.relative_to(out)))
        for name in ("before", "after"):
            p = read_json(self.d / name / "pooled/S1/params.json")
            choices = {k: v["params"] for k, v in p["operating_points"].items()}
            if name == "before":
                known = choices
            else:
                self.assertEqual(known, choices)
        with self.assertRaises(FileExistsError):
            run(cfg, out)

    def test_missing_train_maps_isolated_from_image_only(self):
        data = make(self.d / "missing-train", False)
        for p in (data.parent / "captures/DEMO-0").glob(
            "*/*/results_*/images/target/proc/*.png"
        ):
            p.unlink()
        cfg, out = resolve(
            [
                "--config",
                str(data),
                "--methods",
                "S11,S12",
                "--out",
                str(self.d / "missing-result"),
            ]
        )
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run(cfg, out), 2)
        self.assertEqual(
            [r["status"] for r in read_json(out / "run_status.json")], ["ok", "blocked"]
        )

    def test_failed_method_and_fatal_input_report(self):
        def bad_weights(cfg):
            cfg["search"]["grids"]["S9"]["weights"] = [[1, 1, 1, 1]]

        code, out = self.execute("failed", "--methods", "S0,S9", override=bad_weights)
        self.assertEqual(code, 2)
        self.assertEqual(
            [r["status"] for r in read_json(out / "run_status.json")], ["ok", "failed"]
        )
        self.assertIn("weights", read_json(out / "pooled/S9/status.json")["reason"])
        code, out = self.execute(
            "fatal", "--methods", "S0", "--data-root", str(self.d / "absent")
        )
        self.assertEqual(code, 1)
        self.assertIn("directory missing", (out / "index.html").read_text())

    def test_no_test_labels_in_inference_type(self):
        from dataclasses import fields

        from refinement.data import Sample

        self.assertEqual(
            {f.name for f in fields(Sample)},
            {
                "id",
                "image",
                "anomaly_map",
                "normalized_map",
                "pred_mask",
                "kind",
                "cache",
            },
        )


if __name__ == "__main__":
    unittest.main()
