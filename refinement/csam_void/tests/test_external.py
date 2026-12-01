import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from refinement.config import resolve
from refinement.data import Entry, Sample
from refinement.io_utils import Blocked, table
from refinement.methods.sam import SAM, inverse_binary, prompts
from refinement.providers import generate
from refinement.runner import preflight
from tools.make_demo import write_png


class ExternalContracts(unittest.TestCase):
    def test_sam_prompts_native_inverse_and_empty(self):
        domain = np.zeros((3, 7), bool)
        domain[1, 3:5] = 1
        prior = np.arange(21, dtype=np.float32).reshape(3, 7)
        box, xy, labels = prompts(domain, domain, prior, 1)
        np.testing.assert_equal(box, [2, 0, 5, 2])
        np.testing.assert_equal(xy[labels == 1], [[4, 1]])
        self.assertTrue(all(not domain[y, x] for x, y in xy[labels == 0]))
        logits = np.zeros((4, 4))
        logits[0, 1] = 2
        back = inverse_binary(logits, 0, 8, (4, 8), (2, 4))
        np.testing.assert_equal(back[0], [0, 1, 0, 0])
        s = Sample("test", prior, None, prior, domain & False, "raw_npy")
        self.assertFalse(SAM("S15", {"margin": 1}).predict(s, {}).mask.any())

    def test_presupplied_synthetic_triplets_check_parent(self):
        shape = (5, 7)
        x = np.zeros(shape, np.float32)
        normal = Entry(
            {"rootlot": "00001", "ad_run_id": "unit"},
            Sample("parent", x, None, x, None, "raw_npy"),
            0,
            x.astype(bool),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_png(root / "image.png", x.astype(np.uint8))
            g = x.astype(np.uint8)
            g[1, 2] = 1
            write_png(root / "gt.png", g)
            np.save(root / "prior.npy", x)
            row = {
                "rootlot": "00001",
                "ad_run_id": "unit",
                "provider_hash": "a" * 64,
                "image": "image.png",
                "mask": "gt.png",
                "normalized_map": "prior.npy",
                "parent_id": "parent",
                "seed": 1,
            }
            table(root / "triplets.csv", [row])
            cfg = {
                "provider": {"triplets": str(root / "triplets.csv"), "sha256": "a" * 64}
            }
            samples, history = generate([normal], cfg, {})
            self.assertEqual(len(history), 1)
            self.assertEqual(samples[0].gt.sum(), 1)
            self.assertFalse(samples[0].sample.normalized_map.any())
            table(root / "triplets.csv", [dict(row, parent_id="held-out")])
            with self.assertRaisesRegex(Blocked, "parent"):
                generate([normal], cfg, {})

    def test_dependency_failure_and_no_positive_validation(self):
        cfg, _ = resolve(["--out", "unused"])
        x = np.ones((3, 5), np.float32)
        s = Sample("test", x, None, x, x > 0, "raw_npy")
        e = Entry({}, s, 1, x > 0)
        parts = {key: [e] for key in ("train", "val", "test")}
        with (
            patch(
                "refinement.runner.import_module",
                side_effect=ImportError("unavailable"),
            ),
            self.assertRaisesRegex(Blocked, "maxflow unavailable"),
        ):
            preflight("S8", parts, cfg, {"device": "cpu"}, None)
        e.gt = None
        preflight("S0", parts, cfg, {"device": "cpu"}, None)
        with self.assertRaisesRegex(Blocked, "validation"):
            preflight("S8", parts, cfg, {"device": "cpu"}, None)
