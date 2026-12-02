import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from refinement.io_utils import Blocked, sha
from refinement.sam_weights import BASE_URL, OFFICIAL_WEIGHTS, resolve_sam_checkpoint


class SAMWeightsTests(unittest.TestCase):
    def test_download_then_reuse_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            def download(url, dst, **kwargs):
                self.assertEqual(url, BASE_URL + OFFICIAL_WEIGHTS["vit_b"])
                Path(dst).write_bytes(b"test weights")

            hub = SimpleNamespace(get_dir=lambda: tmp, download_url_to_file=Mock(side_effect=download))
            with patch.dict(sys.modules, {"torch": SimpleNamespace(hub=hub)}):
                cfg = {"model_type": "vit_b", "pretrained": True}
                resolve_sam_checkpoint(cfg)
                expected = Path(tmp) / "checkpoints" / OFFICIAL_WEIGHTS["vit_b"]
                self.assertEqual(Path(cfg["checkpoint"]), expected.resolve())
                self.assertEqual(expected.read_bytes(), b"test weights")
                second = {"model_type": "vit_b", "pretrained": True}
                resolve_sam_checkpoint(second)
                self.assertEqual(second["checkpoint"], cfg["checkpoint"])
                hub.download_url_to_file.assert_called_once()

    def test_explicit_path_precedence_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.pth"
            path.write_bytes(b"local")
            cfg = {"model_type": "vit_b", "pretrained": True, "checkpoint": str(path), "sha256": sha(path)}
            resolve_sam_checkpoint(cfg)
            cfg["sha256"] = "0" * 64
            with self.assertRaisesRegex(Blocked, "checksum"):
                resolve_sam_checkpoint(cfg)
            cfg["checkpoint"] = str(path.with_name("missing.pth"))
            with self.assertRaisesRegex(Blocked, "missing"):
                resolve_sam_checkpoint(cfg)

    def test_offline_disabled_and_network_failure(self):
        with self.assertRaisesRegex(Blocked, "checkpoint missing"):
            resolve_sam_checkpoint({"model_type": "vit_b", "pretrained": False})
        with tempfile.TemporaryDirectory() as tmp:
            def fail(url, dst, **kwargs):
                Path(dst).write_bytes(b"partial")
                raise OSError("network offline")
            hub = SimpleNamespace(get_dir=lambda: tmp, download_url_to_file=Mock(side_effect=fail))
            with patch.dict(sys.modules, {"torch": SimpleNamespace(hub=hub)}):
                cfg = {"model_type": "vit_b", "pretrained": True}
                with self.assertRaisesRegex(Blocked, "network offline"):
                    resolve_sam_checkpoint(cfg)
                self.assertNotIn("checkpoint", cfg)
                self.assertFalse((Path(tmp) / "checkpoints" / OFFICIAL_WEIGHTS["vit_b"]).exists())

    def test_bad_cached_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoints" / OFFICIAL_WEIGHTS["vit_h"]
            path.parent.mkdir()
            path.write_bytes(b"wrong")
            hub = SimpleNamespace(get_dir=lambda: tmp, download_url_to_file=Mock())
            with patch.dict(sys.modules, {"torch": SimpleNamespace(hub=hub)}):
                with self.assertRaisesRegex(Blocked, "checksum"):
                    resolve_sam_checkpoint({"model_type": "vit_h", "pretrained": True, "sha256": "0" * 64})
                hub.download_url_to_file.assert_not_called()
