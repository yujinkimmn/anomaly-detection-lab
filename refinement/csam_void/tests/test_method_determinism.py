"""PyTorch deterministic settings must not leak across refinement methods."""
import sys
import unittest
from unittest.mock import patch

from refinement.runner import method_determinism


class FakeTorch:
    def __init__(self, enabled=False, warn=False):
        self.enabled, self.warn = enabled, warn

    def are_deterministic_algorithms_enabled(self):
        return self.enabled

    def is_deterministic_algorithms_warn_only_enabled(self):
        return self.warn

    def use_deterministic_algorithms(self, enabled, *, warn_only=False):
        self.enabled, self.warn = enabled, warn_only


class MethodDeterminismTests(unittest.TestCase):
    def test_cnn_then_sam_does_not_leak(self):
        torch = FakeTorch()
        cfg = {"sam": {"deterministic_policy": "warn_only"}}
        with patch.dict(sys.modules, {"torch": torch}):
            with method_determinism("S13", cfg):
                self.assertEqual((torch.enabled, torch.warn), (True, False))
            self.assertEqual((torch.enabled, torch.warn), (False, False))
            with method_determinism("S15", cfg):
                self.assertEqual((torch.enabled, torch.warn), (True, True))
            self.assertEqual((torch.enabled, torch.warn), (False, False))

    def test_strict_and_exception_restore_caller_settings(self):
        torch = FakeTorch(True, True)
        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "mock failure"):
                with method_determinism("S15", {"sam": {"deterministic_policy": "strict"}}):
                    self.assertEqual((torch.enabled, torch.warn), (True, False))
                    raise RuntimeError("mock failure")
            self.assertEqual((torch.enabled, torch.warn), (True, True))

    def test_non_torch_method_does_not_import_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            with method_determinism("S0", {}):
                pass

    def test_invalid_policy_rejected(self):
        with patch.dict(sys.modules, {"torch": FakeTorch()}):
            with self.assertRaisesRegex(ValueError, "deterministic_policy"):
                with method_determinism("S15", {"sam": {"deterministic_policy": "invalid"}}):
                    pass


if __name__ == "__main__":
    unittest.main()
