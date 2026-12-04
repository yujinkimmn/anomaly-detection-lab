import unittest
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi

from refinement.metrics import EVALUATION_CONNECTIVITY, labels, basic, aggregate
from refinement.methods.classical import Prediction, neighborhood


class EvaluationConnectivityTests(unittest.TestCase):
    def test_diagonal_separated_and_edge_connected(self):
        mask = np.array([[1, 0], [0, 1]], dtype=bool)
        self.assertEqual(EVALUATION_CONNECTIVITY, 4)
        self.assertEqual(labels(mask)[1][1:].tolist(), [1, 1])
        self.assertEqual(ndi.label(mask, neighborhood(8))[1], 1)
        self.assertEqual(ndi.label(mask, neighborhood(4))[1], 2)
        edge = np.array([[1, 1], [0, 0]], dtype=bool)
        self.assertEqual(labels(edge)[1][1:].tolist(), [2])

    def test_object_count_and_recall_without_changing_prediction(self):
        gt = np.array([[1, 0], [0, 1]], dtype=bool)
        mask = np.array([[1, 0], [0, 0]], dtype=bool)
        row = dict(gt_raw="abnormal", pixel_gt_status="annotated",
                   rootlot="TEST", capture_resolution_um=100)
        entry = SimpleNamespace(sample=SimpleNamespace(id="test"), row=row,
                                gt=gt, label=1, partial=None)
        pred = Prediction(mask.astype(np.float32), mask.copy())
        result, components = basic(entry, pred)
        self.assertEqual(result["voids"], 2)
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["tiny"], 2)
        self.assertEqual(result["tiny_hit"], 1)
        self.assertEqual(aggregate([result])["void_recall"], 0.5)
        self.assertEqual(aggregate([result])["tiny_recall"], 0.5)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fn"], 1)
        np.testing.assert_array_equal(pred.mask, mask)
        self.assertEqual(sorted(c["outcome"] for c in components), ["FN", "TP"])


if __name__ == "__main__":
    unittest.main()
