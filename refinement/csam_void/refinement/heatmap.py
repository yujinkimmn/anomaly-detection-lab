"""Decode pure LUT images in their encoded coordinates, before interpolation."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


class DecodeError(ValueError):
    def __init__(self, message, stats):
        super().__init__(message)
        self.stats = stats


def palette(name, order="RGB"):
    if name == "opencv_jet":
        lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_JET)[
            :, 0, ::-1
        ]
    elif name == "matplotlib_jet":
        from matplotlib import colormaps

        lut = colormaps["jet"](np.linspace(0, 1, 256), bytes=True)[:, :3]
    else:
        lut = np.load(Path(name), allow_pickle=False)
    if lut.ndim != 2 or lut.shape[1] != 3 or len(lut) < 2 or lut.dtype != np.uint8:
        raise ValueError("custom LUT requires an N x 3 uint8 NPY")
    if order not in ("RGB", "BGR"):
        raise ValueError("color_order must be RGB or BGR")
    return lut if order == "RGB" else lut[:, ::-1]


def decode(rgb, config):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("heatmap requires pure RGB uint8 PNG")
    colors, inverse, counts = np.unique(
        rgb.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True
    )
    names = config.get("colormap", "opencv_jet")
    winners, stats = [], {}
    for name in [names] if isinstance(names, str) else names:
        lut = palette(name, config.get("color_order", "RGB"))
        dist, idx = cKDTree(lut).query(colors, k=3)
        d = dist[:, 0]
        tied = np.isclose(d, dist[:, 1])
        # Only resolve a non-exact tie between two adjacent LUT indices.
        adjacent = (
            tied
            & (d > 0)
            & (d <= config.get("tolerance", 0))
            & ~np.isclose(d, dist[:, 2])
            & (np.abs(idx[:, 0] - idx[:, 1]) == 1)
        )
        resolved = adjacent & bool(config.get("allow_adjacent_ties", False))
        score_indices = idx[:, 0].astype(np.float64)
        score_indices[resolved] = (idx[resolved, 0] + idx[resolved, 1]) / 2.0
        ordered = np.argsort(d)
        cumulative = counts[ordered].cumsum() / counts.sum()
        stats[name] = {
            "exact": float(np.average(d == 0, weights=counts)),
            "ambiguous": float(np.average(tied, weights=counts)),
            "resolved_adjacent": float(np.average(resolved, weights=counts)),
            "unresolved_ambiguous": float(np.average(tied & ~resolved, weights=counts)),
            "outside": float(
                np.average(d > config.get("tolerance", 0), weights=counts)
            ),
            "mean": float(np.average(d, weights=counts)),
            "p95": float(d[ordered[np.searchsorted(cumulative, 0.95)]]),
            "max": float(d.max()),
        }
        winners.append(
            ((stats[name]["outside"], stats[name]["mean"]), name, score_indices, len(lut))
        )
    winners.sort(key=lambda x: x[0])
    best, name, indices, size = winners[0]
    if len(winners) > 1 and np.allclose(best, winners[1][0]):
        raise DecodeError("ambiguous LUT candidates", stats)
    if (
        stats[name]["outside"] > config.get("max_outside_fraction", 0)
        or stats[name]["unresolved_ambiguous"] > 0
    ):
        raise DecodeError(
            "invalid/ambiguous heatmap colors; inspect LUT, overlay or legend", stats
        )
    return (
        (indices[inverse].reshape(rgb.shape[:2]) / (size - 1)).astype("float32"),
        name,
        stats,
    )
