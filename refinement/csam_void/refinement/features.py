"""Native-grid image features. Caches belong to one immutable input in one calibrated fold."""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk


def cached(s, key, compute):
    if key not in s.cache:
        s.cache[key] = compute()
    return s.cache[key]


def contrast(s, window=5, floor=0.01):
    def compute():
        if window % 2 != 1 or window < 1 or floor <= 0:
            raise ValueError("expected odd positive window and positive MAD floor")
        pad = window // 2
        padded = np.pad(s.image, pad, mode="symmetric")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (window, window))
        out = np.empty_like(s.image)
        # Bound temporary memory for dense native grids.
        chunk = max(1, 1_000_000 // (window**2 * s.image.shape[1]))
        for y in range(0, len(out), chunk):
            tile = windows[y : y + chunk]
            med = np.median(tile, axis=(-2, -1))
            mad = np.median(abs(tile - med[..., None, None]), axis=(-2, -1))
            out[y : y + chunk] = (s.image[y : y + chunk] - med) / (1.4826 * mad + floor)
        return out

    return cached(s, ("contrast", window, floor), compute)


def response(s, kind, scale):
    def compute():
        if kind == "top":
            return ndi.white_tophat(s.image, footprint=disk(scale), mode="reflect")
        return np.maximum(
            0, -(scale**2) * ndi.gaussian_laplace(s.image, scale, mode="reflect")
        )

    return cached(s, (kind, scale), compute)


def fit_scales(samples, cfg):
    scales = {}
    grids = cfg["search"]["grids"]
    for kind, key, method, default in [
        ("top", "radii", "S4", [1, 2, 3, 5]),
        ("log", "sigmas", "S5", [0.5, 0.8, 1.2, 2, 3.5]),
    ]:
        vals = set(default)
        for candidate in grids[method][key]:
            vals.update(candidate)
        for v in vals:
            values = [
                response(s, kind, v).ravel()[:: max(1, s.image.size // 8192)]
                for s in samples
            ]
            if values:
                scales[f"{kind}:{v:g}"] = max(
                    0.0001, float(np.percentile(np.concatenate(values), 99))
                )
    return scales


def multiscale(s, kind, values, ctx):
    return cached(
        s,
        ("multi", kind, tuple(values)),
        lambda: np.maximum.reduce(
            [
                np.clip(response(s, kind, v) / ctx["scales"][f"{kind}:{v:g}"], 0, 1)
                for v in values
            ]
        ),
    )


def channels(s, ctx, method):
    return cached(s, ("channels", method), lambda: _channels(s, ctx, method))


def _channels(s, ctx, method):
    planes = [s.image]
    if method != "S11":
        planes.append(s.normalized_map)
    if method in ("S10", "S13"):
        z = contrast(s)
        planes += [
            z.clip(0, 10) / 10,
            multiscale(s, "top", [1, 3, 5], ctx),
            multiscale(s, "log", [0.8, 2], ctx),
        ]
        if method == "S10":
            avg = ndi.uniform_filter(s.image, 5)
            planes += [
                avg,
                np.sqrt(np.maximum(0, ndi.uniform_filter(s.image**2, 5) - avg**2)),
                np.maximum(s.image - ndi.median_filter(s.image, 5), 0),
            ]
    return np.stack(planes).astype(np.float32)
