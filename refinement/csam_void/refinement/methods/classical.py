"""S0–S9 deterministic refinement on the native image grid."""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import cg
from skimage.morphology import disk

from ..features import contrast, multiscale
from ..io_utils import Blocked


@dataclass
class Prediction:
    score: np.ndarray
    mask: np.ndarray
    roi: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)


def neighborhood(connectivity):
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    return ndi.generate_binary_structure(2, 1 if connectivity == 4 else 2)


def hysteresis(score, domain, low, high, connectivity=8):
    if high < low:
        raise ValueError("hysteresis high must be >= low")
    return ndi.binary_propagation(
        domain & (score >= high),
        structure=neighborhood(connectivity),
        mask=domain & (score >= low),
    )


def roi(s, ctx, radius=0):
    mask = s.pred_mask
    if mask is None:
        if ctx.get("proxy_threshold") is None or s.normalized_map is None:
            raise Blocked("AD mask/calibration or validation-fit proxy required")
        mask = s.normalized_map >= ctx["proxy_threshold"]
    return ndi.binary_dilation(mask, structure=disk(radius)) if radius else mask


def guided(guide, values, radius, eps):
    def mean(arr):
        return ndi.uniform_filter(arr, size=radius * 2 + 1, mode="reflect")

    i, a = mean(guide), mean(values)
    coef = (mean(guide * values) - i * a) / (
        np.maximum(0, mean(guide**2) - i * i) + eps
    )
    return (mean(coef) * guide + mean(a - coef * i)).clip(0, 1)


def walk(image, fg, bg, beta, connectivity):
    if not fg.any() or not bg.any():
        return fg.astype(
            np.float32
        ), "no foreground seed" if not fg.any() else "foreground seeds only"
    idx = np.arange(image.size).reshape(image.shape)
    edges = [(idx[:-1], idx[1:]), (idx[:, :-1], idx[:, 1:])]
    if connectivity == 8:
        edges += [(idx[:-1, :-1], idx[1:, 1:]), (idx[1:, :-1], idx[:-1, 1:])]
    left, right = [np.concatenate([edge[i].ravel() for edge in edges]) for i in (0, 1)]
    d = image.ravel()[left] - image.ravel()[right]
    weights = np.maximum(1e-7, np.exp(-beta * d.astype(float) ** 2))
    adj = sparse.coo_matrix(
        (weights, (left, right)), shape=(image.size, image.size)
    ).tocsr()
    lap = sparse.csgraph.laplacian(adj + adj.T).tocsr()
    unknown = ~(fg | bg).ravel()
    out = fg.ravel().astype(float)
    if unknown.any():
        mat = lap[unknown][:, unknown]
        rhs = -(lap[unknown] @ out)
        prob, status = cg(
            mat, rhs, M=sparse.diags(1 / mat.diagonal()), rtol=1e-6, atol=1e-10
        )
        if status:
            raise RuntimeError(f"random walker did not converge: {status}")
        out[unknown] = prob
    return out.reshape(image.shape).clip(0, 1).astype(np.float32), "dirichlet"


def cut(image, prob, strength, beta):
    import maxflow

    prob = prob.clip(1e-6, 1 - 1e-6)
    graph = maxflow.Graph[float]()
    nodes = graph.add_grid_nodes(image.shape)
    graph.add_grid_tedges(nodes, -np.log1p(-prob), -np.log(prob))
    for axis, offset in [(0, (2, 1)), (1, (1, 2))]:
        diff = image - np.roll(image, -1, axis=axis)
        structure = np.zeros((3, 3))
        structure[offset] = 1
        graph.add_grid_edges(
            nodes,
            weights=strength * np.exp(-beta * diff**2),
            structure=structure,
            symmetric=True,
        )
    graph.maxflow()
    return ~graph.get_grid_segments(nodes)


def fusion(s, ctx, weights):
    if min(weights) < 0 or len(weights) != 4 or not np.isclose(sum(weights), 1):
        raise ValueError("fusion requires four nonnegative weights summing to one")
    z = np.maximum(contrast(s), 0)
    planes = [
        s.normalized_map,
        z / (1 + z),
        multiscale(s, "top", [1, 3, 5], ctx),
        multiscale(s, "log", [0.8, 2], ctx),
    ]
    return sum(w * p for w, p in zip(weights, planes)).astype(np.float32)


class Classical:
    def __init__(self, method, params):
        self.method, self.p = method, params

    def fit(self, train, val, config, context):
        return None

    def predict(self, s, ctx):
        m, p = self.method, self.p
        a, i = s.normalized_map, s.image
        if m == "S0":
            mask = roi(s, ctx)
            return Prediction(mask.astype(np.float32), mask, mask)
        if m in ("S1", "S2", "S3", "S4", "S5"):
            domain = roi(s, ctx, p.get("radius", 0))
            if m == "S3":
                score = np.maximum.reduce(
                    [contrast(s, w, p["floor"]) for w in p["windows"]]
                )
            elif m == "S4":
                score = multiscale(s, "top", p["radii"], ctx)
            elif m == "S5":
                score = multiscale(s, "log", p["sigmas"], ctx)
                seeds = (
                    domain
                    & (score >= p["seed_threshold"])
                    & (score == ndi.maximum_filter(score, 3))
                )
                growth = domain & (contrast(s) >= p["growth"])
                mask = ndi.binary_propagation(
                    seeds, mask=growth | seeds, structure=neighborhood(8)
                )
                return Prediction(score, mask, domain)
            else:
                score = i
            mask = hysteresis(
                score, domain, p["low"], p["high"], p.get("connectivity", 8)
            )
            return Prediction(score, mask, domain)
        domain, diag = None, {}
        if m == "S6":
            score = guided(i, a, p["radius"], p["eps"])
        elif m == "S7":
            z = contrast(s)
            fg = (a >= p["high"]) & (z >= p["contrast"])
            bg = ((a <= p["low"]) | (z <= 0)) & ~fg
            score, diag["seeds"] = walk(i, fg, bg, p["beta"], p["connectivity"])
            if not fg.any() or not bg.any():
                return Prediction(score, fg.copy(), diagnostics=diag)
        elif m == "S8":
            score = fusion(s, ctx, [0.4, 0.3, 0.2, 0.1])
            prior = p["prior"]
            score = score * (1 - prior) / (score * (1 - prior) + (1 - score) * prior)
            return Prediction(score, cut(i, score, p["strength"], p["beta"]))
        elif m == "S9":
            score = fusion(s, ctx, p["weights"])
            if p["domain"] != "soft":
                domain = roi(s, ctx, 2 if p["domain"] == "expanded" else 0)
        else:
            raise ValueError(m)
        mask = score >= p.get("threshold", 0.5)
        return Prediction(
            score, mask if domain is None else mask & domain, domain, diag
        )
