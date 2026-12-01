"""Validation-only search. A trial describes one complete mask rule, including structural choices."""

from itertools import product

import numpy as np

from .metrics import aggregate, basic
from .registry import LEARNED


def structures(method, cfg):
    grid = cfg["search"]["grids"][method]
    options = [dict(zip(grid, values)) for values in product(*grid.values())]
    options = [p for p in options if p.get("high", 1) >= p.get("low", 0)]
    limit = cfg["training"]["trials"] if method in LEARNED else cfg["search"]["budget"]
    if len(options) > limit:
        # Always evaluate the declared initial point, then sample without replacement.
        rng = np.random.default_rng(cfg["seed"])
        options = [options[0]] + [
            options[i]
            for i in sorted(
                rng.choice(np.arange(1, len(options)), limit - 1, replace=False)
            )
        ]
    return options


def thresholds(scores, cfg):
    quantiles = cfg["search"]["quantiles"]
    values = np.concatenate([a.ravel()[:: max(1, a.size // 8192)] for a in scores])
    return sorted(
        {
            float(min(0, values.min())),
            float(np.nextafter(np.float32(max(1, values.max())), np.float32(np.inf))),
            *cfg["search"]["thresholds"],
            *np.percentile(values, quantiles).tolist(),
        }
    )


def objective(entries, predictions):
    metric = aggregate([basic(e, p, False)[0] for e, p in zip(entries, predictions)])
    return {
        k: metric[k]
        for k in ("tiny_recall", "tiny_count", "void_recall", "dice", "fp_per_image")
    }


def operating(trials, cfg):
    valid = [t for t in trials if t.get("void_recall") is not None]
    if not valid:
        raise ValueError("no evaluable validation candidates")

    def priority(t):
        return (
            t["tiny_recall"] if t["tiny_count"] else t["void_recall"],
            t["void_recall"],
            t["dice"],
            -t["fp_per_image"],
        )

    result = {}
    search = cfg["search"]
    for budget in sorted({*search["fp_budgets"], search["primary_fp"]}):
        accepted = [t for t in valid if t["fp_per_image"] <= budget]
        closest = min(t["fp_per_image"] for t in valid)
        choice = max(
            accepted or [t for t in valid if t["fp_per_image"] == closest], key=priority
        )
        result[f"fp@{budget:g}"] = {
            "trial": choice["trial"],
            "feasible": bool(accepted),
            "fp_budget": budget,
        }
    result["dice_best"] = {
        "trial": max(valid, key=lambda t: (t["dice"], priority(t)))["trial"],
        "feasible": True,
    }
    target = search["tiny_target"]
    with_tiny = [t for t in valid if t["tiny_recall"] is not None]
    accepted = [t for t in with_tiny if t["tiny_recall"] >= target]
    choice = (
        min(accepted, key=lambda t: (t["fp_per_image"], -t["void_recall"], -t["dice"]))
        if accepted
        else max(valid, key=priority)
    )
    result["tiny_target"] = {
        "trial": choice["trial"],
        "feasible": bool(accepted),
        "tiny_target": target,
    }
    return result
