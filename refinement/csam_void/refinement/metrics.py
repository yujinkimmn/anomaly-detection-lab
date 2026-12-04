"""Native-grid evaluation. All operating point selection consumes validation records."""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from sklearn.metrics import average_precision_score, roc_auc_score

from .methods.classical import neighborhood

BINS = ("1", "2-4", "5-9", "10-25", "26+")
# Evaluation only: do not change connectivity used by individual methods.
EVALUATION_CONNECTIVITY = 4


def size_bin(n):
    return BINS[np.searchsorted([1, 4, 9, 25], n)]


def ratio(n, d):
    return n / d if d else None


def labels(mask):
    """Label GT/prediction objects for evaluation, not segmentation generation."""
    lab, n = ndi.label(mask, neighborhood(EVALUATION_CONNECTIVITY))
    return lab, np.bincount(lab.ravel(), minlength=n + 1)


def edges(g, p):
    valid = (g > 0) & (p > 0)
    if not valid.any():
        return {}
    pairs, count = np.unique(
        np.stack([g[valid], p[valid]], axis=1), axis=0, return_counts=True
    )
    return {tuple(pair): int(n) for pair, n in zip(pairs, count)}


def match(ng, npred, ious):
    if not ious:
        return {}
    # A private dummy column permits unmatched GTs. Cardinality dominates total IoU.
    rr, cc, costs = list(range(ng)), list(range(npred, npred + ng)), [1.0] * ng
    for (g, p), iou in ious.items():
        rr.append(g - 1)
        cc.append(p - 1)
        costs.append(-min(ng, npred) - 1 - iou)
    graph = sparse.csr_matrix((costs, (rr, cc)), shape=(ng, npred + ng))
    ri, ci = min_weight_full_bipartite_matching(graph)
    return {int(i + 1): int(j + 1) for i, j in zip(ri, ci) if j < npred}


def native_prediction(entry, pred):
    """Project a full-field working grid to native pixels for comparable metrics."""
    scale = int(entry.row.get("processing_scale", 1))
    if scale == 1:
        return pred
    h, w = entry.row["native_shape"]
    def project(arr):
        if arr.shape != (h * scale, w * scale):
            raise ValueError("prediction grid does not match native geometry")
        return arr.reshape(h, scale, w, scale).max(axis=(1, 3))
    return replace(pred, score=project(pred.score), mask=project(pred.mask),
                   roi=project(pred.roi) if pred.roi is not None else None)


def native_gt(entry, gt):
    scale = int(entry.row.get("processing_scale", 1))
    return gt[::scale, ::scale] if gt is not None else None


def basic(entry, pred, detail=True):
    pred = native_prediction(entry, pred)
    mask, gt = pred.mask, native_gt(entry, entry.gt)
    r = {
        "sample_id": entry.sample.id,
        "label": entry.label,
        "gt_raw": entry.row["gt_raw"],
        "pixel_gt_status": entry.row["pixel_gt_status"],
        "image_pred": int(mask.any()),
        "equipment": entry.row.get("equipment", ""),
        "rootlot": entry.row["rootlot"],
        "capture_resolution_um": entry.row["capture_resolution_um"],
        "ad_image_prediction": entry.row.get("ad_image_prediction"),
        "diagnostics": pred.diagnostics,
    }
    r["predicted_area"] = int(mask.sum())
    if entry.partial is not None:
        truth, valid = (native_gt(entry, item) for item in entry.partial)
        r.update(
            partial_tp=int((truth & valid & mask).sum()),
            partial_fp=int((~truth & valid & mask).sum()),
            partial_fn=int((truth & valid & ~mask).sum()),
            partial_known_pixels=int(valid.sum()),
        )
    if gt is None:
        return r, []
    gl, ga = labels(gt)
    pl, pa = labels(mask)
    ng, npred = len(ga) - 1, len(pa) - 1
    intersections = edges(gl, pl)
    ious = {key: n / (ga[key[0]] + pa[key[1]] - n) for key, n in intersections.items()}
    pairs = match(ng, npred, ious)
    tp = np.count_nonzero(mask & gt)
    fp, fn = int(mask.sum() - tp), int(gt.sum() - tp)
    tiny = [j for j in range(1, ng + 1) if ga[j] <= 4]
    r.update(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=gt.size - tp - fp - fn,
        voids=ng,
        matched=len(pairs),
        unmatched=npred - len(pairs),
        tiny=len(tiny),
        tiny_hit=sum(j in pairs for j in tiny),
    )
    if not detail:
        return r, []
    tol = dict(ious)
    for g, p in [
        (gl[1:], pl[:-1]),
        (gl[:-1], pl[1:]),
        (gl[:, 1:], pl[:, :-1]),
        (gl[:, :-1], pl[:, 1:]),
    ]:
        for pair in edges(g, p):
            tol.setdefault(pair, 0.0)
    r.update(
        tolerant=len(match(ng, npred, tol)),
        area_error=fp - fn,
        matches_iou10=len(
            match(ng, npred, {k: v for k, v in ious.items() if v >= 0.1})
        ),
        matches_iou50=len(
            match(ng, npred, {k: v for k, v in ious.items() if v >= 0.5})
        ),
        merges=sum(n > 1 for n in Counter(p for g, p in ious).values()),
        splits=sum(n > 1 for n in Counter(g for g, p in ious).values()),
    )
    if pred.roi is not None:
        if (mask & ~pred.roi).any():
            raise ValueError("hard ROI recall/coverage invariant violated")
        r.update(
            roi_gt=int((gt & pred.roi).sum()),
            roi_component_hits=len(set(gl[pred.roi]) - {0}),
            roi_area=int(pred.roi.sum()),
            image_area=gt.size,
        )
    comps = []
    gc = ndi.center_of_mass(gt, gl, np.arange(1, ng + 1)) if ng else []
    pc = ndi.center_of_mass(mask, pl, np.arange(1, npred + 1)) if npred else []
    covered = (
        np.bincount(gl[pred.roi].ravel(), minlength=ng + 1)
        if pred.roi is not None
        else None
    )
    for g in range(1, ng + 1):
        p = pairs.get(g)
        comps.append(
            {
                "sample_id": r["sample_id"],
                "gt_id": g,
                "pred_id": p,
                "size": size_bin(ga[g]),
                "outcome": "TP" if p else "FN",
                "gt_area": int(ga[g]),
                "roi_gt": int(covered[g]) if covered is not None else None,
                "iou": ious[g, p] if p else None,
                "area_error": int(pa[p] - ga[g]) if p else None,
                "centroid_px": float(np.linalg.norm(np.subtract(gc[g - 1], pc[p - 1])))
                if p
                else None,
            }
        )
    used = set(pairs.values())
    comps.extend(
        {
            "sample_id": r["sample_id"],
            "gt_id": None,
            "pred_id": p,
            "size": size_bin(pa[p]),
            "outcome": "FP",
        }
        for p in range(1, npred + 1)
        if p not in used
    )
    return r, comps


def aggregate(rows):
    pix = [r for r in rows if "tp" in r]
    image = [
        r for r in rows if r["label"] in (0, 1) and r["pixel_gt_status"] != "conflict"
    ]

    def total(key):
        return sum(r.get(key, 0) for r in pix)

    def imrate(label, key):
        vals = [
            int(r[key])
            for r in image
            if r["label"] == label and r.get(key) not in (None, "")
        ]
        return ratio(sum(vals), len(vals))

    t, f, n = [total(k) for k in ("tp", "fp", "fn")]
    v, m, u = [total(k) for k in ("voids", "matched", "unmatched")]
    valid = bool(v)

    def pixel_ratio(a, b):
        return ratio(a, b) if valid else None

    pos = [r for r in pix if r["voids"]]
    norm = [r for r in pix if not r["voids"]]
    roi = [r for r in pix if "roi_area" in r]
    pn = sum(r["tp"] + r["fn"] for r in roi)
    roi_normal = [r for r in roi if r["label"] == 0]
    fpn = [r for r in rows if r["gt_raw"].casefold() == "fpn"]
    return {
        "fpn_count": len(fpn),
        "fpn_alarm_rate": ratio(sum(r["image_pred"] for r in fpn), len(fpn)),
        "fpn_mean_predicted_area": ratio(
            sum(r["predicted_area"] for r in fpn), len(fpn)
        ),
        "partial_label_subset": {
            k: sum(r.get(k, 0) for r in rows)
            for k in ("partial_tp", "partial_fp", "partial_fn", "partial_known_pixels")
        },
        "n_image": len(image),
        "n_pixel": len(pix),
        "image_positive": sum(r["label"] == 1 for r in image),
        "image_negative": sum(r["label"] == 0 for r in image),
        "gt_counts": dict(Counter(r["gt_raw"] for r in rows)),
        "annotation_coverage": ratio(len(pos), sum(r["label"] == 1 for r in rows)),
        "exclusions": dict(
            Counter(r["pixel_gt_status"] for r in rows if "tp" not in r)
        ),
        "image_recall": imrate(1, "image_pred"),
        "image_fpr": imrate(0, "image_pred"),
        "ad_image_recall": imrate(1, "ad_image_prediction"),
        "ad_image_fpr": imrate(0, "ad_image_prediction"),
        "tp": t,
        "fp_pixels": f,
        "fn": n,
        "tn": total("tn"),
        "gt_components": v,
        "matched": m,
        "fp_components": u,
        "void_recall": pixel_ratio(m, v),
        "void_precision": pixel_ratio(m, m + u),
        "void_f1": pixel_ratio(2 * m, v + m + u),
        "fp_per_image": pixel_ratio(u, len(pix)),
        "normal_fp_per_image": ratio(sum(r["unmatched"] for r in norm), len(norm)),
        "defect_fp_per_image": ratio(sum(r["unmatched"] for r in pos), len(pos)),
        "tiny_recall": ratio(total("tiny_hit"), total("tiny")),
        "tiny_count": total("tiny"),
        "dice": pixel_ratio(2 * t, 2 * t + f + n),
        "iou": pixel_ratio(t, t + f + n),
        "precision": pixel_ratio(t, t + f),
        "recall": pixel_ratio(t, t + n),
        "background_fpr": pixel_ratio(f, total("tn") + f),
        "defect_macro_dice": ratio(
            sum(2 * r["tp"] / (2 * r["tp"] + r["fp"] + r["fn"]) for r in pos), len(pos)
        ),
        "tolerant_recall": ratio(total("tolerant"), v),
        "iou10_recall": ratio(total("matches_iou10"), v),
        "iou50_recall": ratio(total("matches_iou50"), v),
        "iou10_precision": pixel_ratio(total("matches_iou10"), m + u),
        "iou50_precision": pixel_ratio(total("matches_iou50"), m + u),
        "iou10_f1": pixel_ratio(2 * total("matches_iou10"), v + m + u),
        "iou50_f1": pixel_ratio(2 * total("matches_iou50"), v + m + u),
        "roi_coverage": ratio(sum(r["roi_gt"] for r in roi), pn),
        "roi_component_coverage": ratio(
            sum(r["roi_component_hits"] for r in roi), sum(r["voids"] for r in roi)
        ),
        "roi_area_fraction": ratio(
            sum(r["roi_area"] for r in roi), sum(r["image_area"] for r in roi)
        ),
        "normal_roi_fraction": ratio(
            sum(r["roi_area"] for r in roi_normal),
            sum(r["image_area"] for r in roi_normal),
        ),
        "area_mae": pixel_ratio(
            sum(abs(r.get("area_error", 0)) for r in pix), len(pix)
        ),
        "area_bias": pixel_ratio(total("area_error"), len(pix)),
    }


def ranks(entries, predictions, binary):
    scores, targets, pro_weights = [], [], []
    for e, p in zip(entries, predictions):
        if e.gt is None:
            continue
        gt = native_gt(e, e.gt)
        gl, sizes = labels(gt)
        inv = 1 / np.maximum(1, sizes).astype(float)
        inv[0] = 0
        scores.append(native_prediction(e, p).score.ravel())
        targets.append(gt.ravel())
        pro_weights.append(inv[gl.ravel()])
    result = {
        "pixel_ap": None,
        "pixel_auroc": None,
        "aupro": None,
        "score_kind": "binary" if binary else "continuous",
    }
    if not targets or binary:
        return result
    y, s, w = map(np.concatenate, (targets, scores, pro_weights))
    if not y.any() or y.all():
        return result
    result.update(
        pixel_ap=float(average_precision_score(y, s)),
        pixel_auroc=float(roc_auc_score(y, s)),
    )
    order = np.argsort(-s, kind="stable")
    ends = np.r_[s[order][1:] != s[order][:-1], True]
    x = np.r_[0, np.cumsum(~y[order])[ends] / (~y).sum()]
    pro = np.r_[0, np.cumsum(w[order])[ends] / w.sum()]
    # Include vertical jumps in order and interpolate only the final partial interval.
    k = np.searchsorted(x, 0.3, side="right")
    result["aupro"] = float(
        np.trapezoid(np.r_[pro[:k], np.interp(0.3, x, pro)], np.r_[x[:k], 0.3]) / 0.3
    )
    return result


def size_metrics(comps):
    sizes = {}
    for size in BINS:
        subset = [c for c in comps if c["size"] == size]
        tp = [c for c in subset if c["outcome"] == "TP"]
        fn = sum(c["outcome"] == "FN" for c in subset)
        sizes[size] = {
            "gt": len(tp) + fn,
            "tp": len(tp),
            "fn": fn,
            "fp": sum(c["outcome"] == "FP" for c in subset),
            "recall": ratio(len(tp), len(tp) + fn),
            "roi_coverage": ratio(
                sum(c["roi_gt"] for c in subset if c.get("roi_gt") is not None),
                sum(c["gt_area"] for c in subset if c.get("roi_gt") is not None),
            ),
            "matched_iou": ratio(sum(c["iou"] for c in tp), len(tp)),
            "area_mae": ratio(sum(abs(c["area_error"]) for c in tp), len(tp)),
        }
    return sizes


def detail_metrics(entries, preds, binary, bootstrap, seed):
    rows, comps = [], []
    for e, pred in zip(entries, preds):
        row, parts = basic(e, pred)
        rows.append(row)
        comps.extend(parts)
    summary = aggregate(rows)
    summary.update(ranks(entries, preds, binary))
    summary["sizes"] = size_metrics(comps)
    hits = [c for c in comps if c["outcome"] == "TP"]
    dists = [c["centroid_px"] for c in hits]
    summary.update(
        matched_area_mae=ratio(sum(abs(c["area_error"]) for c in hits), len(hits)),
        matched_area_bias=ratio(sum(c["area_error"] for c in hits), len(hits)),
        centroid_mean=ratio(sum(dists), len(hits)),
        centroid_median=float(np.median(dists)) if hits else None,
        centroid_p95=float(np.percentile(dists, 95)) if hits else None,
        merges=sum(r.get("merges", 0) for r in rows),
        splits=sum(r.get("splits", 0) for r in rows),
    )
    for key in ("equipment", "rootlot", "capture_resolution_um"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        summary[key] = {k: aggregate(group) for k, group in groups.items()}
    valid = [
        (v["void_recall"], k)
        for k, v in summary["equipment"].items()
        if k and v["void_recall"] is not None
    ]
    summary["worst_equipment"] = min(valid)[1] if valid else None
    summary["worst_equipment_n"] = (
        summary["equipment"][min(valid)[1]]["n_image"] if valid else 0
    )
    lots = list(summary["rootlot"].values())
    summary["rootlot_recall_ci95"] = None
    if len(lots) >= 2 and bootstrap:
        rng = np.random.default_rng(seed)
        draws = rng.integers(len(lots), size=(bootstrap, len(lots)))
        denom = np.array([r["gt_components"] for r in lots])[draws].sum(1)
        numer = np.array([r["matched"] for r in lots])[draws].sum(1)
        if (denom > 0).any():
            summary["rootlot_recall_ci95"] = np.percentile(
                numer[denom > 0] / denom[denom > 0], [2.5, 97.5]
            ).tolist()
    for group, metrics in summary["equipment"].items():
        members = [
            (e, p)
            for e, p in zip(entries, preds)
            if e.row.get("equipment", "") == group
        ]
        es, ps = zip(*members)
        metrics.update(ranks(es, ps, binary))
        ids = {e.sample.id for e in es}
        metrics["sizes"] = size_metrics([c for c in comps if c["sample_id"] in ids])
    return summary, rows, comps
