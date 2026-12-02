"""Read-only dataset discovery, ground truth policy, alignment and grouped folds."""

import csv
import glob
import hashlib
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata

from .heatmap import DecodeError, decode
from .io_utils import Blocked, read_csv, read_json, sha, stable

CHIP = re.compile(r"chip_X-?\d+_Y-?\d+\.png", re.IGNORECASE)
CHIP_ID = re.compile(r"chip_X(-?\d+)_Y(-?\d+)(?:\.(?:png|npy))?", re.IGNORECASE)


def chip_id(value):
    """Join by chip basename, not a historical Windows/Linux CSV path."""
    name = re.split(r"[/\\]", str(value).strip())[-1]
    match = CHIP_ID.fullmatch(name)
    return f"chip_X{match[1]}_Y{match[2]}.png" if match else None


def template_chips(cap, template, meta):
    """Enumerate files matching a configured template, including nested/absolute paths."""
    tokens = {"stem": "__CSAM_STEM__", "chip": "__CSAM_CHIP__"}
    rendered = str(cap / template.format(**meta, **tokens))
    if not any(token in rendered for token in tokens.values()):
        raise ValueError("chip template requires {stem} or {chip}: " + template)
    pattern = glob.escape(rendered)
    regex = re.escape(rendered)
    for key, token in tokens.items():
        pattern = pattern.replace(token, "*")
        fragment = r"chip_X-?\d+_Y-?\d+"
        if key == "chip":
            fragment += r"\.png"
        regex = regex.replace(token, "(" + fragment + ")")
    files = {}
    # A template can contain the same ID more than once; verify agreement.
    for name in sorted(glob.glob(pattern)):
        match = re.fullmatch(regex, name, re.IGNORECASE)
        if not match or not Path(name).is_file():
            continue
        ids = {chip_id(value) for value in match.groups()}
        if len(ids) != 1 or None in ids:
            raise ValueError("inconsistent chip IDs in template path: " + name)
        chip = ids.pop()
        if chip in files:
            raise ValueError("duplicate chip in template: " + chip)
        files[chip] = Path(name)
    return files


SPLITS = ("train", "val", "test")
PATHS = (
    "image",
    "mask",
    "anomaly_map",
    "normalized_map",
    "pred_mask",
    "calibration",
    "geometry",
    "ignore_mask",
    "image_float",
)


def imread(path):
    arr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"unreadable image: {path}")
    return arr


def gray(path):
    arr = imread(path)
    if arr.ndim != 2 or arr.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"expected native grayscale uint8/16: {path}")
    return arr


def binary(path, foreground=None):
    arr = gray(path)
    valid = (
        {0, foreground} if foreground is not None else {0, 1, np.iinfo(arr.dtype).max}
    )
    if not set(np.unique(arr)) <= valid:
        raise ValueError(f"invalid binary encoding: {path}")
    return arr > 0


def align(arr, shape, geometry, mask=False):
    if not geometry:
        if arr.shape != shape:
            raise ValueError(
                f"native shape mismatch {arr.shape} vs {shape}; geometry required"
            )
        return arr
    # Padding in exported pixels; crop box in original native pixels.
    if (
        tuple(geometry["encoded_shape"]) != arr.shape
        or tuple(geometry["native_shape"]) != shape
    ):
        raise ValueError("geometry shape mismatch")
    top, bottom, left, right = geometry.get("padding", [0, 0, 0, 0])
    if (
        min(top, bottom, left, right) < 0
        or top + bottom >= arr.shape[0]
        or left + right >= arr.shape[1]
    ):
        raise ValueError("invalid geometry padding")
    y, x, h, w = geometry.get("crop_yxhw", [0, 0, *shape])
    if min(y, x) < 0 or min(h, w) < 1 or y + h > shape[0] or x + w > shape[1]:
        raise ValueError("invalid native crop box")
    crop = arr[top : arr.shape[0] - bottom, left : arr.shape[1] - right].astype(
        np.float32
    )
    result = np.zeros(shape, dtype=arr.dtype)
    result[y : y + h, x : x + w] = cv2.resize(
        crop, (w, h), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR
    )
    return result


def normalize(raw, cal):
    threshold, lo, hi = [
        float(cal[k]) for k in ("pixel_threshold", "pixel_min", "pixel_max")
    ]
    if not np.isfinite([threshold, lo, hi]).all() or hi < lo:
        raise ValueError("invalid AD calibration")
    if hi == lo:
        return np.where(raw > threshold, 1, np.where(raw < threshold, 0, 0.5)).astype(
            np.float32
        )
    return ((raw - threshold) / (hi - lo) + 0.5).clip(0, 1).astype(np.float32)


def discover(cfg, audit):
    ds = cfg["dataset"]
    image_input = ds.get("image_input", {})
    float_mode = image_input.get("kind", "png") == "float_npy"
    if cfg.get("manifest"):
        base = Path(cfg["manifest"]).parent
        rows = read_csv(cfg["manifest"])
        reviews = {}
        selected = defaultdict(set)
        if float_mode:
            for row in rows:
                if row.get("gt_csv"):
                    path = str((base / row["gt_csv"]).resolve())
                    selected[path].add((row["rootlot"], row["wafer"], chip_id(row["chip"])))
        for row in rows:
            for key in (*PATHS, "gt_csv"):
                if row.get(key):
                    row[key] = str((base / row[key]).resolve())
            if row.get("gt_csv"):
                path = row["gt_csv"]
                if path not in reviews:
                    review = read_csv(path)
                    reviews[path] = {}
                    for r in review:
                        key = (r["rootlot"], r["wafer"], chip_id(r["chip"]) if float_mode else r["chip"])
                        if float_mode and key not in selected[path]:
                            continue
                        if key in reviews[path]:
                            raise ValueError("duplicate chip in referenced review CSV")
                        reviews[path][key] = r["gt"]
                key = (row["rootlot"], row["wafer"], chip_id(row["chip"]) if float_mode else row["chip"])
                if reviews[path].get(key, "") != row["gt_raw"]:
                    raise ValueError(
                        "manifest differs from authoritative review/gt.csv"
                    )
        return rows
    if bool(ds.get("root")) == bool(ds.get("paths")):
        raise ValueError("choose exactly one of dataset.root or dataset.paths")
    roots = [Path(ds["root"])] if ds.get("root") else [Path(p) for p in ds["paths"]]
    captures = set()
    model = ds.get("ad_model", "")
    if not model or any(c in model for c in "/\\"):
        raise ValueError("ad_model must be the results_ suffix")

    def capture_candidate(p):
        if not p.is_dir() or not p.name.isdecimal():
            return False
        if any((p / d).is_dir() for d in ("target", "review")) or (p / ds["gt_csv"]).is_file():
            return True
        if float_mode:
            meta = dict(lot_dir=p.parent.parent.name, wafer=p.parent.name,
                        capture_resolution_um=p.name, ad_model=model)
            return bool(template_chips(p, image_input["template"], meta))
        return False

    for path in roots:
        if not path.is_dir():
            raise ValueError(f"dataset directory missing: {path}")
        if ds.get("root"):
            candidates = path.glob("*/*/*")
        else:
            # A capture is identified by the target/review layout and numeric resolution.
            candidates = [path, *path.glob("*"), *path.glob("*/*")]
        found = [
            p.resolve()
            for p in candidates
            if capture_candidate(p)
        ]
        if not found:
            raise ValueError(f"no lot/wafer/capture-resolution layout under {path}")
        captures.update(found)
    rows = []
    output = ds["ad_output"]
    for cap in sorted(captures):
        lot, wafer, res = cap.parent.parent.name, cap.parent.name, cap.name
        if any(
            ds.get(key) and value not in {str(x) for x in ds[key]}
            for key, value in [
                ("lots", lot),
                ("wafers", wafer),
                ("capture_resolutions", res),
            ]
        ):
            continue
        gt_path = cap / ds["gt_csv"]
        capture_meta = dict(lot_dir=lot, wafer=wafer, capture_resolution_um=res, ad_model=model)
        if float_mode:
            files = template_chips(cap, image_input["template"], capture_meta)
        else:
            files = {
                p.name: p for p in (cap / "target").glob("*")
                if p.is_file() and CHIP.fullmatch(p.name)
            }
        review = read_csv(gt_path) if gt_path.exists() else []

        def issue(reason, chip="", severity="warning", scope=cap):
            audit.append(
                {
                    "scope": str(scope),
                    "chip": chip,
                    "issue": reason,
                    "severity": severity,
                }
            )

        if not gt_path.exists():
            issue("missing review/gt.csv", severity="error")
        if not files:
            issue("empty float_npy image template" if float_mode else "empty target", severity="error")
        if gt_path.exists():
            with gt_path.open(encoding="utf-8-sig", newline="") as f:
                header = {k.strip() for k in next(csv.reader(f), [])}
        if gt_path.exists() and not {"chip", "rootlot", "gt", "wafer"} <= header:
            raise ValueError(f"invalid review CSV header: {gt_path}")
        mapping = ds.get("rootlot_map", {}).get(lot)
        # Unselected CSV chips must not determine the NPY cohort's rootlot.
        matched_review = [r for r in review if chip_id(r["chip"]) in files] if float_mode else review
        groups = {r["rootlot"] for r in (matched_review or review) if r["rootlot"] or mapping is None}
        if mapping is not None:
            groups.add(str(mapping))
        if len(groups) != 1 or not re.fullmatch(r"[A-Za-z0-9]{5}", next(iter(groups), "")):
            issue(
                "missing/conflicting five-character alphanumeric rootlot; supply rootlot_map or correct review",
                severity="fatal",
            )
            continue
        rootlot = groups.pop()
        records = {}
        for r in review:
            chip = chip_id(r["chip"]) if float_mode else r["chip"]
            if float_mode and chip not in files:
                issue("orphan CSV row (outside NPY cohort)", r["chip"], "info")
                continue
            if r["wafer"] != wafer or chip in records:
                issue("wafer mismatch or duplicate CSV row", chip, "fatal")
            records[chip] = r
            if chip not in files:
                issue("orphan CSV row", chip)
        proc = cap / f"results_{model}" / "images/target/proc"
        mask_template = ds.get("gt_mask_template", "review/masks/{chip}")
        masks = template_chips(cap, mask_template, capture_meta) if float_mode or ds.get("gt_mask_template") else None
        ad_template = output.get("anomaly_map_template")
        default_ad_template = "results_{ad_model}/images/target/proc/" + (
            "{stem}.npy" if output["kind"] in ("raw_npy", "normalized_npy") else "{chip}"
        )
        ad_files = template_chips(cap, ad_template or default_ad_template, capture_meta) if float_mode else None
        if not ad_template and not proc.is_dir():
            issue("missing AD result directory")
        if float_mode:
            for selected, what in [(ad_files, "AD"), (masks, "GT")]:
                if selected is not None:
                    for chip in selected.keys() - files.keys():
                        issue(f"orphan {what} (outside NPY cohort)", chip, "info")
        else:
            for folder, what in [(proc, "AD"), (cap / "review/masks", "GT")]:
                if (what == "AD" and ad_template) or (what == "GT" and masks is not None):
                    continue
                for p in folder.glob("*"):
                    if p.is_file() and p.with_suffix(".png").name not in files:
                        issue(f"orphan {what}", p.name)
        for chip, image in sorted(files.items()):
            meta = {
                "lot_dir": lot,
                "wafer": wafer,
                "capture_resolution_um": res,
                "chip": chip,
                "ad_model": model,
                "stem": Path(chip).stem,
            }
            row = dict(
                meta,
                sample_id=stable([lot, wafer, res, chip])[:24],
                rootlot=rootlot,
                image=str(image),
                gt_raw=records.get(chip, {}).get("gt", ""),
                mask_completeness=records.get(chip, {}).get("mask_completeness", ""),
                equipment=str(ds.get("equipment_map", {}).get(lot, "")),
                ad_run_id=ds.get("ad_run_id", model),
                fold_id="pooled",
            )
            if float_mode:
                row["image_float"] = str(image)
            if chip not in records:
                issue("missing CSV row", chip)
            mask = masks.get(chip_id(chip)) if masks is not None else cap / "review/masks" / chip
            row["mask"] = str(mask) if mask and mask.is_file() else ""
            path = proc / (
                Path(chip).with_suffix(".npy") if output["kind"] in ("raw_npy", "normalized_npy") else chip
            )
            for key in PATHS[2:-1]:
                template = output.get(key + "_template")
                candidate = (
                    cap / template.format(**meta)
                    if template
                    else (path if key == "anomaly_map" else None)
                )
                if key == "anomaly_map" and ad_files is not None:
                    candidate = ad_files.get(chip)
                row[key] = str(candidate) if candidate and candidate.is_file() else ""
                if template and not row[key]:
                    issue(f"missing {key} template file", chip)
            if output.get("raw_template"):
                raw_path = cap / output["raw_template"].format(**meta)
                if raw_path.is_file():
                    row.update(anomaly_map=str(raw_path), map_kind="raw_npy")
            if not row["anomaly_map"]:
                issue("missing AD output", chip)
            if gt_path.exists():
                row["gt_csv"] = str(gt_path)
            rows.append(row)
    return rows


@dataclass
class Sample:
    """Only inference inputs. No review labels, paths to GT, or masks used as targets."""

    id: str
    image: np.ndarray
    anomaly_map: np.ndarray | None
    normalized_map: np.ndarray | None
    pred_mask: np.ndarray | None
    kind: str
    cache: dict = field(default_factory=dict, repr=False)


@dataclass
class Entry:
    row: dict
    sample: Sample
    label: int
    gt: np.ndarray | None
    partial: tuple | None = None


def float_map(path):
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or arr.dtype.kind != "f" or not np.isfinite(arr).all():
        raise ValueError(f"expected finite 2D float NPY: {path}")
    return arr.astype(np.float32)


def unit_float(path):
    arr = float_map(path)
    if not np.isfinite(arr).all() or not arr.size or arr.min() < 0 or arr.max() > 1:
        raise ValueError(f"expected finite float NPY in [0,1]: {path}")
    return arr


def full_field(arr, native_shape, scale, working_shape):
    expected = tuple(n * scale for n in native_shape)
    if arr.shape != expected:
        raise ValueError(f"full-field NPY shape mismatch {arr.shape} vs {expected}")
    if arr.shape == working_shape:
        return arr
    if working_shape != native_shape:
        raise ValueError("float input grid mismatch")
    return cv2.resize(arr, (native_shape[1], native_shape[0]), interpolation=cv2.INTER_AREA)


def expand_mask(mask, scale):
    return np.repeat(np.repeat(mask, scale, axis=0), scale, axis=1) if scale != 1 else mask


def relative_rank(raw):
    return (
        (rankdata(raw, method="average").reshape(raw.shape) - 1) / max(1, raw.size - 1)
    ).astype(np.float32)


def load_rows(rows, cfg, audit):
    ds = cfg["dataset"]
    opt, policy = ds["ad_output"], ds["gt_policy"]
    seen, ids, groups, identities = {}, set(), {}, {}
    entries, hashes, canonical = [], {}, {}
    for row in rows:
        sid = row["sample_id"]
        fold = row.setdefault("fold_id", "pooled")
        if (
            not re.fullmatch(r"[\w.-]+", sid)
            or sid in (".", "..")
            or (fold, sid) in ids
        ):
            raise ValueError(f"unsafe or duplicate sample_id: {sid}")
        ids.add((fold, sid))
        if not re.fullmatch(r"[A-Za-z0-9]{5}", row["rootlot"]):
            raise ValueError("invalid rootlot; expected five alphanumeric characters")
        if row["lot_dir"] in groups and groups[row["lot_dir"]] != row["rootlot"]:
            raise ValueError("lot directory has conflicting rootlots")
        groups[row["lot_dir"]] = row["rootlot"]
        started = time.perf_counter()
        image_input = ds.get("image_input", {})
        scale = image_input.get("scale", 1)
        work_scale = scale if ds.get("processing_grid", "native") == "upsampled" else 1
        if image_input.get("kind", "png") == "float_npy":
            if not row.get("image_float"):
                raise ValueError(f"missing float image path: {sid}")
            source = unit_float(row["image_float"])
            if any(n % scale for n in source.shape):
                raise ValueError(f"float NPY shape {source.shape} is not divisible by scale {scale}: {sid}")
            native_shape = tuple(n // scale for n in source.shape)
            expected = image_input.get("native_shape")
            if expected is not None and tuple(expected) != native_shape:
                raise ValueError(f"native shape mismatch {native_shape} vs {tuple(expected)}: {sid}")
            # The NPY is authoritative even for manifests created on another machine.
            row["image"] = row["image_float"]
            working_shape = tuple(n * work_scale for n in native_shape)
            image = full_field(source, native_shape, scale, working_shape)
        else:
            source = gray(row["image"])
            native_shape = source.shape
            image = source.astype(np.float32) / np.iinfo(source.dtype).max
            working_shape = native_shape
        image_load = time.perf_counter() - started
        digest = stable(
            [str(source.shape), str(source.dtype), hashlib.sha256(source.tobytes()).hexdigest()]
        )
        if (fold, digest) in seen or (
            digest in identities and identities[digest] != sid
        ):
            raise ValueError(f"duplicate image content at {sid}")
        seen[fold, digest] = sid
        identities[digest] = sid
        for k in (*PATHS, "gt_csv"):
            if row.get(k) and row[k] not in hashes:
                hashes[row[k]] = sha(row[k])
        row.update(native_shape=list(native_shape), image_dtype=str(source.dtype),
                   processing_shape=list(image.shape), processing_scale=work_scale)
        gt = binary(row["mask"]) if row.get("mask") else None
        if gt is not None:
            if gt.shape != native_shape:
                raise ValueError(f"native GT shape mismatch: {sid}")
            gt = expand_mask(gt, work_scale)
        raw_label = row["gt_raw"].strip().casefold()
        pos, neg = policy["positive"], policy["negative"]
        if set(pos) & set(neg):
            raise ValueError("conflicting gt_policy")
        label = 1 if raw_label in pos else 0 if raw_label in neg else -1
        if raw_label == "fpn":
            label = 0 if policy.get("fpn_confirmed_void_free") else -1
        if "label" in row and int(row["label"]) != label:
            raise ValueError(f"manifest label conflicts with review mapping: {sid}")
        partial = None
        completeness = row.get("mask_completeness") or (
            "complete" if policy.get("masks_complete") else "unconfirmed"
        )
        if label == 1 and gt is not None and gt.any() and completeness != "complete":
            if row.get("ignore_mask"):
                ignored = binary(row["ignore_mask"])
                if ignored.shape != native_shape:
                    raise ValueError("partial GT ignore-mask shape mismatch")
                partial = (gt, ~expand_mask(ignored, work_scale))
            status, gt = "excluded", None
            audit.append(
                {
                    "sample_id": sid,
                    "issue": "partial/unconfirmed mask excluded from benchmark",
                    "severity": "warning",
                }
            )
        elif label == 1 and gt is not None and gt.any():
            status = "annotated"
        elif label == 0 and (gt is None or not gt.any()):
            status, gt = "confirmed_empty", np.zeros(image.shape, bool)
        else:
            status = {1: "missing", 0: "conflict", -1: "excluded"}[label]
            audit.append(
                {
                    "sample_id": sid,
                    "issue": f"pixel GT {status}",
                    "gt_raw": raw_label,
                    "severity": "error"
                    if status == "conflict"
                    else "warning"
                    if status == "missing"
                    else "info",
                }
            )
            gt = None
        identity = (
            digest,
            hashes.get(row.get("image_float")),
            hashes.get(row.get("mask")),
            hashes.get(row.get("ignore_mask")),
            label,
            completeness,
            *(
                row.get(k)
                for k in (
                    "rootlot",
                    "lot_dir",
                    "wafer",
                    "chip",
                    "capture_resolution_um",
                    "equipment",
                    "gt_raw",
                )
            ),
        )
        if canonical.setdefault(sid, identity) != identity:
            raise ValueError(
                "same sample differs in image/GT/metadata between AD folds"
            )
        row.update(pixel_gt_status=status, label=label)
        raw = norm = pred = None
        kind = row.get("map_kind") or opt["kind"]
        if work_scale > 1 and kind != "normalized_npy":
            raise ValueError("upsampled processing requires normalized_npy AD maps")
        ad_started = time.perf_counter()
        geom = read_json(row["geometry"]) if row.get("geometry") else None
        path = row.get("anomaly_map")
        try:
            if path:
                if kind == "heatmap_lut":
                    rgb = imread(path)
                    if rgb.ndim != 3 or rgb.shape[2] != 3:
                        raise ValueError("expected pure color heatmap")
                    raw, name, stats = decode(rgb[:, :, ::-1], opt)
                    row.update(lut=name, lut_stats=stats)
                elif kind == "raw_npy":
                    raw = float_map(path)
                elif kind == "normalized_npy":
                    raw = unit_float(path)
                elif kind == "score_png":
                    png = gray(path)
                    raw = png.astype(np.float32) / np.iinfo(png.dtype).max
                elif kind == "binary_mask":
                    pred = align(
                        binary(path, opt.get("foreground")), native_shape, geom, True
                    )
                else:
                    raise ValueError("visualization is not a quantitative map")
            if raw is not None and kind == "raw_npy":
                polarity = opt.get("polarity", "high_anomalous")
                if polarity not in ("high_anomalous", "low_anomalous"):
                    raise ValueError("invalid raw polarity")
                if polarity == "low_anomalous":
                    raw = -raw
            if raw is not None:
                row["encoded_shape"] = list(raw.shape)
                if kind == "normalized_npy":
                    if geom:
                        raise ValueError("normalized_npy expects full-field export without padding/crop geometry")
                    raw = full_field(raw, native_shape, opt.get("spatial_scale", 1), working_shape)
                    norm = raw.copy()
                else:
                    raw = align(raw, native_shape, geom)
            if row.get("normalized_map"):
                if kind == "normalized_npy":
                    raise ValueError("normalized_npy already provides normalized_map; remove duplicate template")
                norm = float_map(row["normalized_map"])
                if (
                    norm.shape != native_shape
                    or (geom or {}).get("normalized_map_space") == "encoded"
                ):
                    norm = align(norm, native_shape, geom)
                if norm.min() < 0 or norm.max() > 1:
                    raise ValueError("normalized map outside [0,1]")
            if row.get("pred_mask"):
                pred = binary(row["pred_mask"])
                if (
                    pred.shape != native_shape
                    or (geom or {}).get("pred_mask_space") == "encoded"
                ):
                    pred = align(pred, native_shape, geom, True)
                pred = expand_mask(pred, work_scale)
            scale = row.get("scale") or opt.get("normalization", "unknown")
            if scale not in ("unknown", "per_image_confirmed", "global_confirmed"):
                raise ValueError("unknown scale provenance")
            if kind == "normalized_npy" and row.get("calibration"):
                raise ValueError("normalized_npy does not accept raw-score calibration; use a confirmed normalized threshold")
            if (
                raw is not None
                and row.get("calibration")
                and (kind == "raw_npy" or scale == "global_confirmed")
            ):
                norm = (
                    normalize(raw, read_json(row["calibration"]))
                    if norm is None
                    else norm
                )
                if pred is None:
                    pred = norm > 0.5
            if (
                pred is None
                and str(row.get("legacy_export", "")).lower() in ("1", "true")
                and norm is not None
            ):
                pred = norm > 0.5
            if pred is None and raw is not None and opt.get("threshold") is not None:
                if scale != "global_confirmed" or opt.get("comparison") not in (
                    ">",
                    ">=",
                ):
                    raise ValueError(
                        "explicit AD threshold requires global_confirmed scale and comparison"
                    )
                pred = (
                    raw > opt["threshold"]
                    if opt["comparison"] == ">"
                    else raw >= opt["threshold"]
                )
            if (
                raw is not None
                and norm is None
                and kind in ("heatmap_lut", "score_png")
            ):
                norm = raw if scale == "global_confirmed" else relative_rank(raw)
            row.update(map_kind=kind, scale=scale)
        except (ValueError, OSError) as exc:
            audit.append(
                {
                    "sample_id": sid,
                    "issue": str(exc),
                    "severity": "error",
                    "lut_stats": exc.stats if isinstance(exc, DecodeError) else None,
                }
            )
            raw = norm = pred = None
        row["load_ms"] = (image_load + time.perf_counter() - ad_started) * 1000
        entries.append(
            Entry(row, Sample(sid, image, raw, norm, pred, kind), label, gt, partial)
        )
    if not entries:
        raise ValueError("empty canonical dataset")
    luts = defaultdict(set)
    for e in entries:
        if e.row.get("lut"):
            luts[(e.row["fold_id"], e.row["ad_run_id"])].add(e.row["lut"])
    if any(len(names) > 1 for names in luts.values()):
        raise ValueError("inconsistent verified LUT within an AD run/fold")
    return entries, hashes


def assign_groups(groups, ratios, seed):
    lots = sorted(set(groups))
    if len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("split ratios must be three positive fractions summing to 1")
    np.random.default_rng(seed).shuffle(lots)
    n = len(lots)
    ntrain = min(max(1, round(n * ratios[0])), max(0, n - 2))
    nval = min(max(1, round(n * ratios[1])), max(0, n - ntrain - 1))
    return dict(
        zip(lots, ["train"] * ntrain + ["val"] * nval + ["test"] * (n - ntrain - nval))
    )


def fold_entries(entries, cfg, held=None):
    name = "pooled" if held is None else "holdout_" + held
    if not re.fullmatch(r"[\w.-]+", name):
        raise Blocked("unsafe equipment alias")
    dedicated = [e for e in entries if e.row["fold_id"] == name]
    base = dedicated or [e for e in entries if e.row["fold_id"] == "pooled"]
    if not base or (held and not all(e.row.get("equipment") for e in base)):
        raise Blocked("equipment metadata or fold inputs missing")
    if len({e.row["ad_run_id"] for e in base}) != 1:
        raise ValueError("mixed AD run IDs within comparison")
    ds = cfg["dataset"]
    sp = ds["split"]
    mapping = sp.get("mapping", {})
    if cfg.get("split_file"):
        pairs = read_csv(cfg["split_file"])
        mapping = {r["rootlot"]: r["split"] for r in pairs}
        if len(mapping) != len(pairs):
            raise ValueError("duplicate rootlot in split file")
    assigned = assign_groups(
        [e.row["rootlot"] for e in base], sp["ratios"], sp.get("seed", cfg["seed"])
    )
    seen = {}
    parts = {s: [] for s in SPLITS}
    held_lots = {
        e.row["rootlot"] for e in base if held and e.row.get("equipment") == held
    }
    if held and not mapping and not any(e.row.get("split") for e in base):
        other = sorted({e.row["rootlot"] for e in base} - held_lots)
        np.random.default_rng(sp.get("seed", cfg["seed"])).shuffle(other)
        ntrain = min(
            max(1, round(len(other) * sp["ratios"][0] / sum(sp["ratios"][:2]))),
            max(0, len(other) - 1),
        )
        assigned.update(dict.fromkeys(other[:ntrain], "train"))
        assigned.update(dict.fromkeys(other[ntrain:], "val"))
        assigned.update(dict.fromkeys(held_lots, "test"))
    for e in base:
        lot = e.row["rootlot"]
        split = mapping[lot] if mapping else e.row.get("split") or assigned[lot]
        if (e.row.get("split") and split != e.row["split"]) or seen.setdefault(
            lot, split
        ) != split:
            raise ValueError(f"rootlot leakage or incompatible split for {lot}")
        if split not in parts:
            raise ValueError(f"invalid split {split}")
        if held:
            if lot in held_lots:
                if e.row["equipment"] != held:
                    continue
                if dedicated and split != "test":
                    raise Blocked("holdout export split mismatch")
                split = "test"
            elif split == "test":
                continue
        parts[split].append(e)
    required = [parts["test"]] if cfg.get("frozen_run") else parts.values()
    if held and any(not {0, 1}.issubset({e.label for e in part}) for part in required):
        raise Blocked("holdout lacks confirmed normal/abnormal examples in each split")
    return parts


def counts(part):
    from .metrics import labels, size_bin

    sizes = Counter()
    for e in part:
        if e.gt is not None:
            scale = int(e.row.get("processing_scale", 1))
            sizes.update(size_bin(area) for area in labels(e.gt[::scale, ::scale])[1][1:])
    return {
        "gt_component_sizes": dict(sizes),
        "images": len(part),
        "equipment_counts": dict(Counter(e.row.get("equipment", "") for e in part)),
        "map_kinds": dict(Counter(e.sample.kind for e in part)),
        "absent_maps": sum(
            e.sample.normalized_map is None and e.sample.anomaly_map is None
            for e in part
        ),
        "empty_ad_masks": sum(
            e.sample.pred_mask is not None and not e.sample.pred_mask.any()
            for e in part
        ),
        "gt_counts": dict(Counter(e.row["gt_raw"] for e in part)),
        "pixel_status": dict(Counter(e.row["pixel_gt_status"] for e in part)),
        "rootlots": sorted({e.row["rootlot"] for e in part}),
        "capture_resolutions": sorted({e.row["capture_resolution_um"] for e in part}),
    }
