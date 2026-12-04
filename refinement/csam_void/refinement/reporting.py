"""Build offline HTML from numerical artifacts. Gallery selection never feeds model selection."""

import argparse
import base64
import json
import re
import struct
import tempfile
from collections import Counter, defaultdict
from html import escape, unescape
from pathlib import Path

import cv2
import numpy as np

from .io_utils import Blocked, read_csv, read_json, table
from .methods.classical import roi
from .metrics import native_prediction, native_gt


def png(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", arr)[1].tofile(path)


def panel(dest, e, p, ctx):
    s = e.sample
    common = ctx["fold_dir"] / "gallery" / s.id
    gray = np.round(s.image.clip(0, 1) * 255).astype(np.uint8)
    if not (common / "original.png").is_file():
        png(common / "original.png", gray)
        if e.gt is not None:
            png(common / "gt.png", e.gt.astype(np.uint8) * 255)
        if e.row.get("map_kind") == "heatmap_lut" and e.row.get("lut"):
            from .data import imread

            png(common / "heatmap.png", imread(e.row["anomaly_map"]))
        if s.normalized_map is not None:
            png(
                common / "prior.png",
                cv2.applyColorMap(
                    (s.normalized_map.clip(0, 1) * 255).astype(np.uint8),
                    cv2.COLORMAP_VIRIDIS,
                ),
            )
        try:
            png(common / "ad_roi.png", roi(s, ctx).astype(np.uint8) * 255)
        except Blocked:
            pass
    # Score display fixed [0,1], signed local Z display [0,5]. Numeric maps retain full precision.
    ceiling = 5 if dest.parents[1].name == "S3" else 1
    score = cv2.applyColorMap(
        (p.score.clip(0, ceiling) * (255 / ceiling)).astype(np.uint8),
        cv2.COLORMAP_VIRIDIS,
    )
    binary = cv2.cvtColor(p.mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    panes = [score, binary]
    if e.gt is not None:
        overlay = cv2.cvtColor(gray // 2, cv2.COLOR_GRAY2BGR)
        overlay[p.mask & e.gt] = (75, 220, 40)
        overlay[p.mask & ~e.gt] = (40, 50, 255)
        overlay[~p.mask & e.gt] = (255, 180, 30)
        panes.append(overlay)
    png(dest / (s.id + ".png"), np.hstack(panes))
    # Native visualization uses exactly the same projection as metric evaluation.
    scale = int(e.row.get("processing_scale", 1))
    if scale > 1:
        native = native_prediction(e, p)
        gt = native_gt(e, e.gt)
        h, w = native.mask.shape
        base = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        folder = common / "native"
        if not (folder / "original.png").is_file():
            png(folder / "original.png", base)
            if gt is not None:
                png(folder / "gt.png", gt.astype(np.uint8) * 255)
            if s.normalized_map is not None:
                prior = s.normalized_map.reshape(h, scale, w, scale).max(axis=(1, 3))
                png(folder / "prior.png", cv2.applyColorMap(
                    (prior.clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
            try:
                region = roi(s, ctx).reshape(h, scale, w, scale).max(axis=(1, 3))
                png(folder / "ad_roi.png", region.astype(np.uint8) * 255)
            except Blocked:
                pass
        score = cv2.applyColorMap(
            (native.score.clip(0, ceiling) * (255 / ceiling)).astype(np.uint8),
            cv2.COLORMAP_VIRIDIS)
        binary = cv2.cvtColor(native.mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        panes = [score, binary]
        if gt is not None:
            overlay = cv2.cvtColor(base // 2, cv2.COLOR_GRAY2BGR)
            overlay[native.mask & gt] = (75, 220, 40)
            overlay[native.mask & ~gt] = (40, 50, 255)
            overlay[~native.mask & gt] = (255, 180, 30)
            panes.append(overlay)
        png(dest.parent / "native_panels" / (s.id + ".png"), np.hstack(panes))


def case_dice(row):
    tp, fp, fn = (int(row[k]) for k in ("tp", "fp", "fn"))
    return 2 * tp / (2 * tp + fp + fn) if tp + fn else None


def comparison(out, fold, methods):
    images, components, primary = {}, {}, {}
    for m in methods:
        base = out / fold / m
        primary[m] = read_json(base / "params.json")["primary"]
        images[m] = {
            r["sample_id"]: r
            for r in read_csv(base / "test/per_image.csv")
            if r["operating_point"] == primary[m]
        }
        components[m] = defaultdict(dict)
        for c in read_csv(base / "test/components.csv"):
            if c["operating_point"] == primary[m] and c["gt_id"]:
                components[m][c["sample_id"]][c["gt_id"]] = (
                    c["outcome"] == "TP",
                    c["size"],
                )
    changes, cases = [], defaultdict(set)
    for base in ("S0", "S1"):
        if base not in methods:
            continue
        for m in methods:
            for sid, r in images[m].items():
                if not r.get("tp"):
                    continue
                ref = images[base][sid]
                gt = components[m][sid]
                old = components[base][sid]
                keys = Counter()
                for k, (hit, size) in gt.items():
                    keys[
                        {
                            (True, True): "retained",
                            (True, False): "lost",
                            (False, True): "new",
                            (False, False): "both_missed",
                        }[old[k][0], hit]
                    ] += 1
                    if size == "26+":
                        cases["large void"].add(sid)
                delta = int(r["unmatched"]) - int(ref["unmatched"])
                dice = case_dice(r)
                dice_delta = dice - case_dice(ref) if dice is not None else None
                row = dict(
                    dice_delta=dice_delta,
                    baseline=base,
                    method=m,
                    sample_id=sid,
                    fp_delta=delta,
                    merges=r["merges"],
                    splits=r["splits"],
                    **{k: keys[k] for k in ("retained", "lost", "new", "both_missed")},
                )
                changes.append(row)
                for k in ("lost", "new"):
                    if keys[k]:
                        cases[k].add(sid)
                if delta < 0 or keys["new"] or (dice_delta or 0) > 0:
                    cases["improved"].add(sid)
                if delta > 0 or keys["lost"] or (dice_delta or 0) < 0:
                    cases["regressed"].add(sid)
                if r["label"] == "0" and int(r["unmatched"]):
                    cases["normal FP"].add(sid)
                for k in ("merges", "splits"):
                    if int(r[k]):
                        cases[k].add(sid)
    table(
        out / fold / "comparison.csv",
        changes,
        [
            "baseline",
            "method",
            "sample_id",
            "retained",
            "lost",
            "new",
            "both_missed",
            "fp_delta",
        ],
    )
    if not methods:
        return [], {}
    first = images[methods[0]]
    # Include representative absolute outcomes even when S0/S1 is unavailable.
    for method in methods:
        for sid, r in images[method].items():
            for hit, size in components[method][sid].values():
                if size in ("1", "2-4"):
                    cases["tiny void"].add(sid)
                    if not hit:
                        cases["tiny missed"].add(sid)
                if size == "26+":
                    cases["large void"].add(sid)
                if not hit:
                    cases["missed void"].add(sid)
            if r.get("unmatched") and int(r["unmatched"]) > 0:
                if r.get("label") == "0":
                    cases["normal FP"].add(sid)
            if r.get("gt_raw", "").casefold() == "fpn":
                cases["FPN"].add(sid)
                if r.get("image_pred") == "1":
                    cases["FPN alarm"].add(sid)
            if r.get("label") == "0" and all(
                sid in images[m] and images[m][sid].get("unmatched") == "0" for m in methods
            ):
                cases["normal clean"].add(sid)
            for key in ("merges", "splits"):
                if r.get(key) and int(r[key]):
                    cases[key].add(sid)
    for sid, r in first.items():
        if r["label"] == "1" and r["pixel_gt_status"] == "missing":
            cases["unannotated abnormal"].add(sid)
        if fold.startswith("holdout"):
            cases["holdout"].add(sid)
    return [
        (sid, first[sid], sorted(k for k, ids in cases.items() if sid in ids))
        for sid in sorted(first)
    ], cases


# Bound both encoded HTML payload and worst-case decoded RGBA memory.
PORTABLE_IMAGE_MIB = 24
PORTABLE_DECODED_MIB = 96
PORTABLE_MAX_CHIPS = 200
IMAGE_TAG = re.compile(r'(<img loading="lazy" data-panes="\d+" (?:src|data-src)=")([^"]+)(")')


def portable_image_cost(html, out):
    """Count actual referenced PNG bytes and decoded pixels, without decoding."""
    encoded = decoded = 0
    for match in IMAGE_TAG.finditer(html):
        path = out / unescape(match.group(2))
        size = path.stat().st_size
        with path.open("rb") as stream:
            header = stream.read(24)
        if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
            raise ValueError(f"invalid PNG header: {path}")
        w, h = struct.unpack(">II", header[16:24])
        encoded += 4 * ((size + 2) // 3) + len("data:image/png;base64,")
        decoded += w * h * 4
    return encoded, decoded


def representative_order(rows, groups):
    """Deterministic case-type and equipment coverage, not a random first-N."""
    priorities = ("lost", "new", "normal FP", "tiny missed", "tiny void",
                  "regressed", "improved", "merges", "splits", "large void",
                  "missed void", "FPN alarm", "FPN", "normal clean",
                  "unannotated abnormal")
    by_id = {row[0]: row for row in rows}
    # Prefer a distinct representative per type; cover equipment before
    # repeating the same equipment, then use stable sample ID tie breaking.
    remaining = set(by_id)
    used_equipment = Counter()
    result = []
    for category in priorities:
        candidates = remaining.intersection(groups.get(category, ()))
        if candidates:
            sid = min(candidates, key=lambda k: (
                used_equipment[by_id[k][1].get("equipment", "")], k))
            result.append(by_id[sid])
            remaining.remove(sid)
            used_equipment[by_id[sid][1].get("equipment", "")] += 1
    # Interleave equipment among remaining candidates without quadratic scans.
    queues = defaultdict(list)
    for sid in sorted(remaining):
        queues[by_id[sid][1].get("equipment", "")].append(by_id[sid])
    for eq, queue in queues.items():
        queue.reverse()
    while queues:
        for eq in sorted(queues, key=lambda k: (used_equipment[k], k)):
            result.append(queues[eq].pop())
            used_equipment[eq] += 1
            if not queues[eq]:
                del queues[eq]
    return result


def gallery(out, fold, methods, limit, prefix, *, portable=None, chip_query="", native_only=False):

    rows, groups = comparison(out, fold, methods)
    representatives = list(dict.fromkeys(min(ids) for ids in groups.values() if ids))
    rank = {sid: i for i, sid in enumerate(representatives)}
    rows.sort(key=lambda item: (rank.get(item[0], len(rank)), item[0]))
    if portable is not None:
        rows = representative_order(rows, groups)
    manifest = out / fold / "manifest.csv"
    meta = {r.get("sample_id", r.get("id")): r for r in read_csv(manifest)} if manifest.is_file() else {}
    content = []
    first_available = None
    image_count = 0
    chips_with_images = 0
    missing_count = 0
    omitted = 0
    omitted_count = Counter()
    native_only_chips = 0
    working_fallback_chips = 0
    matched_query = 0
    encoded_used = decoded_used = 0
    for sid, r, cats in rows:
        previous_missing = missing_count
        before = image_count
        common = Path(fold) / "gallery" / sid
        m = meta.get(sid, {})
        chip = m.get("chip") or sid
        lot = m.get("rootlot") or r.get("rootlot") or ""
        wafer = m.get("wafer") or r.get("wafer") or ""
        equipment = m.get("equipment") or r.get("equipment") or ""
        search = " ".join([sid, chip, lot, wafer, equipment, r["gt_raw"]])
        identity = f"Lot {lot or 'N/A'} · Wafer {wafer or 'N/A'} · {chip}"
        metadata = "".join(
            f'<span><b>{escape(key)}:</b> {escape(str(value or "N/A"))}</span>'
            for key, value in (("Lot", lot), ("Wafer", wafer), ("Chip", chip),
                               ("Equipment", equipment), ("GT", r["gt_raw"]), ("Sample ID", sid))
        )
        if portable is not None:
            if chip_query and chip_query.casefold() not in search.casefold():
                continue
            matched_query += 1
            if len(content) >= portable[2]:
                omitted += 1
                omitted_count['chip limit'] += 1
                continue
        scale = int(m.get("processing_scale") or 1)
        native_available = (out / common / "native/original.png").is_file()

        def img(rel, label, panes=1, method="", required=False):
            nonlocal image_count, missing_count
            if not (out / rel).is_file():
                if required:
                    missing_count += 1
                    return (f'<figure class="missing-image" data-method="{escape(method)}"><figcaption>{escape(label)}</figcaption>'
                            '<p>PNG not saved in this run.</p></figure>')
                return ""
            image_count += 1
            return (f'<figure data-method="{escape(method)}"><figcaption>{escape(label)}</figcaption>'
                    f'<img loading="lazy" data-panes="{panes}" src="{escape(prefix + rel.as_posix())}" '
                    f'alt="{escape(label)}"></figure>')

        def grid(native=False):
            base = common / "native" if native else common
            grid_kind = "native" if native or (scale == 1 and m.get("processing_scale")) else "working"
            common_html = img(base / "original.png", "Original", required=True)
            annotated = r.get("pixel_gt_status") in ("annotated", "confirmed_empty")
            common_html += img(base / "gt.png", "GT", required=annotated) or (
                '<figure class="missing-image"><figcaption>GT</figcaption><p>GT not annotated</p></figure>')
            heatmap = (out / base / "heatmap.png").is_file()
            prior_label = "AD anomaly map (native max projection)" if native else "AD anomaly map (normalized)"
            if heatmap:
                common_html += img(base / "heatmap.png", "AD anomaly map (original heatmap)", required=True)
                extra_html = img(base / "prior.png", "AD prior (normalized)")
            else:
                common_html += img(base / "prior.png", prior_label) or (
                    '<figure class="missing-image"><figcaption>AD anomaly map</figcaption>'
                    '<p>Saved anomaly map unavailable.</p></figure>')
                extra_html = ""
            extra_html += img(base / "ad_roi.png", "AD ROI")
            method_html = ""
            for method in sorted(methods, key=lambda method: int(method[1:])):
                has_gt = (out / base / "gt.png").is_file()
                rel = Path(fold) / method / ("test/native_panels" if native else "test/panels") / (sid + ".png")
                method_html += (
                    f'<tr class="method-row" data-method="{escape(method)}"><td>'
                    + img(rel, method + " · score / mask" + (" / TP-FP-FN" if has_gt else ""),
                          3 if has_gt else 2, method, required=True)
                    + '</td></tr>'
                )
            return (
                f'<div class="paired-grid" data-grid="{grid_kind}">'
                '<div class="common-grid"><h5>Fixed reference</h5>' + common_html + '</div>'
                '<div class="method-side"><div class="method-nav"><strong>Selected methods · one per row</strong>'
                '<button type="button" class="method-prev" aria-label="Scroll methods up">↑</button>'
                '<button type="button" class="method-next" aria-label="Scroll methods down">↓</button></div>'
                '<div class="method-grid" style="display:block" tabindex="0" aria-label="Method comparison, one method per row, scroll vertically">'
                '<table class="method-row-table" aria-label="One method per row"><tbody>'
                + method_html + '</tbody></table></div><p class="no-methods note" hidden>No methods selected.</p></div></div>'
                + (f'<details class="reference-extra" data-grid="{grid_kind}"><summary>Additional AD references</summary>'
                   '<div class="extra-grid">' + extra_html + '</div></details>' if extra_html else "")
            )

        native_html = ('<h4>Native evaluation grid (max score / OR mask)</h4>' + grid(True)) if native_available else (
            '<p class="note">Native panels unavailable for this saved run; rerun to generate them.</p>' if scale > 1 else "")
        working_title = 'Native evaluation grid (working = native)' if m.get('processing_scale') == '1' and not native_available else 'Working grid'
        # Do not discard any saved working method when its native counterpart
        # is absent (old or partial runs).
        native_complete = native_available and all(
            not (out / fold / method / "test/panels" / (sid + ".png")).is_file()
            or (out / fold / method / "test/native_panels" / (sid + ".png")).is_file()
            for method in methods
        ) and all(
            not (out / common / name).is_file() or (out / common / "native" / name).is_file()
            for name in ("gt.png", "prior.png")
        ) and (
            not (out / common / "heatmap.png").is_file()
            or (out / common / "native/prior.png").is_file()
        )
        use_native_only = portable is not None and native_only and native_complete
        if use_native_only:
            working_title = "Working grid not embedded (native-only export)"
            working_html = '<p class="note">Working-grid PNGs remain in the original run directory.</p>'
        else:
            working_html = grid()
        if portable is not None:
            if image_count == before:
                missing_count = previous_missing
                omitted += 1
                omitted_count['no saved images'] += 1
                continue
            encoded, decoded = portable_image_cost(working_html + native_html, out)
            if encoded_used + encoded > portable[0] or decoded_used + decoded > portable[1]:
                # Never truncate a chip's method set or degrade image pixels.
                image_count = before
                missing_count = previous_missing
                omitted += 1
                if encoded_used + encoded > portable[0]:
                    omitted_count['encoded budget'] += 1
                if decoded_used + decoded > portable[1]:
                    omitted_count['decoded budget'] += 1
                continue
            encoded_used += encoded
            decoded_used += decoded
            native_only_chips += int(use_native_only)
            working_fallback_chips += int(native_only and not use_native_only)
        available = image_count > before
        opened = available and chips_with_images == 0
        chips_with_images += int(available)
        if opened:
            first_available = len(content)
        content.append(
            f'<details class="chip-case" data-search="{escape(search)}" data-categories="{escape("|".join(cats))}" '
            f'data-equipment="{escape(r.get("equipment", ""))}" data-gt="{escape(r["gt_raw"])}"'
            + (" open>" if opened else ">") +
            f'<summary>{escape(identity)} · CSV {escape(r["gt_raw"])} · {escape(", ".join(cats))}</summary>'
            f'<div class="case-body"><div class="chip-meta">{metadata}</div>'
            '<p class="note">Click any Original to center a synchronized crop. '
            'Crop width is a fraction of the chip, so the same region is shown in both grids.</p>'
            '<label>Crop width <select class="crop-width"><option value="0">Full chip</option>'
            '<option value=".125">1/8 chip</option><option value=".25">1/4 chip</option>'
            '<option value=".5">1/2 chip</option></select></label>'
            '<button type="button" class="crop-reset">Reset crop</button>'
            f'<h4>{working_title}</h4>' + working_html + native_html + '</div></details>')
    if first_available is not None and first_available > 0:
        content.insert(0, content.pop(first_available))
    totals = " · ".join(f"{escape(k)} {len(v)}" for k, v in sorted(groups.items()))
    diagnostic = (f'<p class="gallery-count"><strong>{chips_with_images}/{len(rows)} chips with saved images · '
                  f'{image_count} PNG images · {missing_count} expected PNGs missing</strong></p>')
    if portable is not None:
        diagnostic = (f'<p class="gallery-count"><strong>Portable gallery: {len(content)}/{len(rows)} test chips included '
                      f'({chips_with_images} with saved images) · {image_count} PNG images · '
                      f'{missing_count} expected PNGs missing among included chips</strong></p>'
                      f'<p>Image payload {encoded_used / 1048576:.1f} MiB; decoded RGBA estimate '
                      f'{decoded_used / 1048576:.1f} MiB. Full-cohort metrics unchanged. Representatives prioritize lost/new detections, normal FP, tiny voids, regression/improvement, merges/splits, FPN and diverse equipment.  '
                      f'{omitted} matching chips omitted by limits or absent images; '
                      f'limits for this fold: {portable[2]} chips, {portable[0] / 1048576:.1f} MiB encoded, '
                      f'{portable[1] / 1048576:.1f} MiB decoded. '
                      f'Native-only: {native_only_chips}; working retained where native is incomplete: {working_fallback_chips}. '
                      f'Omission reasons (may overlap): {escape(", ".join(f"{k}: {v}" for k, v in sorted(omitted_count.items())) or "none")}. '
                      f'{len(rows) - matched_query} excluded by export search.</p>'
                      '<p class="note">Search below covers embedded chips only. Use the original run folder '
                      'for full linked fold reports, or regenerate a targeted standalone index with --chip.</p>')
        if omitted and not content:
            diagnostic += '<p class="missing-image">No complete chip fits this fold’s image budget. Export a targeted chip with a larger budget.</p>'
    if not methods:
        diagnostic += '<p class="missing-image">No successful methods in this fold. See Execution status; no evaluated test panels are available.</p>'
    elif not rows:
        diagnostic += '<p class="missing-image">No primary test rows found for successful methods. Check test/per_image.csv and params.json.</p>'
    elif not image_count and not (portable is not None and (omitted or chip_query)):
        diagnostic += '<p class="missing-image">No saved PNG files found. Regenerate from the original run directory containing gallery/ and test/panels/, or rerun inference.</p>'
    opts = '<option value="">All cases</option>' + "".join(f'<option>{escape(k)}</option>' for k in sorted(groups))
    ordered = [f"S{i}" for i in range(16) if f"S{i}" in methods]
    defaults = set([m for m in ordered if m in ("S0", "S1")] +
                   [m for m in ordered if m not in ("S0", "S1")][:1])
    checks = "".join(
        f'<label><input type="checkbox" class="method-choice" value="{m}"'
        + (' checked' if m in defaults else '') + (' disabled' if m not in ordered else '')
        + f'> {m}' + (' (unavailable)' if m not in ordered else '') + '</label>'
        for m in (f"S{i}" for i in range(16))
    )
    picker = ('<div class="method-picker"><strong>Compare methods (all chips in this fold)</strong>'
              '<div><button type="button" class="methods-all">All available</button> '
              '<button type="button" class="methods-none">Clear</button> '
              '<button type="button" class="methods-baseline">S0 / S1</button> '
              '<span class="methods-count"></span></div><div class="method-choices">' + checks + '</div></div>')
    return (f'<section class="gallery" id="gallery-{escape(fold)}" data-page-size="{max(1, int(limit))}"><h3>{escape(fold)}</h3>'
            + diagnostic + f'<p>{totals}</p><label>Chip / lot / wafer / equipment / GT <input class="chip-search" type="search"></label>'
            f'<label>Case type <select class="case-filter">{opts}</select></label>'
            '<button type="button" class="prev-page">Previous</button> <button type="button" class="next-page">Next</button> '
            '<span class="page-info"></span>' + picker + "".join(content) + '</section>')


def extra_series(out, states):
    """Read persisted validation trials and training histories without changing selection."""
    trials, histories = [], []
    for state in states:
        if state["status"] != "ok":
            continue
        fold, method = state["fold"], state["method"]
        base = out / fold / method
        for split in ("val", "test"):
            path = base / split / "curves.csv"
            if path.is_file():
                for row in read_csv(path):
                    trials.append(dict(row, fold=fold, method=method, split=split))
        path = base / "history.csv"
        if path.is_file():
            for row in read_csv(path):
                histories.append(dict(row, fold=fold, method=method))
    return dict(trials=trials, histories=histories)

def write_portable_report(path, html, out):
    """Embed original PNG bytes, holding only one encoded image at a time.

    Use real img src data URIs, so images render without JavaScript.
    The index can be moved to any directory or opened offline by itself.
    """
    path, root = Path(path), Path(out).resolve()
    pattern = IMAGE_TAG
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".report-", suffix=".tmp",
            delete=False,
        ) as stream:
            tmp = Path(stream.name)
            start = 0
            for match in pattern.finditer(html):
                image = (root / unescape(match.group(2))).resolve()
                if not image.is_relative_to(root) or image.suffix.lower() != ".png":
                    raise ValueError(f"invalid gallery image path: {image}")
                stream.write(html[start:match.start(2)])
                stream.write("data:image/png;base64,")
                stream.write(base64.b64encode(image.read_bytes()).decode("ascii"))
                start = match.end(2)
            stream.write(html[start:])
        tmp.replace(path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def build_report(out, *, image_budget_mib=PORTABLE_IMAGE_MIB,
                 decoded_budget_mib=PORTABLE_DECODED_MIB, max_image_chips=PORTABLE_MAX_CHIPS,
                 chip_query="", index_only=False, native_only=True):
    out = Path(out)
    if image_budget_mib <= 0 or decoded_budget_mib <= 0 or max_image_chips <= 0:
        raise ValueError("portable image budgets and max_image_chips must be positive")
    cfg = read_json(out / "config.json")
    summary = read_json(out / "results.json")
    status = read_json(out / "run_status.json")
    environment = out / "environment.json"
    recorded_connectivity = read_json(environment).get("evaluation_connectivity") if environment.is_file() else None
    connectivity_note = (
        f"{recorded_connectivity}-connectivity (recorded by evaluation)"
        if recorded_connectivity in (4, 8)
        else "Not recorded (legacy run; metrics are not recalculated when regenerating HTML)"
    )
    folds = list(dict.fromkeys(s["fold"] for s in status))
    all_rows = []
    for fold in folds:
        rois = []
        for r in (r for r in summary if r["fold"] == fold and r["status"] == "ok"):
            path = out / fold / r["method"] / r["split"]
            d = read_json(path / "metrics.json")[r["operating_point"]]
            small = {
                k: r[k]
                for k in (
                    "fold",
                    "method",
                    "split",
                    "operating_point",
                    "primary",
                    "baseline_label",
                    "baseline_kind",
                    "feasible",
                    "generalization",
                )
            }
            for eq, g in [
                ("All", d),
                *((key, values) for key, values in d["equipment"].items() if key),
            ]:
                info = dict(
                    small,
                    equipment=eq,
                    **{
                        k: g.get(k)
                        for k in (
                            "n_image",
                            "n_pixel",
                            "gt_components",
                            "void_recall",
                            "fp_per_image",
                            "dice",
                            "iou",
                            "image_recall",
                            "image_fpr",
                            "pixel_ap",
                            "roi_coverage",
                            "feature_refine_ms_median",
                            "method_ms_median",
                            "feature_refine_ms_p95",
                            "with_load_ms_median",
                            "roi_component_coverage",
                            "void_precision",
                            "void_f1",
                            "tolerant_recall",
                            "iou10_recall",
                            "iou50_recall",
                            "precision",
                            "recall",
                            "pixel_auroc",
                            "aupro",
                            "matched_area_mae",
                            "centroid_median",
                            "normal_fp_per_image",
                            "defect_fp_per_image",
                            "fpn_alarm_rate",
                            "annotation_coverage",
                        )
                    },
                )
                info["area_mae"] = info.get("matched_area_mae")
                all_rows.append(dict(info, size="All"))
                rois.append(dict(info))
                for size, b in g["sizes"].items():
                    all_rows.append(
                        dict(
                            info,
                            size=size,
                            void_recall=b["recall"],
                            gt_components=b["gt"],
                            roi_coverage=b["roi_coverage"],
                            size_tp=b["tp"],
                            size_fn=b["fn"],
                            size_fp=b["fp"],
                        )
                    )
        table(out / fold / "roi_coverage.csv", rois)
    template = (Path(__file__).with_name("report.html")).read_text(encoding="utf-8")
    for selected in ([None] if index_only else [None, *folds]):
        prefix = "../" if selected else ""
        targets = [selected] if selected else folds
        records = [r for r in all_rows if r["fold"] in targets]
        states = [s for s in status if s["fold"] in targets]
        # Divide the global portable budget across successful folds, not per report.
        eligible = [f for f in targets if any(s["fold"] == f and s["status"] == "ok" for s in states)]
        divisor = max(1, len(eligible))
        portable = (int(image_budget_mib * 1048576) // divisor,
                    int(decoded_budget_mib * 1048576) // divisor,
                    max_image_chips // divisor)
        galleries = "".join(
            gallery(
                out,
                f,
                [s["method"] for s in states if s["fold"] == f and s["status"] == "ok"],
                cfg["gallery_limit"],
                prefix,
                portable=portable if selected is None else None,
                chip_query=chip_query if selected is None else "",
                native_only=native_only if selected is None else False,
            )
            for f in targets
        )

        def safe_json(value):
            return json.dumps(value, ensure_ascii=False, allow_nan=False).replace(
                "<", "\\u003c"
            )

        links = (
            [
                f'<a href="{prefix}{escape(f)}/report.html">{escape(f)}</a>'
                for f in targets
            ]
            if not selected
            else ['<a href="../index.html">All folds</a>']
        )
        for file in [
            "summary.csv",
            "results.json",
            "selected.json",
            "split_audit.json",
            "audit.csv",
            "environment.json",
        ]:
            if (out / file).is_file():
                links.append(f'<a href="{prefix}{file}">{file}</a>')
        if selected is None:
            links = ['<span>Standalone report · bounded representative image gallery · full-cohort metrics · raw CSV/JSON files remain in the run directory.</span>']
            links.extend(f'<a href="#gallery-{escape(f)}">{escape(f)} gallery</a>' for f in targets)
        paired = []
        for f in targets:
            stats = defaultdict(Counter)
            for rr in read_csv(out / f / "comparison.csv"):
                for k in (
                    "retained",
                    "lost",
                    "new",
                    "both_missed",
                    "fp_delta",
                    "merges",
                    "splits",
                ):
                    stats[rr["baseline"], rr["method"]][k] += int(rr[k])
            for (baseline, method), stat in stats.items():
                paired.append(
                    [
                        f,
                        baseline,
                        method,
                        *(
                            stat[k]
                            for k in (
                                "retained",
                                "lost",
                                "new",
                                "both_missed",
                                "fp_delta",
                                "merges",
                                "splits",
                            )
                        ),
                    ]
                )
        paired_html = "".join(
            "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in line) + "</tr>"
            for line in paired
        )
        artifacts = []
        for s in states:
            if s["status"] == "ok":
                sub = out / s["fold"] / s["method"]
                paths = [
                    "params.json",
                    "trials.csv",
                    "val/curves.csv",
                    "test/metrics.json",
                    "test/per_image.csv",
                    "test/components.csv",
                    "history.csv",
                ]
                anchors = [
                    f'<a href="{escape(prefix + (sub / path).relative_to(out).as_posix())}">{escape(path)}</a>'
                    for path in paths
                    if (sub / path).is_file()
                ]
                artifacts.append(
                    f"<li>{escape(s['fold'])} {escape(s['method'])} · "
                    + " · ".join(anchors)
                    + "</li>"
                )
        if selected is None:
            artifacts = ["<li>Raw numerical files are retained on the run machine. All dashboard charts are included; gallery images are a memory-bounded subset.</li>"]
        states_html = "".join(
            "<tr>"
            + "".join(
                f"<td>{escape(str(s.get(k, '')))}</td>"
                for k in ("fold", "method", "status", "reason")
            )
            + "</tr>"
            for s in states
        )
        html = (
            template.replace("@@ROWS@@", safe_json(records))
            .replace("@@EXTRA@@", safe_json(extra_series(out, states)))
            .replace("@@STATUS@@", states_html)
            .replace("@@LINKS@@", " · ".join(links))
            .replace("@@PAIRED@@", paired_html)
            .replace("@@ARTIFACTS@@", "".join(artifacts))
            .replace("@@GALLERY@@", galleries)
            .replace("@@BUDGET@@", str(cfg["search"]["primary_fp"]))
            .replace("@@EVAL_CONNECTIVITY@@", escape(connectivity_note))
        )
        if selected is None:
            write_portable_report(out / "index.html", html, out)
        else:
            (out / selected / "report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--image-budget-mib", type=float, default=PORTABLE_IMAGE_MIB,
                   help="Maximum total Base64 PNG payload for index.html")
    p.add_argument("--decoded-budget-mib", type=float, default=PORTABLE_DECODED_MIB,
                   help="Maximum total estimated decoded RGBA bytes (MiB)")
    p.add_argument("--max-image-chips", type=int, default=PORTABLE_MAX_CHIPS,
                   help="Maximum number of embedded chips across folds")
    p.add_argument("--chip", default="", help="Embed only chips matching this sample/chip/lot/wafer/equipment/GT text")
    p.add_argument("--index-only", action="store_true", help="Regenerate only standalone index.html")
    grids = p.add_mutually_exclusive_group()
    grids.add_argument("--native-only", dest="native_only", action="store_true",
                       help="Embed native grid where complete (default); retain working grid if incomplete")
    grids.add_argument("--both-grids", dest="native_only", action="store_false",
                       help="Embed working and native grids; fewer chips may fit")
    p.set_defaults(native_only=True)
    args = p.parse_args()
    build_report(args.out, image_budget_mib=args.image_budget_mib,
                 decoded_budget_mib=args.decoded_budget_mib, max_image_chips=args.max_image_chips,
                 chip_query=args.chip, index_only=args.index_only, native_only=args.native_only)
