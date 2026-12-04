"""Build offline HTML from numerical artifacts. Gallery selection never feeds model selection."""

import argparse
import base64
import json
import re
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
    for sid, r in first.items():
        if r["label"] == "1" and r["pixel_gt_status"] == "missing":
            cases["unannotated abnormal"].add(sid)
        if fold.startswith("holdout"):
            cases["holdout"].add(sid)
    return [
        (sid, first[sid], sorted(k for k, ids in cases.items() if sid in ids))
        for sid in sorted(first)
    ], cases


def gallery(out, fold, methods, limit, prefix):
    rows, groups = comparison(out, fold, methods)
    representatives = list(dict.fromkeys(min(ids) for ids in groups.values() if ids))
    rank = {sid: i for i, sid in enumerate(representatives)}
    rows.sort(key=lambda item: (rank.get(item[0], len(rank)), item[0]))
    manifest = out / fold / "manifest.csv"
    meta = {r.get("sample_id", r.get("id")): r for r in read_csv(manifest)} if manifest.is_file() else {}
    content = []
    first_available = None
    image_count = 0
    chips_with_images = 0
    missing_count = 0
    for sid, r, cats in rows:
        before = image_count
        common = Path(fold) / "gallery" / sid
        m = meta.get(sid, {})
        chip = m.get("chip") or sid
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
            for method in methods:
                has_gt = (out / base / "gt.png").is_file()
                rel = Path(fold) / method / ("test/native_panels" if native else "test/panels") / (sid + ".png")
                method_html += img(rel, method + " · score / mask" + (" / TP-FP-FN" if has_gt else ""),
                                   3 if has_gt else 2, method, required=True)
            return (
                f'<div class="paired-grid" data-grid="{grid_kind}">'
                '<div class="common-grid"><h5>Fixed reference</h5>' + common_html + '</div>'
                '<div class="method-side"><div class="method-nav"><strong>Selected methods</strong>'
                '<button type="button" class="method-prev" aria-label="Scroll methods left">←</button>'
                '<button type="button" class="method-next" aria-label="Scroll methods right">→</button></div>'
                '<div class="method-grid" tabindex="0" aria-label="Method comparison, scroll horizontally">'
                + method_html + '</div><p class="no-methods note" hidden>No methods selected.</p></div></div>'
                + (f'<details class="reference-extra" data-grid="{grid_kind}"><summary>Additional AD references</summary>'
                   '<div class="extra-grid">' + extra_html + '</div></details>' if extra_html else "")
            )

        search = " ".join([sid, chip, r.get("rootlot", ""), r.get("equipment", ""), r["gt_raw"], m.get("wafer", "")])
        native_html = ('<h4>Native evaluation grid (max score / OR mask)</h4>' + grid(True)) if native_available else (
            '<p class="note">Native panels unavailable for this saved run; rerun to generate them.</p>' if scale > 1 else "")
        working_title = 'Native evaluation grid (working = native)' if m.get('processing_scale') == '1' and not native_available else 'Working grid'
        working_html = grid()
        available = image_count > before
        opened = available and chips_with_images == 0
        chips_with_images += int(available)
        if opened:
            first_available = len(content)
        content.append(
            f'<details class="chip-case" data-search="{escape(search)}" data-categories="{escape("|".join(cats))}" '
            f'data-equipment="{escape(r.get("equipment", ""))}" data-gt="{escape(r["gt_raw"])}"'
            + (" open>" if opened else ">") +
            f'<summary>{escape(chip)} · {escape(sid)} · CSV {escape(r["gt_raw"])} · {escape(", ".join(cats))}</summary>'
            '<div class="case-body"><p class="note">Click any Original to center a synchronized crop. '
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
    if not methods:
        diagnostic += '<p class="missing-image">No successful methods in this fold. See Execution status; no evaluated test panels are available.</p>'
    elif not rows:
        diagnostic += '<p class="missing-image">No primary test rows found for successful methods. Check test/per_image.csv and params.json.</p>'
    elif not image_count:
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
            + diagnostic + f'<p>{totals}</p><label>Chip / lot / equipment / GT <input class="chip-search" type="search"></label>'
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
    pattern = re.compile(r'(<img loading="lazy" data-panes="\d+" (?:src|data-src)=")([^"]+)(")')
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


def build_report(out):
    out = Path(out)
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
    for selected in [None, *folds]:
        prefix = "../" if selected else ""
        targets = [selected] if selected else folds
        records = [r for r in all_rows if r["fold"] in targets]
        states = [s for s in status if s["fold"] in targets]
        galleries = "".join(
            gallery(
                out,
                f,
                [s["method"] for s in states if s["fold"] == f and s["status"] == "ok"],
                cfg["gallery_limit"],
                prefix,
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
            links = ['<span>Standalone report · all gallery PNGs embedded · raw CSV/JSON files remain in the run directory.</span>']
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
            artifacts = ["<li>Raw numerical files are retained on the run machine. All dashboard charts and gallery images are included in this HTML.</li>"]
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
    build_report(p.parse_args().out)
