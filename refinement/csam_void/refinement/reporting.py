"""Build offline HTML from numerical artifacts. Gallery selection never feeds model selection."""

import argparse
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np

from .io_utils import Blocked, read_csv, read_json, table
from .methods.classical import roi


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
    chosen = list(
        dict.fromkeys(
            [min(ids) for ids in groups.values() if ids] + [r[0] for r in rows]
        )
    )[:limit]
    content = []
    for sid, r, cats in rows:
        if sid not in chosen:
            continue
        common = Path(fold) / "gallery" / sid

        def img(rel, label):
            if not (out / rel).is_file():
                return ""
            return f'<figure><figcaption>{escape(label)}</figcaption><img loading="lazy" src="{escape(prefix + rel.as_posix())}" alt="{escape(label)}"></figure>'

        panes = img(common / "original.png", "Original") + (
            img(common / "gt.png", "GT") or "<p>GT not annotated</p>"
        )
        for key, label in [
            ("heatmap", "Original color heatmap"),
            ("prior", "Decoded / calibrated prior"),
            ("ad_roi", "AD mask / ROI"),
        ]:
            panes += img(common / (key + ".png"), label)
        for m in methods:
            panes += img(
                Path(fold) / m / "test/panels" / (sid + ".png"),
                m
                + " score · mask"
                + (
                    " · TP/FP/FN"
                    if r["pixel_gt_status"] in ("annotated", "confirmed_empty")
                    else ""
                ),
            )
        content.append(
            f'<details><summary>{escape(sid)} · CSV {escape(r["gt_raw"])} · {escape(", ".join(cats))}</summary><div class="strip">{panes}</div></details>'
        )
    totals = " · ".join(f"{escape(k)} {len(v)}" for k, v in groups.items())
    return f"<h3>{escape(fold)}</h3><p>{totals}</p>" + "".join(content)


def build_report(out):
    out = Path(out)
    cfg = read_json(out / "config.json")
    summary = read_json(out / "results.json")
    status = read_json(out / "run_status.json")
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
                            "area_mae",
                            "centroid_median",
                            "normal_fp_per_image",
                            "defect_fp_per_image",
                            "fpn_alarm_rate",
                            "annotation_coverage",
                        )
                    },
                )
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
            .replace("@@STATUS@@", states_html)
            .replace("@@LINKS@@", " · ".join(links))
            .replace("@@PAIRED@@", paired_html)
            .replace("@@ARTIFACTS@@", "".join(artifacts))
            .replace("@@GALLERY@@", galleries)
            .replace("@@BUDGET@@", str(cfg["search"]["primary_fp"]))
        )
        (out / selected / "report.html" if selected else out / "index.html").write_text(
            html, encoding="utf-8"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    build_report(p.parse_args().out)
