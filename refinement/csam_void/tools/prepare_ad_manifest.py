"""Translate PaDiM exports using physical source row IDs, image paths and split audit."""

import argparse
import sys
from pathlib import Path, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refinement.config import resolve
from refinement.data import discover
from refinement.io_utils import read_csv, read_json, stable, table


def convert(
    source,
    experiment,
    audit_file,
    mapping=None,
    rootlots=None,
    fold="pooled",
    run_id=None,
):
    source, experiment = Path(source).resolve(), Path(experiment).resolve()
    mapping, rootlots = mapping or {}, rootlots or {}

    def mapped(s):
        for old, new in mapping.items():
            path_type = PureWindowsPath if "\\" in old else Path
            p, prefix = path_type(s), path_type(old)
            if p.is_relative_to(prefix):
                return (Path(new) / Path(*p.relative_to(prefix).parts)).resolve()
        return (source.parent / s).resolve()

    splits = read_json(audit_file)
    rows = read_csv(source)
    out = []
    used = set()
    for split, members in splits.items():
        scores = (
            read_csv(experiment / split / "scores.csv")
            if split in ("val", "test")
            else []
        )
        by_id = {r["id"]: r for r in scores}
        if len(by_id) != len(scores) or (
            split in ("val", "test") and by_id.keys() != {str(r["id"]) for r in members}
        ):
            raise ValueError("scores.csv ID set differs from split audit")
        for member in members:
            rid = str(member["id"])
            if rid in used or not 2 <= int(rid) < len(rows) + 2:
                raise ValueError("duplicate or unknown physical row ID")
            used.add(rid)
            r = rows[int(rid) - 2]
            image = mapped(r["image"])
            if ("train" if r["split"] == "ref" else r["split"]) != split:
                raise ValueError("manifest split mismatch")
            for record in [member] + ([by_id[rid]] if rid in by_id else []):
                if (
                    mapped(record["image"]) != image
                    or any(
                        str(record[k]) != str(r[k])
                        for k in ("lot", "equipment", "label")
                    )
                    or str(record.get("wafer", ""))
                    != r.get("wafer", r.get("wafer_id", ""))
                ):
                    raise ValueError(
                        f"AD metadata/path mismatch for physical row {rid}"
                    )

            def artifact(suffix, directory=experiment / split, sample_id=rid):
                p = directory / (sample_id + suffix)
                return str(p) if p.is_file() else ""

            out.append(
                {
                    "sample_id": stable([str(image)])[:24],
                    "fold_id": fold,
                    "ad_run_id": run_id or experiment.name,
                    "rootlot": rootlots.get(r["lot"], r["lot"]),
                    "lot_dir": r["lot"],
                    "wafer": r.get("wafer", r.get("wafer_id", "")),
                    "chip": image.name,
                    "mask_completeness": "complete",
                    "capture_resolution_um": r.get("capture_resolution_um", ""),
                    "equipment": r["equipment"],
                    "image": str(image),
                    "mask": str(mapped(r["mask"])) if r["mask"] else "",
                    "split": split,
                    "label": r["label"],
                    "gt_raw": {"1": "abnormal", "0": "normal", "-1": "unknown"}[
                        r["label"]
                    ],
                    "map_kind": "raw_npy",
                    "anomaly_map": artifact(".npy"),
                    "normalized_map": artifact("_normalized.npy"),
                    "legacy_export": "1",
                    "calibration": str(experiment / "threshold.json"),
                    "scale": "global_confirmed",
                    "ad_image_prediction": by_id.get(rid, {}).get("prediction", ""),
                }
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path)
    p.add_argument("--experiment", type=Path)
    p.add_argument("--split-audit", type=Path)
    p.add_argument("--root-mapping", type=Path)
    p.add_argument("--rootlot-mapping", type=Path)
    p.add_argument("--fold", default="pooled")
    p.add_argument("--ad-run-id")
    p.add_argument(
        "--config",
        type=Path,
        help="Discover a root/paths dataset instead of importing an AD export",
    )
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists")
    if a.config:
        cfg, _ = resolve(["--config", str(a.config), "--out", str(a.out.parent)])
        audit = []
        rows = discover(cfg, audit)
        table(a.out.with_suffix(".audit.csv"), audit)
    else:
        if not all((a.source, a.experiment, a.split_audit)):
            p.error("--source, --experiment and --split-audit required")
        rows = convert(
            a.source,
            a.experiment,
            a.split_audit,
            read_json(a.root_mapping) if a.root_mapping else {},
            read_json(a.rootlot_mapping) if a.rootlot_mapping else {},
            a.fold,
            a.ad_run_id,
        )
    table(a.out, rows)
