"""Preflight, isolated fitting, validation search, frozen evaluation and resumable local artifacts."""

import os
import platform
import re
import shutil
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module, metadata
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from .config import BASE
from .data import counts, discover, fold_entries, load_rows
from .features import contrast, fit_scales
from .io_utils import Blocked, dump, read_csv, read_json, sha, stable, table
from .methods.classical import Prediction, roi
from .metrics import EVALUATION_CONNECTIVITY, detail_metrics, native_prediction
from .registry import LEARNED, REGISTRY, SWEEP, methods
from .reporting import build_report, panel
from .selection import objective, operating, structures, thresholds
from .sam_weights import resolve_sam_checkpoint


@contextmanager
def method_determinism(method, cfg, log=lambda message: None):
    """Scope PyTorch global deterministic settings to a single method."""
    if method not in {"S11", "S12", "S13", "S14", "S15"}:
        yield
        return
    import torch

    policy = cfg["sam"].get("deterministic_policy", "warn_only") if method == "S15" else "strict"
    if policy not in ("strict", "warn_only"):
        raise ValueError("sam.deterministic_policy must be strict or warn_only")
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    log(f"{method} deterministic_policy={policy}; CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG', '<unset>')}")
    try:
        torch.use_deterministic_algorithms(True, warn_only=policy == "warn_only")
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn)


def preflight(m, parts, cfg, ctx, frozen):
    test, val, train = (parts[k] for k in ("test", "val", "train"))
    if m == "S14" and cfg["dataset"].get("processing_grid", "native") == "upsampled":
        raise Blocked("S14 synthetic provider requires native-grid processing; upsampled synthetic calibration is not validated")
    if not test:
        raise Blocked("no test images in selected data")
    fixed = (
        frozen
        or (
            m == "S1"
            and cfg.get("fixed_s1")
            and all(e.sample.pred_mask is not None for e in test + val)
        )
        or m == "S0"
        and all(e.sample.pred_mask is not None for e in test + val)
    )
    if not fixed and not any(e.gt is not None and e.gt.any() for e in val):
        raise Blocked(
            "validation requires positive pixel annotation; supply frozen-run for test-only evaluation"
        )
    if frozen and m == "S15":
        old = read_json(frozen.parent / "environment.json").get("sam_checkpoint_hash")
        ck = cfg["sam"].get("checkpoint")
        if not ck or not Path(ck).is_file() or sha(ck) != old:
            raise Blocked("SAM checkpoint differs from frozen run")
    if m in LEARNED and not frozen:
        if m != "S14" and not any(e.label == 1 and e.gt is not None for e in train):
            raise Blocked("no annotated positive training chip")
        if m == "S14" and not any(e.label == 0 and e.gt is not None for e in train):
            raise Blocked("no confirmed normal training parent")
    needed = test + val
    if m in LEARNED - {"S14"} and not frozen:
        needed += [e for e in train if e.gt is not None]
    for e in needed:
        s = e.sample
        has_map = s.normalized_map is not None or s.anomaly_map is not None
        if (
            m not in ("S0", "S1", "S2", "S3", "S4", "S5", "S11")
            and s.kind == "heatmap_lut"
            and not cfg["dataset"]["ad_output"]["allow_proxy"]
        ):
            raise Blocked("decoded heatmap benchmark requires explicit allow_proxy")
        if m in ("S0", "S1", "S2", "S3", "S4", "S5", "S15"):
            if s.pred_mask is None and not (
                has_map and (cfg["dataset"]["ad_output"]["allow_proxy"] or frozen)
            ):
                raise Blocked(
                    "requires AD mask/calibration or explicit proxy with a valid score map"
                )
        elif m != "S11" and not has_map:
            raise Blocked("missing continuous AD map on the fixed cohort: " + s.id)
        if (
            m in ("S10", "S11", "S12", "S13", "S14", "S15")
            and ctx["device"] == "unavailable"
            and m != "S10"
        ):
            raise Blocked("CUDA requested but unavailable")
    packages = {
        "S8": ["maxflow"],
        "S10": ["lightgbm"],
        "S15": ["torch", "segment_anything"],
    }
    for pkg in packages.get(m, ["torch"] if m in LEARNED else []):
        try:
            import_module(pkg)
        except (ImportError, OSError, RuntimeError) as exc:
            raise Blocked(f"{pkg} unavailable: {exc}") from exc
    if m == "S14" and not frozen:
        provider = cfg.get("provider", {})
        if not any(
            provider.get(k) and Path(provider[k]).is_file()
            for k in ("checkpoint", "triplets")
        ):
            raise Blocked(
                "missing local frozen AD provider or prior synthetic triplets"
            )
        if provider.get("checkpoint") and provider.get("sha256") != sha(
            provider["checkpoint"]
        ):
            raise Blocked("provider checksum mismatch")
        if provider.get("checkpoint") and {e.row["ad_run_id"] for e in train} != {
            provider.get("ad_run_id")
        }:
            raise Blocked("provider AD version differs from offline maps")
    if m == "S15":
        sam = cfg["sam"]
        if not sam.get("checkpoint") or not Path(sam["checkpoint"]).is_file():
            raise Blocked("SAM checkpoint missing; configure local sam.checkpoint")
        if sam.get("sha256") and sha(sam["checkpoint"]) != sam["sha256"]:
            raise Blocked("SAM checkpoint checksum mismatch")
    if frozen and not (frozen / m / "params.json").is_file():
        raise Blocked("missing fixed method parameters/checkpoint")


def fit_context(parts, cfg, ctx, frozen):
    calibration = read_json(frozen / "calibration.json") if frozen else {}
    val = [e.sample for e in parts["val"]]
    if not frozen:
        raw = [
            s.anomaly_map.ravel()[:: max(1, s.image.size // 8192)]
            for s in val
            if s.normalized_map is None and s.anomaly_map is not None
        ]
        calibration["raw_range"] = (
            np.percentile(np.concatenate(raw), [1, 99]).tolist() if raw else None
        )
        calibration["scales"] = fit_scales(val, cfg)
        calibration["proxy_threshold"] = None
    for entries in parts.values():
        for e in entries:
            s = e.sample
            if (
                s.normalized_map is None
                and s.anomaly_map is not None
                and calibration["raw_range"] is not None
            ):
                lo, hi = calibration["raw_range"]
                s.normalized_map = ((s.anomaly_map - lo) / max(1e-8, hi - lo)).clip(
                    0, 1
                )
    ctx.update(calibration)
    if not frozen and cfg["dataset"]["ad_output"]["allow_proxy"]:
        candidates = [
            e
            for e in parts["val"]
            if e.gt is not None and e.sample.normalized_map is not None
        ]
        if any(e.gt.any() for e in candidates):
            ts = thresholds([e.sample.normalized_map for e in candidates], cfg)
            trials = []
            for idx, t in enumerate(ts):
                preds = [
                    Prediction(e.sample.normalized_map, e.sample.normalized_map >= t)
                    for e in candidates
                ]
                trials.append(
                    dict(trial=idx, threshold=t, **objective(candidates, preds))
                )
            idx = operating(trials, cfg)[f"fp@{cfg['search']['primary_fp']:g}"]["trial"]
            calibration["proxy_threshold"] = ts[idx]
            table(ctx["fold_dir"] / "proxy_trials.csv", trials)
    ctx.update(calibration)
    dump(ctx["fold_dir"] / "calibration.json", calibration)
    if cfg["save_maps"]:
        decoded = ctx["fold_dir"] / "decoded"
        for entries in parts.values():
            for e in entries:
                s = e.sample
                if s.kind == "heatmap_lut" and s.anomaly_map is not None:
                    decoded.mkdir(exist_ok=True)
                    np.save(decoded / (s.id + "_lut_proxy.npy"), s.anomaly_map)
                    np.save(decoded / (s.id + "_fusion_prior.npy"), s.normalized_map)


def validate(pred, s):
    if (
        pred.score.shape != s.image.shape
        or pred.mask.shape != s.image.shape
        or pred.mask.dtype != bool
    ):
        raise ValueError("method violated working geometry/binary output contract")
    if not np.isfinite(pred.score).all():
        raise ValueError("nonfinite method score")
    return pred


def synchronize(ctx):
    if ctx["device"] == "cuda":
        import torch

        torch.cuda.synchronize()


def predict_timed(model, e, ctx):
    s = e.sample
    s.cache.clear()
    synchronize(ctx)
    start = time.perf_counter_ns()
    pred = validate(model.predict(s, ctx), s)
    synchronize(ctx)
    end = time.perf_counter_ns()
    # Repeat with the common feature cache warm for method-only timing.
    model.predict(s, ctx)
    synchronize(ctx)
    refine = (time.perf_counter_ns() - end) / 1e6
    elapsed = (end - start) / 1e6
    return pred, {
        "feature_refine_ms": elapsed,
        "method_ms": refine,
        "with_load_ms": elapsed + e.row["load_ms"],
    }


def train_and_select(m, parts, cfg, ctx, dest):
    factory = REGISTRY[m][1]
    trials, models = [], {}
    val = parts["val"]
    fixed = m == "S0" and all(
        e.sample.pred_mask is not None for e in val + parts["test"]
    )
    fixed_s1 = m == "S1" and bool(cfg.get("fixed_s1"))
    options = [cfg["fixed_s1"]] if fixed_s1 else structures(m, cfg)
    for i, p in enumerate(options):
        start = time.perf_counter()
        work = dest / "models" / str(i)
        work.mkdir(parents=True, exist_ok=True)
        try:
            if m == "S3" and p.get("contrast_quantiles"):
                values = []
                for e in val:
                    if e.gt is not None:
                        s = e.sample
                        score = np.maximum.reduce(
                            [contrast(s, w, p["floor"]) for w in p["windows"]]
                        )
                        local = score[roi(s, ctx, p["radius"])]
                        if local.size:
                            values.append(local[:: max(1, local.size // 8192)])
                if not values:
                    raise Blocked("empty validation ROI for local contrast quantiles")
                low, high = np.percentile(
                    np.concatenate(values), p["contrast_quantiles"]
                )
                p = dict(p, low=float(low), high=float(high))
            model = factory(m, p.copy())
            model.fit(parts["train"], val, cfg, dict(ctx, work=work))
            preds = [validate(model.predict(e.sample, ctx), e.sample) for e in val]
            ts = (
                thresholds(
                    [pr.score for e, pr in zip(val, preds) if e.gt is not None], cfg
                )
                if m in SWEEP
                else [None]
            )
            for t in ts:
                changed = preds
                if t is not None:
                    changed = [
                        Prediction(
                            pr.score,
                            pr.mask
                            if pr.diagnostics.get("seeds")
                            in ("no foreground seed", "foreground seeds only")
                            else (pr.score >= t)
                            if pr.roi is None
                            else ((pr.score >= t) & pr.roi),
                            pr.roi,
                        )
                        for pr in preds
                    ]
                trials.append(
                    dict(
                        trial=len(trials),
                        structure=i,
                        params=p if t is None else dict(p, threshold=t),
                        status="ok",
                        seed=cfg["seed"],
                        seconds=time.perf_counter() - start,
                        **objective(val, changed),
                    )
                )
            models[i] = model
        except Exception as exc:  # noqa: BLE001 - isolate backend trial errors
            trials.append(
                {
                    "trial": len(trials),
                    "structure": i,
                    "params": p,
                    "status": "failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "seconds": time.perf_counter() - start,
                }
            )
    table(dest / "trials.csv", trials)
    if not models:
        raise (
            Blocked(trials[0]["reason"])
            if trials and trials[0]["reason"].startswith("Blocked:")
            else RuntimeError("no successful trial: " + str(trials[:1]))
        )
    if fixed or fixed_s1 or m == "S0":
        valid = next(t for t in trials if t["status"] == "ok")
        feasible = (
            valid["fp_per_image"] is not None
            and valid["fp_per_image"] <= cfg["search"]["primary_fp"]
        )
        ops = {
            "fixed" if fixed or fixed_s1 else "proxy_frozen": {
                "trial": valid["trial"],
                "feasible": feasible,
            }
        }
    else:
        ops = operating(trials, cfg)
    for spec in ops.values():
        t = trials[spec["trial"]]
        spec.update(
            params=t["params"],
            structure=t["structure"],
            validation=t,
            tiny_fallback=t.get("tiny_count") == 0,
        )
    return ops, models


def evaluate_method(m, parts, cfg, ctx, dest, frozen):
    start = time.perf_counter()
    if frozen:
        saved = read_json(frozen / m / "params.json")
        ops, models = saved["operating_points"], {}
        if m in LEARNED:
            shutil.copytree(frozen / m / "models", dest / "models", dirs_exist_ok=True)
        for spec in ops.values():
            i = spec["structure"]
            if i not in models:
                model = REGISTRY[m][1](m, spec["params"].copy())
                if m in LEARNED:
                    model.load(dest / "models" / str(i), ctx)
                elif m == "S15":
                    model.fit([], [], cfg, ctx)
                models[i] = model
        table(dest / "trials.csv", [])
    else:
        ops, models = train_and_select(m, parts, cfg, ctx, dest)
    primary = saved["primary"] if frozen else f"fp@{cfg['search']['primary_fp']:g}"
    if primary not in ops:
        primary = next(iter(ops))
    all_eval = parts["val"] + parts["test"]
    proxy = any(
        e.sample.pred_mask is None and e.sample.kind == "heatmap_lut" for e in all_eval
    )
    baseline = (
        "heatmap_proxy"
        if proxy
        else (
            "score_proxy"
            if any(e.sample.pred_mask is None for e in all_eval)
            else "exact_ad_mask"
        )
    )
    params = {
        "method": m,
        "primary": primary,
        "operating_points": ops,
        "baseline_kind": baseline,
        "s1_reproduction": "S1-proxy: original team settings unverified",
        "selection": "validation only",
        "processing_grid": cfg["dataset"].get("processing_grid", "native"),
        "evaluation_grid": "native",
        "evaluation_connectivity": EVALUATION_CONNECTIVITY,
        "native_projection": "max score / any mask per native pixel" if cfg["dataset"].get("processing_grid") == "upsampled" else "identity",
        "seed": cfg["seed"],
        "training_mode": getattr(models[ops[primary]["structure"]], "mode", None),
        "deterministic_policy": (cfg["sam"].get("deterministic_policy", "warn_only") if m == "S15" else "strict" if m in {"S11", "S12", "S13", "S14"} else None),
    }
    params["score_semantics"] = {
        "S0": "binary AD/proxy mask",
        "S1": "intensity before ROI hysteresis",
        "S2": "intensity before expanded ROI hysteresis",
        "S3": "local robust Z before ROI hysteresis",
        "S4": "calibrated top-hat response before ROI hysteresis",
        "S5": "LoG seed response before growth",
        "S6": "guided AD score",
        "S7": "foreground hitting probability",
        "S8": "unary probability before min-cut",
        "S9": "weighted feature/prior fusion",
        "S15": "binary SAM mask",
    }.get(m, "classifier output before threshold")
    dump(dest / "params.json", params)
    dump(
        dest / "threshold.json",
        {
            "primary": primary,
            "operating_points": ops,
            "proxy_threshold": ctx["proxy_threshold"],
        },
    )
    best = dest / "models" / str(ops[primary]["structure"])
    if m in LEARNED:
        for p in best.iterdir():
            if p.is_file():
                shutil.copy2(p, dest / p.name)
    summaries = []
    for split in ("val", "test"):
        entries = parts[split]
        if not entries:
            continue
        sub = dest / split
        per_image, components, curves, metrics = [], [], [], {}
        evaluated = {}
        for op, spec in sorted(ops.items(), key=lambda item: item[0] != primary):
            key = spec["trial"]
            if key not in evaluated:
                model = models[spec["structure"]]
                model.p = spec["params"]
                validate(
                    model.predict(entries[0].sample, ctx), entries[0].sample
                )  # warmup
                timed = [predict_timed(model, e, ctx) for e in entries]
                predictions, latency = zip(*timed)
                met, rows, comps = detail_metrics(
                    entries,
                    predictions,
                    m in ("S0", "S15"),
                    cfg["bootstrap"],
                    cfg["seed"],
                )
                for k in latency[0]:
                    values = [d[k] for d in latency]
                    met[k + "_median"], met[k + "_p95"] = np.percentile(
                        values, [50, 95]
                    ).tolist()
                for row, lat in zip(rows, latency):
                    row.update(lat)
                for equipment, g in met["equipment"].items():
                    subset = [r for r in rows if r["equipment"] == equipment]
                    for k in latency[0]:
                        g[k + "_median"], g[k + "_p95"] = np.percentile(
                            [r[k] for r in subset], [50, 95]
                        ).tolist()
                if split == "test" and op == primary:
                    for e, pr in zip(entries, predictions):
                        panel(sub / "panels", e, pr, ctx)
                        if cfg["save_maps"]:
                            target = sub / "maps"
                            target.mkdir(exist_ok=True)
                            np.save(
                                target / (e.sample.id + "_score.npy"),
                                pr.score.astype(np.float32),
                            )
                            cv2.imencode(".png", pr.mask.astype(np.uint8) * 255)[
                                1
                            ].tofile(target / (e.sample.id + "_mask.png"))
                            if int(e.row.get("processing_scale", 1)) > 1:
                                native = native_prediction(e, pr)
                                np.save(target / (e.sample.id + "_native_score.npy"), native.score.astype(np.float32))
                                cv2.imencode(".png", native.mask.astype(np.uint8) * 255)[1].tofile(target / (e.sample.id + "_native_mask.png"))
                evaluated[key] = met, rows, comps
            met, rows, comps = evaluated[key]
            metrics[op] = met
            per_image.extend(dict(r, operating_point=op) for r in rows)
            components.extend(dict(c, operating_point=op) for c in comps)
            curves.append(
                {
                    "operating_point": op,
                    "source": "validation-fixed",
                    "feasible": spec["feasible"],
                    "fp_per_image": met["fp_per_image"],
                    "void_recall": met["void_recall"],
                    "dice": met["dice"],
                }
            )
            summaries.append(
                dict(
                    fold=ctx["fold"],
                    method=m,
                    name=REGISTRY[m][0],
                    split=split,
                    operating_point=op,
                    primary=op == primary,
                    status="ok",
                    reason="",
                    seed=cfg["seed"],
                    baseline_kind=baseline,
                    baseline_label="S1-proxy"
                    if m == "S1"
                    else "S0-proxy"
                    if m == "S0" and baseline != "exact_ad_mask"
                    else m,
                    lut=sorted({e.row.get("lut", "") for e in entries}),
                    scale=sorted({e.row.get("scale", "") for e in entries}),
                    ad_run_id=entries[0].row["ad_run_id"],
                    generalization=ctx["generalization"],
                    feasible=spec["feasible"],
                    **{
                        k: v
                        for k, v in met.items()
                        if k not in ("rootlot", "equipment", "sizes")
                    },
                )
            )
        dump(sub / "metrics.json", metrics)
        table(sub / "per_image.csv", per_image)
        table(
            sub / "components.csv",
            components,
            ["sample_id", "gt_id", "pred_id", "size", "outcome", "operating_point"],
        )
        if split == "val" and not frozen:
            search = read_csv(dest / "trials.csv")
            curves.extend(
                {
                    "source": "validation search",
                    "trial": t["trial"],
                    "fp_per_image": t.get("fp_per_image"),
                    "void_recall": t.get("void_recall"),
                    "dice": t.get("dice"),
                }
                for t in search
                if t["status"] == "ok"
            )
        table(sub / "curves.csv", curves)
    dump(dest / "summary.json", summaries)
    return {"status": "ok", "reason": "", "seconds": time.perf_counter() - start}


def execute(cfg, out, log):
    ids = methods(cfg["methods"])
    audit = []
    try:
        rows = discover(cfg, audit)
        if any(a["severity"] == "fatal" for a in audit):
            raise ValueError("ambiguous review/rootlot join; see audit.csv")
        if cfg.get("fixture_inventory"):
            inv = Path(cfg["fixture_inventory"])
            items = {
                str((inv.parent / p).resolve()): v for p, v in read_json(inv).items()
            }
            for r in rows:
                r["fixture_hash"] = items.get(r["image"], "")
        entries, hashes = load_rows(rows, cfg, audit)
    except Exception as exc:
        audit.append({"issue": str(exc), "severity": "fatal"})
        table(out / "audit.csv", audit)
        dump(out / "data_audit.json", audit)
        raise
    table(out / "audit.csv", audit, ["sample_id", "scope", "chip", "issue", "severity"])
    dump(out / "data_audit.json", dict(**counts(entries), issues=audit))
    table(out / "manifest.csv", rows)
    # Resolve only requested SAM weights, before hashing/config/environment receipts.
    # Copy the nested config so the resume dry-run cannot mutate its caller.
    cfg = dict(cfg, sam=dict(cfg["sam"]))
    sam_error = None
    if "S15" in ids:
        try:
            resolve_sam_checkpoint(cfg["sam"], log)
        except Blocked as exc:
            sam_error = str(exc)
            log(f"S15 blocked: {sam_error}")
    externals = [
        cfg.get("split_file"),
        cfg.get("manifest"),
        cfg.get("fixture_inventory"),
        cfg.get("ad_provider_config"),
        cfg["sam"].get("checkpoint"),
        cfg.get("provider", {}).get("checkpoint"),
        cfg.get("provider", {}).get("triplets"),
    ]
    lut = cfg["dataset"]["ad_output"]["colormap"]
    externals.extend([lut] if isinstance(lut, str) else lut)
    if cfg.get("provider", {}).get("triplets"):
        trip = Path(cfg["provider"]["triplets"])
        for row in read_csv(trip):
            externals.extend(
                trip.parent / row[k] for k in ("image", "mask", "normalized_map")
            )
    if cfg.get("frozen_run"):
        externals.extend(
            p
            for p in Path(cfg["frozen_run"]).rglob("*")
            if p.name
            in (
                "calibration.json",
                "params.json",
                "checkpoint.pt",
                "checkpoint.txt",
                "config.json",
                "split_audit.json",
            )
        )
    hashes.update({str(p): sha(p) for p in externals if p and Path(p).is_file()})
    source_hash = stable(
        {
            str(p.relative_to(BASE)): sha(p)
            for p in BASE.rglob("*.py")
            if ".venv" not in p.parts and p.is_relative_to(BASE / "refinement")
        }
    )
    fingerprint = {
        "data": hashes,
        "rows": stable([{k: v for k, v in r.items() if k != "load_ms"} for r in rows]),
        "config": stable(
            {k: v for k, v in cfg.items() if k not in ("resume", "preflight_only")}
        ),
        "code": source_hash,
    }
    if cfg.get("resume") and read_json(out / "input_fingerprints.json") != fingerprint:
        raise ValueError(
            "resume refused: input, implementation or configuration fingerprint changed"
        )
    dump(out / "input_fingerprints.json", fingerprint)
    dump(out / "config.json", cfg)
    available = {}
    for pkg in (
        "numpy",
        "scipy",
        "scikit-learn",
        "scikit-image",
        "Pillow",
        "opencv-python-headless",
        "PyMaxflow",
        "torch",
        "torchvision",
        "lightgbm",
        "segment-anything",
        "PyYAML",
        "matplotlib",
        "threadpoolctl",
    ):
        try:
            available[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            available[pkg] = None
    device = cfg["device"]
    gpu = None
    cuda = False
    if available["torch"]:
        try:
            import torch

            torch.set_num_threads(cfg["jobs"])
            cuda = torch.cuda.is_available()
            gpu = torch.cuda.get_device_name() if cuda else None
        except (ImportError, OSError, RuntimeError) as exc:
            log(f"optional torch runtime unavailable: {exc}")
    device = (
        ("cuda" if cuda else "cpu")
        if device == "auto"
        else ("unavailable" if device == "cuda" and not cuda else device)
    )
    dump(
        out / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "gpu": gpu,
            "device": device,
            "jobs": cfg["jobs"],
            "inference_batch": 1,
            "evaluation_connectivity": EVALUATION_CONNECTIVITY,
            "packages": available,
            "sam_commit": "6fdee8f2727f4506cfbbe553e23b895e27956588",
            "sam_license": "Apache-2.0",
            "sam_deterministic_policy": cfg["sam"].get("deterministic_policy", "warn_only"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "sam_checkpoint_hash": hashes.get(cfg["sam"].get("checkpoint")),
        },
    )
    equipment = sorted({e.row.get("equipment", "") for e in entries} - {""})
    held = cfg.get("holdout_equipment")
    held = ([held] if isinstance(held, str) else held) or equipment or ["unspecified"]
    folds = ([None] if cfg["protocol"] in ("both", "pooled") else []) + (
        held if cfg["protocol"] in ("both", "holdout") else []
    )
    plans, statuses, split_audit = {}, {}, {}
    for h in folds:
        fold = "pooled" if h is None else "holdout_" + h
        if not re.fullmatch(r"[\w.-]+", fold):
            raise ValueError("unsafe fold name")
        ctx = {
            "fold": fold,
            "fold_dir": out / fold,
            "device": device,
            "jobs": cfg["jobs"],
            "resources": {},
        }
        ctx["fold_dir"].mkdir(exist_ok=True)
        frozen = Path(cfg["frozen_run"]) / fold if cfg.get("frozen_run") else None
        try:
            parts = {
                k: [replace(e, sample=replace(e.sample, cache={})) for e in es]
                for k, es in fold_entries(entries, cfg, h).items()
            }
            provenance = cfg["dataset"].get("provenance", {})
            source_fold = next(
                (e.row["fold_id"] for es in parts.values() for e in es), fold
            )
            recorded = provenance.get(source_fold, {})
            prov = provenance.get(fold, recorded)
            test_lots = {e.row["rootlot"] for e in parts["test"]}
            known = all(
                k in prov
                for k in (
                    "train_rootlots",
                    "calibration_rootlots",
                    "checkpoint_sha256",
                    "ad_run_id",
                )
            )
            if known and not re.fullmatch(
                "[0-9a-fA-F]{64}", str(prov["checkpoint_sha256"])
            ):
                raise Blocked("AD provenance requires a SHA-256 checkpoint digest")
            if known and {e.row["ad_run_id"] for es in parts.values() for e in es} != {
                prov["ad_run_id"]
            }:
                raise Blocked("AD provenance version mismatch")
            used_lots = set()
            for source in (recorded, prov):
                used_lots.update(source.get("train_rootlots", []))
                used_lots.update(source.get("calibration_rootlots", []))
            if test_lots & used_lots:
                raise Blocked("AD training/calibration overlaps test rootlot")
            if cfg.get("require_ad_independence") and not known:
                raise Blocked("independent AD provenance unverified")
            ctx["generalization"] = (
                "documented AD split" if known else "exploratory: AD split unverified"
            )
            if frozen:
                previous = read_json(frozen.parent / "split_audit.json")[fold]
                if test_lots & set(
                    previous["train"]["rootlots"] + previous["val"]["rootlots"]
                ):
                    raise Blocked("test lot used to fit frozen model/threshold")
                old = read_json(frozen.parent / "config.json")["dataset"]
                for key in ("ad_model", "ad_output", "ad_run_id", "image_input", "processing_grid"):
                    default = {} if key == "image_input" else "native" if key == "processing_grid" else None
                    if old.get(key, default) != cfg["dataset"].get(key, default):
                        raise Blocked("frozen model AD encoding/version or processing grid differs")
            split_audit[fold] = {s: counts(es) for s, es in parts.items()}
            table(
                out / fold / "manifest.csv",
                [
                    dict(e.row, split=s, fold_id=fold)
                    for s, es in parts.items()
                    for e in es
                ],
            )
            if len(folds) == 1:
                shutil.copy2(out / fold / "manifest.csv", out / "manifest.csv")
            plans[fold] = (parts, ctx, frozen)
            error = None
        except Blocked as exc:
            error = str(exc)
        for m in ids:
            try:
                if error:
                    raise Blocked(error)
                if m == "S15" and sam_error:
                    raise Blocked(sam_error)
                preflight(m, parts, cfg, ctx, frozen)
                statuses[fold, m] = {"status": "ready", "reason": ""}
            except Blocked as exc:
                statuses[fold, m] = {"status": "blocked", "reason": str(exc)}
    dump(out / "split_audit.json", split_audit)
    invalid = any(a["severity"] == "error" for a in audit)
    stop = cfg["strict"] and (
        invalid or any(r["status"] == "blocked" for r in statuses.values())
    )
    summaries = []
    for fold in dict.fromkeys(k[0] for k in statuses):
        if fold in plans:
            parts, ctx, frozen = plans[fold]
            if (
                not stop
                and not cfg.get("preflight_only")
                and any(statuses[fold, m]["status"] == "ready" for m in ids)
            ):
                fit_context(parts, cfg, ctx, frozen)
        for m in ids:
            d = out / fold / m
            d.mkdir(parents=True, exist_ok=True)
            status = statuses[fold, m]
            log(f"{fold} {m} seed={cfg['seed']} {status['status']}")
            if status["status"] == "ready" and stop:
                status.update(
                    status="skipped",
                    reason="strict preflight stopped execution; see audit and blocked methods",
                )
            if status["status"] == "ready" and not cfg.get("preflight_only"):
                try:
                    prev = d / "status.json"
                    previous = (
                        read_json(prev) if cfg.get("resume") and prev.is_file() else {}
                    )
                    receipt = d / "artifacts.json"
                    intact = (
                        previous.get("status") == "ok"
                        and receipt.is_file()
                        and sha(receipt) == previous.get("artifact_digest")
                    )
                    if intact:
                        intact = all(
                            (d / name).is_file() and sha(d / name) == digest
                            for name, digest in read_json(receipt).items()
                        )
                    if intact:
                        status.update(previous)
                    else:
                        with method_determinism(m, cfg, log):
                            status.update(evaluate_method(m, parts, cfg, ctx, d, frozen))
                        dump(
                            receipt,
                            {
                                str(p.relative_to(d)): sha(p)
                                for p in d.rglob("*")
                                if p.is_file()
                                and p.name not in ("status.json", "artifacts.json")
                            },
                        )
                        status["artifact_digest"] = sha(receipt)
                    summaries.extend(read_json(d / "summary.json"))
                except Blocked as exc:
                    status.update(status="blocked", reason=str(exc))
                except Exception as exc:  # noqa: BLE001 - retain other method results
                    status.update(
                        status="failed", reason=f"{type(exc).__name__}: {exc}"
                    )
                    log(traceback.format_exc())
            dump(d / "status.json", status)
            if status["status"] != "ok":
                summaries.append(
                    dict(
                        fold=fold,
                        method=m,
                        name=REGISTRY[m][0],
                        split="",
                        operating_point="",
                        primary=True,
                        seed=cfg["seed"],
                        **status,
                    )
                )
            log(f"{fold} {m} {status['status']} {status['reason']}")
    state = [dict(fold=f, method=m, **s) for (f, m), s in statuses.items()]
    dump(out / "run_status.json", state)
    dump(out / "results.json", summaries)
    table(out / "summary.csv", summaries)
    dump(
        out / "selected.json",
        {
            f + "/" + m: read_json(out / f / m / "params.json")
            for (f, m), s in statuses.items()
            if s["status"] == "ok"
        },
    )
    build_report(out)
    return (
        1
        if invalid and stop
        else 2
        if any(s["status"] not in ("ok", "ready") for s in state)
        else 0
    )


def run(cfg, out):
    if cfg.get("resume"):
        if not (out / "input_fingerprints.json").is_file():
            raise ValueError("resume requires a fingerprinted run")
    else:
        out.mkdir(parents=True, exist_ok=False)
    # Advisory OS locks release on process death, so interrupted runs can resume.
    with (out / ".run.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("another process is writing this run") from exc
        return run_locked(cfg, out)


def run_locked(cfg, out):
    cv2.setNumThreads(cfg["jobs"])
    start = time.monotonic()
    # Audit a resume in a fresh directory before touching completed artifacts.
    if cfg.get("resume"):
        import tempfile

        with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
            check = Path(scratch)
            shutil.copy2(out / "input_fingerprints.json", check)
            execute(dict(cfg, preflight_only=True), check, lambda msg: None)
    with (
        (out / "run.log").open("a", encoding="utf-8") as stream,
        threadpool_limits(cfg["jobs"]),
    ):

        def log(msg):
            line = f"{time.monotonic() - start:.3f}s {msg}"
            print(line, flush=True)
            print(line, file=stream, flush=True)

        log("data discovery and preflight")
        try:
            result = execute(cfg, out, log)
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            if cfg.get("resume"):
                raise
            reason = f"common input/run failure: {exc}"
            log(reason)
            ids = methods(cfg["methods"])
            states = [
                {
                    "fold": "preflight",
                    "method": m,
                    "name": REGISTRY[m][0],
                    "seed": cfg["seed"],
                    "status": "blocked",
                    "reason": reason,
                }
                for m in ids
            ]
            dump(out / "config.json", cfg)
            dump(out / "run_status.json", states)
            dump(out / "results.json", states)
            table(out / "summary.csv", states)
            dump(out / "selected.json", {})
            build_report(out)
            return 1
        log(f"report complete; exit {result}")
        return result
