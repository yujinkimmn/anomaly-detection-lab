import argparse
from copy import deepcopy
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parents[1]


def merge(base, overlay):
    out = deepcopy(base)
    for key, value in overlay.items():
        out[key] = (
            merge(out[key], value)
            if isinstance(value, dict) and isinstance(out.get(key), dict)
            else value
        )
    return out


def resolve(argv=None):
    p = argparse.ArgumentParser(
        description="Run native-grid CSAM void refinement experiments"
    )
    p.add_argument("--config", type=Path)
    p.add_argument("--out", required=True, type=Path)
    for name in [
        "methods",
        "holdout-equipment",
        "ad-model",
        "ad-provider-config",
        "sam-checkpoint",
        "manifest",
        "data-root",
        "split-file",
        "frozen-run",
        "heatmap-colormap",
    ]:
        p.add_argument("--" + name)
    for name in ["dataset-path", "lot", "wafer", "capture-resolution"]:
        p.add_argument("--" + name, action="append")
    for name in ["seed", "jobs"]:
        p.add_argument("--" + name, type=int)
    p.add_argument("--protocol", choices=["pooled", "holdout", "both"])
    p.add_argument("--device", choices=["cpu", "cuda", "auto"])
    p.add_argument(
        "--ad-output-kind",
        choices=["heatmap_lut", "raw_npy", "normalized_npy", "score_png", "binary_mask", "visualization"],
    )
    p.add_argument("--processing-grid", choices=["native", "upsampled"])
    p.add_argument("--image-input-kind", choices=["png", "float_npy"])
    p.add_argument("--image-template")
    p.add_argument("--image-scale", type=int)
    p.add_argument("--ad-spatial-scale", type=int)
    p.add_argument("--ad-threshold", type=float)
    p.add_argument(
        "--ad-normalization",
        choices=["unknown", "global_confirmed", "per_image_confirmed"],
    )
    p.add_argument("--ad-comparison", choices=[">", ">="])
    p.add_argument("--masks-complete", action="store_true", default=None)
    for name in ["save-maps", "allow-heatmap-proxy", "resume", "preflight-only"]:
        p.add_argument("--" + name, action="store_true", default=None)
    strict = p.add_mutually_exclusive_group()
    strict.add_argument("--strict", dest="strict", action="store_true", default=None)
    strict.add_argument(
        "--allow-partial", dest="strict", action="store_false", default=None
    )
    a = vars(p.parse_args(argv))
    path, out = a.pop("config"), a.pop("out").resolve()
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    cfg = merge(yaml.safe_load((BASE / "configs/default.yaml").read_text()), doc or {})
    base = path.resolve().parent if path else Path.cwd()
    ds = cfg["dataset"]

    def absolute(value):
        return str((base / value).resolve())

    if ds.get("root"):
        ds["root"] = absolute(ds["root"])
    if ds.get("paths"):
        ds["paths"] = [absolute(v) for v in ds["paths"]]
    for k in (
        "split_file",
        "manifest",
        "frozen_run",
        "ad_provider_config",
        "fixture_inventory",
    ):
        if cfg.get(k):
            cfg[k] = absolute(cfg[k])
    if cfg["sam"].get("checkpoint"):
        cfg["sam"]["checkpoint"] = absolute(cfg["sam"]["checkpoint"])
    for key in ("checkpoint", "triplets"):
        if cfg.get("provider", {}).get(key):
            cfg["provider"][key] = absolute(cfg["provider"][key])
    if sum(bool(a[k]) for k in ("manifest", "dataset_path", "data_root")) > 1:
        raise ValueError("choose one input mode")
    if any(a[k] for k in ("manifest", "dataset_path", "data_root")):
        ds.pop("root", None)
        ds.pop("paths", None)
        cfg.pop("manifest", None)
    ds_keys = {
        "data_root": "root",
        "dataset_path": "paths",
        "lot": "lots",
        "wafer": "wafers",
        "capture_resolution": "capture_resolutions",
        "ad_model": "ad_model",
        "processing_grid": "processing_grid",
    }
    opt_keys = {
        "ad_output_kind": "kind",
        "heatmap_colormap": "colormap",
        "ad_threshold": "threshold",
        "ad_normalization": "normalization",
        "ad_comparison": "comparison",
        "allow_heatmap_proxy": "allow_proxy",
        "ad_spatial_scale": "spatial_scale",
    }
    image_keys = {"image_input_kind": "kind", "image_template": "template", "image_scale": "scale"}
    for k, v in a.items():
        if v is None:
            continue
        if k in ds_keys:
            ds[ds_keys[k]] = v
        elif k in opt_keys:
            ds["ad_output"][opt_keys[k]] = v
        elif k in image_keys:
            ds.setdefault("image_input", {})[image_keys[k]] = v
        elif k == "masks_complete":
            ds["gt_policy"]["masks_complete"] = v
        elif k == "sam_checkpoint":
            cfg["sam"]["checkpoint"] = str(Path(v).resolve())
        else:
            cfg[k] = v
    if cfg.get("manifest") and (ds.get("root") or ds.get("paths")):
        raise ValueError("manifest and root/path modes are mutually exclusive")
    image_input = ds.get("image_input", {})
    image_kind = image_input.get("kind", "png")
    image_scale = image_input.get("scale", 1)
    ad_scale = ds["ad_output"].get("spatial_scale", 1)
    ad_kind = ds["ad_output"]["kind"]
    grid = ds.get("processing_grid", "native")
    if image_kind not in ("png", "float_npy") or grid not in ("native", "upsampled"):
        raise ValueError("invalid image_input.kind or processing_grid")
    if any(type(s) is not int or s < 1 for s in (image_scale, ad_scale)):
        raise ValueError("image/ad spatial scales must be positive integers")
    if image_kind == "png" and image_scale != 1:
        raise ValueError("PNG input requires image scale 1")
    if image_kind == "float_npy" and not cfg.get("manifest") and not image_input.get("template"):
        raise ValueError("float_npy requires dataset.image_input.template")
    if image_kind == "float_npy" and not cfg.get("manifest") and not any(
        token in image_input["template"] for token in ("{stem}", "{chip}")
    ):
        raise ValueError("float_npy image template requires {stem} or {chip}")
    native_shape = image_input.get("native_shape")
    if native_shape is not None and (
        not isinstance(native_shape, (list, tuple)) or len(native_shape) != 2
        or any(type(n) is not int or n < 1 for n in native_shape)
    ):
        raise ValueError("image_input.native_shape must be [H, W] positive integers")
    if ds.get("gt_mask_template") and not any(
        token in ds["gt_mask_template"] for token in ("{stem}", "{chip}")
    ):
        raise ValueError("gt_mask_template requires {stem} or {chip}")
    if ad_scale != 1 and ad_kind != "normalized_npy":
        raise ValueError("AD spatial_scale is supported for normalized_npy only")
    if ad_kind == "normalized_npy" and any(ds["ad_output"].get(k) for k in ("raw_template", "normalized_map_template", "calibration_template", "geometry_template")):
        raise ValueError("normalized_npy expects a single full-field normalized AD map; remove raw/normalized/calibration/geometry templates")
    if grid == "upsampled" and (image_kind != "float_npy" or image_scale <= 1 or ad_kind != "normalized_npy" or ad_scale != image_scale):
        raise ValueError("upsampled grid requires float_npy image and normalized_npy AD map with matching scales > 1")
    if cfg.get("ad_provider_config"):
        prov_path = Path(cfg["ad_provider_config"]).resolve()
        cfg["provider"] = yaml.safe_load(prov_path.read_text(encoding="utf-8"))
        for k in ("checkpoint", "triplets"):
            if cfg["provider"].get(k):
                cfg["provider"][k] = str(
                    (prov_path.parent / cfg["provider"][k]).resolve()
                )
    lut = ds["ad_output"].get("colormap")

    def local_lut(v):
        return v if v in ("opencv_jet", "matplotlib_jet") else absolute(v)

    ds["ad_output"]["colormap"] = (
        [local_lut(v) for v in lut] if isinstance(lut, list) else local_lut(lut)
    )
    if cfg["protocol"] not in ("pooled", "holdout", "both") or cfg["device"] not in (
        "cpu",
        "cuda",
        "auto",
    ):
        raise ValueError("invalid protocol or device")
    if (
        cfg["training"]["epochs"] < 1
        or cfg["training"]["batch"] < 1
        or cfg["training"]["patience"] < 1
    ):
        raise ValueError("training epochs, batch and patience must be positive")
    if (
        not 0 <= ds["ad_output"].get("max_outside_fraction", 0) < 1
        or ds["ad_output"].get("tolerance", 0) < 0
    ):
        raise ValueError("invalid LUT tolerance or outside fraction")
    if cfg["jobs"] < 1 or cfg["search"]["budget"] < 1 or cfg["training"]["trials"] < 1:
        raise ValueError("jobs and search budgets must be positive")
    return cfg, out
