"""Local, frozen TorchScript provider. Input 1x1xHxW float [0,1], output native calibrated map."""

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .data import Entry, Sample, binary, float_map, gray, relative_rank
from .io_utils import Blocked, read_csv, sha, stable


def implant(image, rng, index):
    h, w = image.shape
    y, x = rng.integers(h), rng.integers(w)
    yy, xx = np.ogrid[:h, :w]
    radius = [0, 1, max(2, min(h, w) // 8)][index % 3]
    support = (yy - y) ** 2 + (xx - x) ** 2 <= radius**2 * (
        1 + rng.uniform(-0.35, 0.35, image.shape)
    )
    contrast = rng.uniform(0.15, 0.55)
    sigma = rng.uniform(0.3, 1.0)
    # GT is the insertion support before the PSF. Preserve native bright structures.
    background = (
        image
        + rng.uniform(-0.03, 0.03)
        + np.linspace(0, rng.uniform(-0.04, 0.04), w)[None, :]
    )
    inserted = (
        background + contrast * ndi.gaussian_filter(support.astype(float), sigma)
    ).clip(0, 1)
    return (
        inserted.astype(np.float32),
        support,
        {"radius": radius, "contrast": contrast, "psf_sigma": sigma},
    )


def generate(train, cfg, ctx):
    import torch

    provider = cfg.get("provider") or {}
    parents = {e.sample.id: e for e in train if e.label == 0 and e.gt is not None}
    if not parents:
        raise Blocked("S14 needs confirmed normal training parents")
    triples = []
    history = []
    if provider.get("triplets"):
        path = Path(provider["triplets"])
        for row in read_csv(path):
            parent = parents.get(row["parent_id"])
            if (
                not parent
                or row["rootlot"] != parent.row["rootlot"]
                or row["ad_run_id"] != parent.row["ad_run_id"]
            ):
                raise Blocked("synthetic triplet provenance or parent split mismatch")
            if not row.get("provider_hash") or row["provider_hash"] != provider.get(
                "sha256"
            ):
                raise Blocked("synthetic triplet provider hash mismatch")
            arr = gray(path.parent / row["image"])
            img = arr.astype(np.float32) / np.iinfo(arr.dtype).max
            gt = binary(path.parent / row["mask"])
            a = float_map(path.parent / row["normalized_map"])
            if (
                img.shape != parent.sample.image.shape
                or img.shape != gt.shape
                or img.shape != a.shape
                or a.min() < 0
                or a.max() > 1
            ):
                raise ValueError("invalid synthetic triplet geometry/scale")
            triples.append(
                Entry(
                    parent.row,
                    Sample(stable(row), img, None, a, None, "synthetic_export"),
                    int(gt.any()),
                    gt,
                )
            )
            history.append(row)
    else:
        model_path = provider.get("checkpoint")
        if not model_path or not Path(model_path).is_file():
            raise Blocked(
                "S14 requires a frozen local AD TorchScript checkpoint or synthetic triplet export"
            )
        digest = sha(model_path)
        if digest != provider.get("sha256") or {
            e.row["ad_run_id"] for e in parents.values()
        } != {provider.get("ad_run_id")}:
            raise Blocked("frozen provider checkpoint hash/AD version mismatch")
        if provider.get("fixture_only") and not all(
            e.row.get("fixture_hash") == sha(e.row["image"]) for e in parents.values()
        ):
            raise Blocked(
                "fixture provider requires the generated synthetic input inventory"
            )
        model = torch.jit.load(model_path, map_location=ctx["device"]).eval()
        rng = np.random.default_rng(cfg["seed"])
        with torch.inference_mode():
            for parent in parents.values():
                for k in range(cfg["training"]["synthetic_per_normal"]):
                    img, gt, params = implant(parent.sample.image, rng, k)
                    a = (
                        model(torch.from_numpy(img)[None, None].to(ctx["device"]))
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    if (
                        a.shape != (1, 1, *img.shape)
                        or not np.isfinite(a).all()
                        or a.min() < 0
                        or a.max() > 1
                    ):
                        raise ValueError(
                            "provider must return calibrated finite 1x1xHxW [0,1]"
                        )
                    prior = a[0, 0].astype(np.float32)
                    if provider.get("output_space", "fusion") == "pre_lut":
                        bins = provider["lut_size"]
                        if bins < 2:
                            raise ValueError("lut_size must be at least two")
                        prior = np.floor(prior * (bins - 1)) / (bins - 1)
                        if (
                            cfg["dataset"]["ad_output"]["normalization"]
                            != "global_confirmed"
                        ):
                            prior = relative_rank(prior)
                    elif provider.get("output_space", "fusion") != "fusion":
                        raise ValueError(
                            "provider output_space must be fusion or pre_lut"
                        )
                    sid = stable([parent.sample.id, k, cfg["seed"]])
                    triples.append(
                        Entry(
                            parent.row,
                            Sample(sid, img, None, prior, None, "provider"),
                            1,
                            gt,
                        )
                    )
                    history.append(
                        dict(
                            parent_id=parent.sample.id,
                            rootlot=parent.row["rootlot"],
                            sample_id=sid,
                            provider_hash=digest,
                            seed=cfg["seed"],
                            label_policy="pre-PSF insertion support",
                            **params,
                        )
                    )
    if not triples:
        raise Blocked("empty synthetic export")
    return triples, history
