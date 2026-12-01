"""Deterministic invented lots, review labels and pure color heatmaps. Never read user data."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refinement.config import BASE
from refinement.io_utils import dump, sha, table


def write_png(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", arr)[1].tofile(path)


def make(destination, provider=True, seed=17):
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    cfg = yaml.safe_load((BASE / "configs/smoke.yaml").read_text())
    equip, split, inventory, rootlots = {}, {}, {}, {}
    # Three splits with two independent equipment groups each, plus a shared lot alias.
    for index in range(7):
        lot = f"DEMO-{index}"
        group = f"{index % 6 + 1:05d}"
        rootlots[lot] = group
        split[group] = ["train", "train", "val", "val", "test", "test"][index % 6]
        equip[lot] = "demo-B" if index % 2 else "demo-A"
        if index == 6:
            equip[lot] = "demo-B"
        cap = (
            dest
            / "captures"
            / lot
            / ("02" if index == 6 else "01")
            / ("50" if index == 6 else "100")
        )
        rows = []
        for n, label in enumerate(
            ["normal", "abnormal", "abnormal", "abnormal", "normal", "ambiguous", "fpn"]
        ):
            chip = f"chip_X{n:03d}_Y001.png"
            shape = (24, 32)
            image = rng.normal(0.24, 0.025, shape)
            image[:, 3:5] += 0.18
            truth = np.zeros(shape, bool)
            if n in (1, 2, 3):
                truth[7, 11] = True
                if n == 2:
                    truth[12:18, 16:22] = True
                    truth[3:5, 25] = True
                image[truth] += 0.54
            score = (np.maximum(image - 0.28, 0) * 1.7).clip(0, 1)
            if n == 2:
                score = np.roll(score, 1, axis=1)
            if n == 4:
                score[:] = 0
            dtype = np.uint16 if index % 2 else np.uint8
            orig = cap / "target" / chip
            write_png(orig, (image.clip(0, 1) * np.iinfo(dtype).max).astype(dtype))
            inventory[str(orig.relative_to(dest))] = sha(orig)
            write_png(
                cap / "results_demoAD/images/target/proc" / chip,
                cv2.applyColorMap((score * 255).astype(np.uint8), cv2.COLORMAP_JET),
            )
            if n in (1, 2):
                write_png(cap / "review/masks" / chip, truth.astype(np.uint8) * 255)
            rows.append(
                {"rootlot": group, "wafer": cap.parent.name, "chip": chip, "gt": label}
            )
        table(cap / "review/gt.csv", rows)
    cfg["dataset"] = {
        "root": "captures",
        "ad_model": "demoAD",
        "equipment_map": equip,
        "rootlot_map": rootlots,
        "gt_policy": {"masks_complete": True},
        "split": {"mapping": split},
        "ad_output": {
            "kind": "heatmap_lut",
            "normalization": "unknown",
            "allow_proxy": True,
        },
    }
    cfg["fixture_inventory"] = "fixture.json"
    dump(dest / "fixture.json", inventory)
    if provider:
        import torch

        class DemoAD(torch.nn.Module):
            def forward(self, x):
                return torch.clamp(torch.relu(x - 0.28) * 1.7, 0, 1)

        checkpoint = dest / "fixture-ad.pt"
        torch.jit.trace(DemoAD(), torch.zeros(1, 1, 24, 32)).save(str(checkpoint))
        cfg["provider"] = {
            "checkpoint": checkpoint.name,
            "sha256": sha(checkpoint),
            "fixture_only": True,
            "ad_run_id": "demoAD",
            "output_space": "pre_lut",
            "lut_size": 256,
        }
    (dest / "dataset.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    return dest / "dataset.yaml"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--without-provider", action="store_true")
    a = p.parse_args()
    print(make(a.out, not a.without_provider))
