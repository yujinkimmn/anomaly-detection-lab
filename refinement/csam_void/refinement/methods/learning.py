"""Pixel LightGBM and full-resolution residual CNN ablations with validation stopping."""

import time
from copy import deepcopy

import numpy as np

from ..features import channels
from ..io_utils import Blocked, table
from ..providers import generate
from .classical import Prediction


def labeled(entries):
    return [e for e in entries if e.gt is not None]


def class_weight(entries, cap):
    positive = sum(e.gt.sum() for e in entries)
    if not positive:
        raise Blocked("no annotated positive training pixels")
    return min(cap, max(1.0, (sum(e.gt.size for e in entries) - positive) / positive))


class Trees:
    def __init__(self, method, params):
        self.p = params
        self.booster = None

    def fit(self, train, val, cfg, ctx):
        import lightgbm as lgb

        train, val = labeled(train), labeled(val)
        t = cfg["training"]
        weight = class_weight(train, t["weight_cap"])
        rng = np.random.default_rng(cfg["seed"])

        def dataset(entries, sample):
            features, targets = [], []
            for e in entries:
                x = channels(e.sample, ctx, "S10").reshape(8, -1).T
                y = e.gt.ravel()
                if sample:
                    # Stratify so that sporadic single-pixel positives survive sampling.
                    cap = t["pixels_per_image"]
                    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
                    pos = rng.choice(
                        pos, min(len(pos), max(1, cap // 2)), replace=False
                    )
                    neg = rng.choice(neg, min(len(neg), cap - len(pos)), replace=False)
                    ix = np.r_[pos, neg]
                    x, y = x[ix], y[ix]
                features.append(x)
                targets.append(y)
            return np.concatenate(features), np.concatenate(targets)

        x, y = dataset(train, True)
        xv, yv = dataset(val, False)
        hist = {}
        tr = lgb.Dataset(x, label=y.astype(int))
        va = lgb.Dataset(xv, label=yv.astype(int), reference=tr)
        self.booster = lgb.train(
            {
                "objective": "binary",
                "metric": "binary_logloss",
                "verbosity": -1,
                "num_threads": cfg["jobs"],
                "seed": cfg["seed"],
                "deterministic": True,
                "force_col_wise": True,
                "scale_pos_weight": weight,
                "num_leaves": self.p["leaves"],
                "min_data_in_leaf": 5,
            },
            tr,
            num_boost_round=t["trees"],
            valid_sets=[tr, va],
            valid_names=["train", "val"],
            callbacks=[
                lgb.early_stopping(t["patience"], verbose=False),
                lgb.record_evaluation(hist),
            ],
        )
        table(
            ctx["work"] / "history.csv",
            [
                {"iteration": i + 1, "train_loss": a, "val_loss": b}
                for i, (a, b) in enumerate(
                    zip(hist["train"]["binary_logloss"], hist["val"]["binary_logloss"])
                )
            ],
        )
        self.booster.save_model(str(ctx["work"] / "checkpoint.txt"))

    def load(self, path, ctx):
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=str(path / "checkpoint.txt"))

    def predict(self, s, ctx):
        x = channels(s, ctx, "S10")
        score = (
            self.booster.predict(x.reshape(x.shape[0], -1).T, num_threads=ctx["jobs"])
            .reshape(s.image.shape)
            .astype(np.float32)
        )
        return Prediction(score, score >= self.p.get("threshold", 0.5))


def network(inputs, width, blocks):
    from torch import nn

    class Residual(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
                nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1),
            )

        def forward(self, x):
            return (x + self.conv(x)).relu()

    return nn.Sequential(
        nn.Conv2d(inputs, width, 3, padding=1),
        nn.ReLU(),
        *(Residual([1, 2, 4][i % 3]) for i in range(blocks)),
        nn.Conv2d(width, 1, 1),
    )


class CNN:
    def __init__(self, method, params):
        self.method, self.p = method, params
        self.input_method = "S12" if method == "S14" else method

    def fit(self, train, val, cfg, ctx):
        import torch
        import torch.nn.functional as F

        t = cfg["training"]
        torch.manual_seed(cfg["seed"])
        torch.use_deterministic_algorithms(True)
        self.blocks = t["blocks"]
        self.model = network(
            {"S11": 1, "S12": 2, "S13": 5}[self.input_method],
            self.p["hidden"],
            self.blocks,
        ).to(ctx["device"])
        real, valid = labeled(train), labeled(val)
        if self.method == "S14":
            real = [e for e in real if e.sample.normalized_map is not None]
        stages = []
        if self.method == "S14":
            synthetic, provenance = generate(train, cfg, ctx)
            table(ctx["work"] / "synthetic.csv", provenance)
            stages.append(
                ("synthetic_pretrain", synthetic + [e for e in real if e.label == 0])
            )
        if any(e.label == 1 for e in real):
            stages.append(("fine_tune" if stages else "train", real))
        elif not stages:
            raise Blocked("no positive pixel GT in training split")
        history = []
        rng = np.random.default_rng(cfg["seed"])
        for stage, data in stages:
            opt = torch.optim.AdamW(self.model.parameters(), lr=t["lr"])
            w = torch.tensor(
                class_weight(data, t["weight_cap"]),
                dtype=torch.float32,
                device=ctx["device"],
            )
            best, stale, state = float("inf"), 0, None

            def loss(e, pos_weight=w):
                x = torch.from_numpy(channels(e.sample, ctx, self.input_method))[
                    None
                ].to(ctx["device"])
                y = torch.from_numpy(e.gt.astype(np.float32))[None, None].to(
                    ctx["device"]
                )
                logits = self.model(x)
                prob = logits.sigmoid()
                dice = (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1)
                combined = F.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=pos_weight
                ) + (1 - dice)
                return combined, dice

            for epoch in range(t["epochs"]):
                start = time.perf_counter()
                self.model.train()
                losses = []
                order = rng.permutation(len(data))
                for j in range(0, len(order), t["batch"]):
                    batch = order[j : j + t["batch"]]
                    opt.zero_grad()
                    # Gradient accumulation supports mixed native shapes without padding labels.
                    for k in batch:
                        item, _ = loss(data[k])
                        (item / len(batch)).backward()
                        losses.append(item.item())
                    opt.step()
                self.model.eval()
                with torch.inference_mode():
                    stats = [tuple(value.item() for value in loss(e)) for e in valid]
                    vl, soft_dice = np.mean(stats, axis=0).tolist()
                history.append(
                    {
                        "stage": stage,
                        "epoch": epoch + 1,
                        "train_loss": np.mean(losses),
                        "val_loss": vl,
                        "val_soft_dice": soft_dice,
                        "seconds": time.perf_counter() - start,
                    }
                )
                if vl < best:
                    best, stale, state = vl, 0, deepcopy(self.model.state_dict())
                else:
                    stale += 1
                    if stale >= t["patience"]:
                        break
            if state is None:
                raise ValueError("no finite validation checkpoint")
            self.model.load_state_dict(state)
        self.model.eval()
        table(ctx["work"] / "history.csv", history)
        torch.save(
            {
                "state": self.model.state_dict(),
                "blocks": self.blocks,
                "hidden": self.p["hidden"],
                "input_method": self.input_method,
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "stages": [name for name, _ in stages],
                "seed": cfg["seed"],
            },
            ctx["work"] / "checkpoint.pt",
        )
        self.mode = (
            "synthetic_only"
            if len(stages) == 1 and self.method == "S14"
            else stages[-1][0]
        )

    def load(self, path, ctx):
        import torch

        ck = torch.load(
            path / "checkpoint.pt", map_location=ctx["device"], weights_only=True
        )
        self.model = network(
            {"S11": 1, "S12": 2, "S13": 5}[self.input_method],
            ck["hidden"],
            ck["blocks"],
        ).to(ctx["device"])
        self.model.load_state_dict(ck["state"])
        self.model.eval()

    def predict(self, s, ctx):
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(channels(s, ctx, self.input_method))[None].to(
                ctx["device"]
            )
            score = self.model(x).sigmoid()[0, 0].cpu().numpy()
        return Prediction(score, score >= self.p.get("threshold", 0.5))
