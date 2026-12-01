"""Local SAM ViT box/point prompts. All prompt coordinates use native (x,y) pixels."""

import cv2
import numpy as np
from scipy import ndimage as ndi

from .classical import Prediction, neighborhood, roi


def prompts(component, domain, prior, margin):
    y, x = np.nonzero(component)
    h, w = domain.shape
    box = np.array(
        [
            max(0, x.min() - margin),
            max(0, y.min() - margin),
            min(w - 1, x.max() + margin),
            min(h - 1, y.max() + margin),
        ]
    )
    peak = np.argmax(prior[y, x])
    points, labels = [(x[peak], y[peak])], [1]
    for xx, yy in dict.fromkeys(
        [(box[0], box[1]), (box[2], box[3]), (box[0], box[3]), (box[2], box[1])]
    ):
        if not domain[yy, xx]:
            points.append((xx, yy))
            labels.append(0)
    if len(points) == 1 and not domain.all():
        by, bx = np.nonzero(~domain)
        nearest = np.argmin((by - y[peak]) ** 2 + (bx - x[peak]) ** 2)
        points.append((bx[nearest], by[nearest]))
        labels.append(0)
    return box, np.asarray(points), np.asarray(labels)


def inverse_binary(logits, threshold, side, resized_hw, native_hw):
    padded = cv2.resize(
        (logits > threshold).astype(np.uint8),
        (side, side),
        interpolation=cv2.INTER_NEAREST,
    )
    h, w = resized_hw
    return cv2.resize(
        padded[:h, :w], native_hw[::-1], interpolation=cv2.INTER_NEAREST
    ).astype(bool)


class SAM:
    def __init__(self, method, params):
        self.p = params

    def fit(self, train, val, cfg, ctx):
        from segment_anything import SamPredictor, sam_model_registry

        c = cfg["sam"]
        resources = ctx["resources"]
        if "sam" not in resources:
            model = sam_model_registry[c["model_type"]](checkpoint=c["checkpoint"])
            resources["sam"] = SamPredictor(model.to(ctx["device"]).eval())
        self.predictor = resources["sam"]
        self.mask_prompt = c.get("mask_prompt", False)

    def predict(self, s, ctx):
        domain = roi(s, ctx)
        labs, n = ndi.label(domain, neighborhood(8))
        mask = np.zeros_like(domain)
        if not n:
            return Prediction(mask.astype(np.float32), mask)
        gray = (s.image * 255).round().astype(np.uint8)
        self.predictor.set_image(np.repeat(gray[:, :, None], 3, axis=2))
        ih, iw = self.predictor.input_size
        side = self.predictor.model.image_encoder.img_size
        prior = s.normalized_map if s.normalized_map is not None else s.image
        for k in range(1, n + 1):
            component = labs == k
            box, points, labels = prompts(component, domain, prior, self.p["margin"])
            prompt = None
            if self.mask_prompt:
                full = np.zeros((side, side), np.float32)
                full[:ih, :iw] = cv2.resize(
                    component.astype(np.float32),
                    (iw, ih),
                    interpolation=cv2.INTER_NEAREST,
                )
                prompt = (
                    cv2.resize(full, (256, 256), interpolation=cv2.INTER_NEAREST) * 8
                    - 4
                )[None]
            _, confidence, logits = self.predictor.predict(
                point_coords=points,
                point_labels=labels,
                box=box,
                mask_input=prompt,
                multimask_output=True,
            )
            mask |= inverse_binary(
                logits[int(np.argmax(confidence))],
                self.predictor.model.mask_threshold,
                side,
                (ih, iw),
                s.image.shape,
            )
        return Prediction(mask.astype(np.float32), mask)
