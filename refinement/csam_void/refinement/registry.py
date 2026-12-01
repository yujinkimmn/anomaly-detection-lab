from .methods.classical import Classical
from .methods.learning import CNN, Trees
from .methods.sam import SAM

NAMES = [
    "AD mask",
    "ROI hysteresis",
    "Expanded ROI hysteresis",
    "Adaptive contrast hysteresis",
    "Multi-scale white top-hat",
    "LoG seeded region growing",
    "Guided filter",
    "Seeded random walker",
    "Binary graph cut",
    "Soft prior fusion",
    "Pixel LightGBM",
    "Image-only CNN",
    "Image + AD CNN",
    "Image + AD + local features CNN",
    "Synthetic pretraining + fine-tuning",
    "Prompted SAM",
]
FACTORIES = [Classical] * 10 + [Trees, CNN, CNN, CNN, CNN, SAM]
REGISTRY = {
    f"S{i}": (name, factory) for i, (name, factory) in enumerate(zip(NAMES, FACTORIES))
}
LEARNED = {"S10", "S11", "S12", "S13", "S14"}
SWEEP = {"S6", "S7", "S9", *LEARNED}


def methods(value):
    groups = {
        "all": list(REGISTRY),
        "classical": list(REGISTRY)[:10],
        "learning": list(REGISTRY)[10:],
    }
    ids = groups.get(value, value.split(",")) if isinstance(value, str) else value
    if not ids or len(ids) != len(set(ids)) or set(ids) - REGISTRY.keys():
        raise ValueError(f"invalid, duplicate or unknown methods: {ids}")
    return ids
