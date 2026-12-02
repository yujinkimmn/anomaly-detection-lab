"""Resolve local or official SAM checkpoints before experiment fingerprinting."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .io_utils import Blocked, sha

OFFICIAL_WEIGHTS = {
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_h": "sam_vit_h_4b8939.pth",
}
BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything/"


def resolve_sam_checkpoint(sam, log=lambda message: None):
    """Mutate only the resolved SAM config; never silently replace explicit weights."""
    model_type = sam.get("model_type")
    if model_type not in OFFICIAL_WEIGHTS:
        raise Blocked(f"unsupported SAM model_type: {model_type}")
    explicit = sam.get("checkpoint")
    expected = sam.get("sha256")
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise Blocked(f"SAM checkpoint missing: {path}; check local sam.checkpoint")
        if expected and sha(path) != expected:
            raise Blocked("SAM checkpoint checksum mismatch")
        sam["checkpoint"] = str(path.resolve())
        return
    if not sam.get("pretrained", False):
        raise Blocked("SAM checkpoint missing; configure local sam.checkpoint or sam.pretrained")
    try:
        from torch import hub

        filename = OFFICIAL_WEIGHTS[model_type]
        path = Path(hub.get_dir()) / "checkpoints" / filename
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            log(f"S15 downloading official SAM {model_type} weights to {path}")
            # Publish only a complete file; failed downloads leave no cache entry.
            with TemporaryDirectory(dir=path.parent) as tmp:
                candidate = Path(tmp) / filename
                hub.download_url_to_file(
                    BASE_URL + filename, str(candidate),
                    hash_prefix=expected or None, progress=True,
                )
                if not candidate.is_file() or candidate.stat().st_size == 0:
                    raise Blocked("SAM download returned an empty checkpoint")
                if expected and sha(candidate) != expected:
                    raise Blocked("SAM checkpoint checksum mismatch")
                candidate.replace(path)
        else:
            log(f"S15 using cached SAM {model_type} weights: {path}")
        if path.stat().st_size == 0:
            raise Blocked("SAM cached checkpoint is empty; remove it or configure local sam.checkpoint")
        if expected and sha(path) != expected:
            raise Blocked("SAM checkpoint checksum mismatch")
        sam["checkpoint"] = str(path.resolve())
    except Blocked:
        raise
    except Exception as exc:
        # An optional external model must not abort unrelated methods.
        raise Blocked(
            f"SAM pretrained checkpoint unavailable: {type(exc).__name__}: {exc}; "
            "check network/cache or configure local sam.checkpoint"
        ) from exc
