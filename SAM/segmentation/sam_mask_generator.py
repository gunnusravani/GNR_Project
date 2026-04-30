"""SAM-based mask proposal generation (geometry only, no labels)."""

from __future__ import annotations

from typing import Dict, List, Union

import numpy as np
import torch
from PIL import Image

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry


def resolve_sam_model_type(model_type: str) -> str:
    """
    Map flexible config strings to segment_anything registry keys.

    Segment Anything ships vit_b, vit_l, vit_h (plus optional ``default`` → ViT-H).

    Accepted examples:
        ``vit_b``, ``vit-b``, ``ViT-B``, ``b``, ``base``, ``small`` → ``vit_b``
        ``vit_l``, ``vit-l``, ``l``, ``large``, ``m``, ``medium`` → ``vit_l``
        ``vit_h``, ``vit-h``, ``h``, ``huge`` → ``vit_h``
        ``vitb``, ``vitl``, ``vith`` (no underscore) → matching ViT variant

    You must pair ``model_type`` with the matching official checkpoint file.
    """
    raw = model_type.strip().lower().replace("-", "_").replace(" ", "")
    if raw == "vitb":
        raw = "vit_b"
    elif raw == "vitl":
        raw = "vit_l"
    elif raw == "vith":
        raw = "vit_h"

    aliases = {
        "b": "vit_b",
        "base": "vit_b",
        "small": "vit_b",
        "m": "vit_l",
        "medium": "vit_l",
        "l": "vit_l",
        "large": "vit_l",
        "h": "vit_h",
        "huge": "vit_h",
    }
    if raw in aliases:
        key = aliases[raw]
    elif raw in sam_model_registry:
        key = raw
    else:
        known = sorted(k for k in sam_model_registry.keys() if k != "default")
        raise ValueError(
            f"Unknown SAM model_type {model_type!r}. "
            f"Use vit_b / vit_l / vit_h or short aliases b, m|l, h. "
            f"Registry keys: {known}."
        )

    if key not in sam_model_registry:
        raise ValueError(f"Resolved SAM key {key!r} is not in sam_model_registry.")
    return key


class SAMMaskGenerator:
    """Loads Segment Anything and produces binary masks."""

    def __init__(
        self,
        model_type: str = "vit_h",
        checkpoint_path: str = "",
        device: str = "cuda",
    ) -> None:
        if not checkpoint_path:
            raise ValueError("SAM requires checkpoint_path in config (sam.checkpoint).")
        self.device = device
        self.model_type = resolve_sam_model_type(model_type)
        sam = sam_model_registry[self.model_type](checkpoint=checkpoint_path)
        sam.to(device=device)
        sam.eval()
        self._generator = SamAutomaticMaskGenerator(sam)

    def _to_rgb_uint8(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        if isinstance(image, Image.Image):
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    def generate(self, image: Union[np.ndarray, Image.Image]) -> List[Dict]:
        """
        Run SAM automatic mask generation.

        Returns:
            List of dicts with keys:
                "mask": (H, W) bool
                "area": int
        """
        rgb = self._to_rgb_uint8(image)
        with torch.no_grad():
            sam_out = self._generator.generate(rgb)
        results: List[Dict] = []
        for item in sam_out:
            m = item["segmentation"]
            results.append(
                {
                    "mask": np.asarray(m, dtype=bool),
                    "area": int(np.count_nonzero(m)),
                }
            )
        return results
