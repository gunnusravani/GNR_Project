"""Binary mask helpers."""

from __future__ import annotations

from typing import List

import numpy as np


def mask_area(mask: np.ndarray) -> int:
    """Count True pixels in a boolean mask."""
    return int(np.count_nonzero(mask))


def to_bool_hw(mask: np.ndarray) -> np.ndarray:
    """Ensure HxW boolean."""
    m = np.asarray(mask)
    if m.dtype != bool:
        m = m.astype(bool)
    return m


def resize_mask_nearest(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize boolean mask with nearest-neighbor (PIL)."""
    from PIL import Image

    m = to_bool_hw(mask).astype(np.uint8) * 255
    out = Image.fromarray(m, mode="L").resize((width, height), resample=Image.NEAREST)
    return np.asarray(out) > 127


def list_masks_from_dicts(mask_dicts: List[dict]) -> List[np.ndarray]:
    """Extract boolean masks from SAM-style dicts."""
    return [to_bool_hw(d["mask"]) for d in mask_dicts]
