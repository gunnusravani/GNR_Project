"""Merge mask clusters into object regions and SAM-style dicts."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def clusters_to_union_masks(
    sam_masks: List[Dict],
    clusters: List[List[int]],
) -> Tuple[List[Dict], List[List[int]]]:
    """
    Args:
        sam_masks: list of {"mask": HxW bool, "area": int, ...}
        clusters: each entry is list of indices into sam_masks

    Returns:
        object_masks: list of {"mask": bool HxW, "area": int, "member_indices": [...]}
        member_lists: same as clusters (echo for callers)
    """
    if not sam_masks:
        return [], []
    h, w = np.asarray(sam_masks[0]["mask"]).shape[:2]
    out: List[Dict] = []
    for memb in clusters:
        union = np.zeros((h, w), dtype=bool)
        for idx in memb:
            union |= np.asarray(sam_masks[idx]["mask"], dtype=bool)
        area = int(np.count_nonzero(union))
        out.append(
            {
                "mask": union.astype(bool),
                "area": area,
                "member_indices": list(memb),
            }
        )
    return out, clusters
