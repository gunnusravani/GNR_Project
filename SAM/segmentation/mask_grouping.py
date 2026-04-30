"""Group SAM masks into object hypotheses via embedding + spatial (+ optional IoU) gates."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        if self.p[x] != x:
            self.p[x] = self.find(self.p[x])
        return self.p[x]

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1


def _centroids_xy(mask_list: List[Dict], h: int, w: int) -> np.ndarray:
    pts = np.zeros((len(mask_list), 2), dtype=np.float64)
    for i, item in enumerate(mask_list):
        m = np.asarray(item["mask"], dtype=bool)
        ys, xs = np.where(m)
        if ys.size == 0:
            pts[i] = (h / 2.0, w / 2.0)
        else:
            pts[i] = (float(xs.mean()), float(ys.mean()))
    return pts


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def group_masks_union_find(
    fused_embeds: torch.Tensor,
    mask_list: List[Dict],
    min_cosine: float,
    max_centroid_dist_px: float,
    min_pairwise_iou: float = 0.0,
    use_iou_gate: bool = False,
) -> List[List[int]]:
    """
    Link mask pairs that pass all active gates, then return connected components.

    Args:
        fused_embeds: (N, D) L2-normalized vectors (same device as tensor)
        mask_list: SAM-style dicts with "mask" (H, W) bool
        min_cosine: minimum cosine similarity to allow an edge
        max_centroid_dist_px: max Euclidean distance between centroids (x=col, y=row)
        min_pairwise_iou: when use_iou_gate, require IoU >= this
        use_iou_gate: if False, IoU is ignored for linking

    Returns:
        List of clusters; each cluster is a list of mask indices.
    """
    n = fused_embeds.shape[0]
    if n == 0:
        return []
    if len(mask_list) != n:
        raise ValueError("mask_list length must match fused_embeds batch.")

    h0 = w0 = None
    for item in mask_list:
        m = np.asarray(item["mask"], dtype=bool)
        hh, ww = m.shape[0], m.shape[1]
        if h0 is None:
            h0, w0 = hh, ww
        elif (hh, ww) != (h0, w0):
            raise ValueError("All masks must share shape.")

    centroids = _centroids_xy(mask_list, h0, w0)
    uf = UnionFind(n)
    emb = F.normalize(fused_embeds, dim=-1)

    for i in range(n):
        for j in range(i + 1, n):
            cos_ij = float((emb[i] * emb[j]).sum().item())
            if cos_ij < min_cosine:
                continue
            dx = centroids[i, 0] - centroids[j, 0]
            dy = centroids[i, 1] - centroids[j, 1]
            dist = float(np.hypot(dx, dy))
            if dist > max_centroid_dist_px:
                continue
            if use_iou_gate:
                mi = np.asarray(mask_list[i]["mask"], dtype=bool)
                mj = np.asarray(mask_list[j]["mask"], dtype=bool)
                if _binary_iou(mi, mj) < min_pairwise_iou:
                    continue
            uf.union(i, j)

    buckets: Dict[int, List[int]] = {}
    for i in range(n):
        r = uf.find(i)
        buckets.setdefault(r, []).append(i)
    return list(buckets.values())
