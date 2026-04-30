"""Spatial pooling of dense (H', W', D) features inside SAM masks (modality-agnostic)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import ndimage


def _prepare_mask(
    mask: np.ndarray,
    h0: int,
    w0: int,
    erode_iterations: int,
) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if m.shape != (h0, w0):
        raise ValueError("Mask spatial size must match orig_size.")
    if erode_iterations > 0:
        struct = np.ones((3, 3), dtype=bool)
        shrunk = ndimage.binary_erosion(m, structure=struct, iterations=erode_iterations)
        if np.any(shrunk):
            m = shrunk
    return m


@torch.no_grad()
def pool_mask_features(
    mask_list: List[Dict],
    features: torch.Tensor,
    orig_size: Tuple[int, int],
    erode_iterations: int = 0,
    center_weight_sigma_px: float = 0.0,
) -> torch.Tensor:
    """
    Mean- or center-weighted pool of ``features`` (Hf, Wf, D) over each mask region.

    Pixel (y,x) in original image maps to grid cell
    (floor(y * Hf / H0), floor(x * Wf / W0)).

    Returns:
        (N, D) tensor (not L2-normalized).
    """
    h0, w0 = orig_size
    if features.dim() != 3:
        raise ValueError("features must be (Hf, Wf, D)")
    hf, wf, d = features.shape
    device = features.device
    feats_flat = features.reshape(hf * wf, d)

    out_rows: List[torch.Tensor] = []
    for item in mask_list:
        m = _prepare_mask(item["mask"], h0, w0, erode_iterations)
        ys, xs = np.where(m)
        if ys.size == 0:
            out_rows.append(torch.zeros(d, device=device, dtype=features.dtype))
            continue
        j = torch.from_numpy(
            np.clip((ys.astype(np.float64) * hf / h0).astype(np.int64), 0, hf - 1)
        ).to(device)
        i = torch.from_numpy(
            np.clip((xs.astype(np.float64) * wf / w0).astype(np.int64), 0, wf - 1)
        ).to(device)
        idx = j * wf + i
        patch_feats = feats_flat[idx]
        if center_weight_sigma_px and center_weight_sigma_px > 0.0:
            cy = float(ys.mean())
            cx = float(xs.mean())
            sig2 = 2.0 * (center_weight_sigma_px**2)
            w_np = np.exp(-(((ys - cy) ** 2 + (xs - cx) ** 2) / sig2)).astype(np.float64)
            w = torch.from_numpy(w_np).to(device=device, dtype=patch_feats.dtype)
            w = w / (w.sum() + 1e-8)
            pooled = (patch_feats * w.unsqueeze(-1)).sum(dim=0)
        else:
            pooled = patch_feats.mean(dim=0)
        out_rows.append(pooled)

    return torch.stack(out_rows, dim=0)
