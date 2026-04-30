"""Pool DINO patch grid inside each SAM mask."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F

from segmentation.mask_feature_pool import pool_mask_features


class DINOMaskEmbedder:
    """DINOv2 dense features aggregated per mask (L2-normalized)."""

    @staticmethod
    @torch.no_grad()
    def compute(
        mask_list: List[Dict],
        dino_feature_map: Dict,
        erode_iterations: int = 0,
        center_weight_sigma_px: float = 0.0,
    ) -> torch.Tensor:
        feats = dino_feature_map["features"]
        orig = dino_feature_map["orig_size"]
        stacked = pool_mask_features(
            mask_list,
            feats,
            orig,
            erode_iterations=erode_iterations,
            center_weight_sigma_px=center_weight_sigma_px,
        )
        return F.normalize(stacked, dim=-1)
