"""CLIP-aligned mask embeddings (pools projected CLIP patch grid inside each mask)."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F

from segmentation.mask_feature_pool import pool_mask_features


class MaskEmbedder:
    """Aggregate CLIP dense features inside each SAM mask."""

    @staticmethod
    @torch.no_grad()
    def compute(
        mask_list: List[Dict],
        feature_map: Dict,
        erode_iterations: int = 0,
        center_weight_sigma_px: float = 0.0,
    ) -> torch.Tensor:
        """
        Args:
            mask_list: list of dicts with bool "mask" (H, W)
            feature_map: CLIPImageEncoder.encode() dict with "features" (Hf, Wf, D), "orig_size"

        Returns:
            (N, D) L2-normalized tensor.
        """
        feats = feature_map["features"]
        orig = feature_map["orig_size"]
        stacked = pool_mask_features(
            mask_list,
            feats,
            orig,
            erode_iterations=erode_iterations,
            center_weight_sigma_px=center_weight_sigma_px,
        )
        return F.normalize(stacked, dim=-1)
