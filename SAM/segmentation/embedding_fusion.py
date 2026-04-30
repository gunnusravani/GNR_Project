"""Fuse CLIP and DINO mask-level vectors for grouping (no training)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def fuse_concat_l2(clip_embeds: torch.Tensor, dino_embeds: torch.Tensor) -> torch.Tensor:
    """
    L2-normalize each branch, concatenate, then L2-normalize the joint vector.

    Args:
        clip_embeds: (N, Dc)
        dino_embeds: (N, Dd)

    Returns:
        (N, Dc + Dd) L2-normalized.
    """
    c = F.normalize(clip_embeds, dim=-1)
    d = F.normalize(dino_embeds, dim=-1)
    joint = torch.cat([c, d], dim=-1)
    return F.normalize(joint, dim=-1)
