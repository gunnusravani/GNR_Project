"""Cosine similarity between mask embeddings and text prototypes."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F


class SimilarityMatcher:
    """Mask-level scoring and label decoding (optional abstention to background)."""

    @staticmethod
    @torch.no_grad()
    def scores(mask_embeds: torch.Tensor, text_embeds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mask_embeds: (N, D)
            text_embeds: (C, D), row order must match label indices

        Returns:
            (N, C) cosine similarities in [-1, 1].
        """
        m = F.normalize(mask_embeds, dim=-1)
        t = F.normalize(text_embeds, dim=-1)
        return m @ t.t()

    @staticmethod
    @torch.no_grad()
    def match(mask_embeds: torch.Tensor, text_embeds: torch.Tensor) -> List[int]:
        s = SimilarityMatcher.scores(mask_embeds, text_embeds)
        idx = s.argmax(dim=-1).tolist()
        return [int(x) for x in idx]

    @staticmethod
    @torch.no_grad()
    def decode(
        scores: torch.Tensor,
        background_index: int,
        per_mask_demean: bool = False,
        min_top1_cosine: Optional[float] = None,
        min_margin_cosine: Optional[float] = None,
    ) -> List[int]:
        """
        Assign a class index per mask with optional abstention to ``background_index``.

        - ``per_mask_demean``: subtract row mean (per mask) before top1 / margin checks and
          argmax, reducing shared global offsets across classes.
        - ``min_top1_cosine``: if set, abstain when best similarity is below this threshold.
        - ``min_margin_cosine``: if set, abstain when (top1 - top2) is below this margin.

        Abstention uses ``background_index`` (caller must ensure it is valid).
        """
        s = scores
        if per_mask_demean:
            s = s - s.mean(dim=1, keepdim=True)
        n, c = s.shape
        if c < 2:
            topk = torch.topk(s, k=1, dim=-1)
            vals = topk.values[:, 0]
            ind = topk.indices[:, 0]
            margin = torch.full((n,), float("inf"), device=s.device, dtype=s.dtype)
        else:
            topk = torch.topk(s, k=2, dim=-1)
            vals = topk.values[:, 0]
            ind = topk.indices[:, 0]
            margin = topk.values[:, 0] - topk.values[:, 1]
        out: List[int] = []
        for i in range(n):
            idx = int(ind[i].item())
            if min_top1_cosine is not None and float(vals[i].item()) < float(min_top1_cosine):
                idx = background_index
            elif min_margin_cosine is not None and float(margin[i].item()) < float(
                min_margin_cosine
            ):
                idx = background_index
            out.append(idx)
        return out
