"""Heuristic mask cleanup: area filter, overlap resolution, optional smoothing."""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import numpy as np
import torch
from scipy import ndimage


class MaskRefiner:
    """Post-process predicted masks using geometry + confidence."""

    def __init__(
        self,
        min_area: int = 50,
        morphological_closing: bool = False,
        closing_iterations: int = 1,
        gaussian_sigma: float = 0.0,
    ) -> None:
        self.min_area = int(min_area)
        self.morphological_closing = bool(morphological_closing)
        self.closing_iterations = int(closing_iterations)
        self.gaussian_sigma = float(gaussian_sigma)

    def refine(
        self,
        masks: List[Union[np.ndarray, Dict]],
        labels: List[int],
        scores: torch.Tensor,
    ) -> List[Dict]:
        """
        Args:
            masks: list of HxW bool (or dicts with "mask")
            labels: length N, class index per mask
            scores: (N, C) tensor of cosine similarities

        Returns:
            List of dicts: {"mask", "label", "confidence"}; optional ``member_indices`` (SAM
            indices) is preserved when present on input dicts (object-grouping path).
        """
        h, w = None, None
        clean: List[Tuple[np.ndarray, int, float, int]] = []
        for i, item in enumerate(masks):
            m = item["mask"] if isinstance(item, dict) else item
            m = np.asarray(m, dtype=bool)
            if h is None:
                h, w = m.shape[0], m.shape[1]
            elif m.shape != (h, w):
                raise ValueError("All masks must share the same shape.")
            area = int(np.count_nonzero(m))
            if area < self.min_area:
                continue
            conf = float(scores[i].max().item())
            clean.append((m, int(labels[i]), conf, i))

        if not clean:
            return []

        order = sorted(range(len(clean)), key=lambda k: clean[k][2], reverse=True)
        owner_label = np.full((h, w), -1, dtype=np.int32)
        owner_conf = np.zeros((h, w), dtype=np.float32)
        refined_masks: List[np.ndarray] = []
        refined_labels: List[int] = []
        refined_confs: List[float] = []
        refined_src: List[int] = []

        for k in order:
            m, lab, conf, src_i = clean[k]
            claim = m & ((owner_label < 0) | (conf > owner_conf))
            if not np.any(claim):
                continue
            owner_label[claim] = lab
            owner_conf[claim] = conf
            refined_masks.append(claim)
            refined_labels.append(lab)
            refined_confs.append(conf)
            refined_src.append(src_i)

        out: List[Dict] = []
        for m, lab, conf, src_i in zip(
            refined_masks, refined_labels, refined_confs, refined_src
        ):
            mm = self._maybe_smooth(m)
            row: Dict = {"mask": mm, "label": lab, "confidence": conf}
            src = masks[src_i] if isinstance(masks[src_i], dict) else None
            if src is not None and "member_indices" in src:
                row["member_indices"] = list(src["member_indices"])
            out.append(row)
        return out

    def _maybe_smooth(self, mask: np.ndarray) -> np.ndarray:
        m = mask.astype(np.float32)
        if self.gaussian_sigma > 0:
            m = ndimage.gaussian_filter(m, sigma=self.gaussian_sigma)
            m = m >= 0.5
        if self.morphological_closing:
            struct = np.ones((3, 3), dtype=bool)
            m = ndimage.binary_closing(m, structure=struct, iterations=self.closing_iterations)
        return m.astype(bool)
