"""Evaluation metrics (placeholder structure for future mIoU / pixel accuracy)."""

from __future__ import annotations

from typing import Any, Dict, Optional

class SegmentationEvaluator:
    """Compare predicted masks to a dense ground-truth label map."""

    def __init__(self, num_classes: Optional[int] = None) -> None:
        self.num_classes = num_classes

    def miou(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        ignore_index: Optional[int] = None,
    ) -> float:
        """
        Mean Intersection-over-Union (not implemented).

        Args:
            pred: (H, W) integer labels
            gt: (H, W) integer labels
            ignore_index: optional label to ignore in both maps
        """
        raise NotImplementedError("mIoU will be implemented in a future revision.")

    def pixel_accuracy(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        ignore_index: Optional[int] = None,
    ) -> float:
        """Per-pixel accuracy (not implemented)."""
        raise NotImplementedError("Pixel accuracy will be implemented in a future revision.")

    def summarize(self, pred: np.ndarray, gt: np.ndarray) -> Dict[str, Any]:
        """Reserved hook for batched evaluation summaries."""
        return {"status": "not_implemented"}
