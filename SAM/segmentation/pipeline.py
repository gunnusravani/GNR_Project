"""End-to-end SAM + CLIP open-vocabulary segmentation (optional DINO object grouping)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import torch
import yaml
from PIL import Image

from segmentation.clip_image_encoder import CLIPImageEncoder
from segmentation.clip_text_encoder import BACKGROUND_CLASS, CLIPTextEncoder
from segmentation.dino_image_encoder import DINOImageEncoder
from segmentation.dino_mask_embedding import DINOMaskEmbedder
from segmentation.embedding_fusion import fuse_concat_l2
from segmentation.mask_embedding import MaskEmbedder
from segmentation.mask_grouping import group_masks_union_find
from segmentation.mask_refinement import MaskRefiner
from segmentation.object_formation import clusters_to_union_masks
from segmentation.sam_mask_generator import SAMMaskGenerator
from segmentation.similarity import SimilarityMatcher


class SegmentationPipeline:
    """Orchestrates SAM proposals, CLIP (and optional DINO object grouping), and refinement."""

    def __init__(
        self,
        config_path: str,
        *,
        object_grouping: Optional[bool] = None,
    ) -> None:
        """
        Args:
            object_grouping: If set, overrides ``object_grouping.enabled`` in YAML
                (useful for CLI without editing config).
        """
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg: Dict[str, Any] = yaml.safe_load(f)

        device = str(self.cfg.get("device", "cuda"))
        self.device = device

        sam_cfg = self.cfg["sam"]
        self._sam = SAMMaskGenerator(
            model_type=str(sam_cfg["model_type"]),
            checkpoint_path=str(sam_cfg["checkpoint"]),
            device=device,
        )

        clip_name = str(self.cfg["clip"]["model_name"])
        self._clip_image = CLIPImageEncoder(clip_name, device=device)
        self._clip_text = CLIPTextEncoder(clip_name, device=device)

        sw = self.cfg["sliding_window"]
        self._window_size = int(sw["size"])
        self._window_stride = int(sw["stride"])

        mcfg = self.cfg.get("mask", {})
        self._refiner = MaskRefiner(
            min_area=int(mcfg.get("min_area", 50)),
            morphological_closing=bool(mcfg.get("morphological_closing", False)),
            closing_iterations=int(mcfg.get("closing_iterations", 1)),
            gaussian_sigma=float(mcfg.get("gaussian_sigma", 0.0)),
        )

        emb = self.cfg.get("mask_embed", {})
        self._embed_erode = int(emb.get("erode_iterations", 0))
        self._embed_center_sigma = float(emb.get("center_weight_sigma_px", 0.0))

        sim = self.cfg.get("similarity", {})
        self._per_mask_demean = bool(sim.get("per_mask_demean", False))
        self._min_top1 = sim.get("min_top1_cosine", None)
        self._min_margin = sim.get("min_margin_cosine", None)

        og = self.cfg.get("object_grouping", {})
        yaml_og = bool(og.get("enabled", False))
        if object_grouping is not None:
            self._object_grouping = bool(object_grouping)
        else:
            self._object_grouping = yaml_og
        self._dino_encoder: DINOImageEncoder | None = None
        if self._object_grouping:
            dino_id = str(og.get("dino_model", "facebook/dinov2-base"))
            self._dino_encoder = DINOImageEncoder(dino_id, device=device)
        g = og.get("graph", {}) if self._object_grouping else {}
        self._g_min_cos = float(g.get("min_cosine", 0.82))
        self._g_max_dist = float(g.get("max_centroid_dist_px", 96.0))
        self._g_min_iou = float(g.get("min_pairwise_iou", 0.0))
        self._g_use_iou = bool(og.get("use_iou_gate", False))

    def _class_order(self, class_names: List[str]) -> List[str]:
        names = list(class_names)
        if BACKGROUND_CLASS not in names:
            names = names + [BACKGROUND_CLASS]
        return names

    def _sam_prediction_rows(
        self,
        class_order: List[str],
        labels_idx: List[int],
        scores_cpu: torch.Tensor,
        n: int,
    ) -> List[Dict[str, Any]]:
        return [
            {
                "label_idx": labels_idx[i],
                "label_name": class_order[labels_idx[i]],
                "score": float(scores_cpu[i, labels_idx[i]].item()),
            }
            for i in range(n)
        ]

    @torch.no_grad()
    def run(
        self,
        image: Union[Image.Image, Any],
        class_names: List[str],
    ) -> Dict[str, Any]:
        """
        SAM → CLIP dense features → (optional DINO + grouping) → similarity → refinement.

        When ``object_grouping.enabled`` is true, ``masks`` / ``labels`` / ``scores`` refer to
        merged **objects**; ``sam_predictions`` still reports per-SAM-mask CLIP-only decode.
        Return dict includes ``object_grouping_enabled`` (bool) for downstream viz / logging.
        """
        class_order = self._class_order(class_names)
        bg_idx = class_order.index(BACKGROUND_CLASS)
        sam_masks = self._sam.generate(image)

        feat_pack = self._clip_image.encode(
            image,
            window_size=self._window_size,
            stride=self._window_stride,
        )
        text_dict = self._clip_text.encode(class_order)
        text_stack = torch.stack([text_dict[n] for n in class_order], dim=0)

        if not self._object_grouping:
            mask_embeds = MaskEmbedder.compute(
                sam_masks,
                feat_pack,
                erode_iterations=self._embed_erode,
                center_weight_sigma_px=self._embed_center_sigma,
            )
            text_stack = text_stack.to(mask_embeds.device)
            scores = SimilarityMatcher.scores(mask_embeds, text_stack)
            labels_idx = SimilarityMatcher.decode(
                scores,
                background_index=bg_idx,
                per_mask_demean=self._per_mask_demean,
                min_top1_cosine=self._min_top1,
                min_margin_cosine=self._min_margin,
            )
            refined = self._refiner.refine(sam_masks, labels_idx, scores)
            label_names = [class_order[int(m["label"])] for m in refined]
            scores_cpu = scores.detach().cpu()
            sam_predictions = self._sam_prediction_rows(
                class_order, labels_idx, scores_cpu, len(sam_masks)
            )
            return {
                "masks": refined,
                "labels": label_names,
                "sam_masks": sam_masks,
                "sam_predictions": sam_predictions,
                "object_groups": [],
                "object_grouping_enabled": False,
                "class_order": class_order,
                "scores": scores_cpu,
            }

        clip_mask_embeds = MaskEmbedder.compute(
            sam_masks,
            feat_pack,
            erode_iterations=self._embed_erode,
            center_weight_sigma_px=self._embed_center_sigma,
        )
        text_stack = text_stack.to(clip_mask_embeds.device)
        scores_sam = SimilarityMatcher.scores(clip_mask_embeds, text_stack)
        labels_sam = SimilarityMatcher.decode(
            scores_sam,
            background_index=bg_idx,
            per_mask_demean=self._per_mask_demean,
            min_top1_cosine=self._min_top1,
            min_margin_cosine=self._min_margin,
        )
        scores_sam_cpu = scores_sam.detach().cpu()
        sam_predictions = self._sam_prediction_rows(
            class_order, labels_sam, scores_sam_cpu, len(sam_masks)
        )

        assert self._dino_encoder is not None
        dino_pack = self._dino_encoder.encode(image)
        dino_mask_embeds = DINOMaskEmbedder.compute(
            sam_masks,
            dino_pack,
            erode_iterations=self._embed_erode,
            center_weight_sigma_px=self._embed_center_sigma,
        ).to(clip_mask_embeds.device)

        fused = fuse_concat_l2(clip_mask_embeds, dino_mask_embeds)
        clusters = group_masks_union_find(
            fused,
            sam_masks,
            min_cosine=self._g_min_cos,
            max_centroid_dist_px=self._g_max_dist,
            min_pairwise_iou=self._g_min_iou,
            use_iou_gate=self._g_use_iou,
        )
        object_masks, object_groups = clusters_to_union_masks(sam_masks, clusters)

        obj_clip = MaskEmbedder.compute(
            object_masks,
            feat_pack,
            erode_iterations=self._embed_erode,
            center_weight_sigma_px=self._embed_center_sigma,
        )
        scores_obj = SimilarityMatcher.scores(obj_clip, text_stack)
        labels_obj = SimilarityMatcher.decode(
            scores_obj,
            background_index=bg_idx,
            per_mask_demean=self._per_mask_demean,
            min_top1_cosine=self._min_top1,
            min_margin_cosine=self._min_margin,
        )
        refined = self._refiner.refine(object_masks, labels_obj, scores_obj)
        label_names = [class_order[int(m["label"])] for m in refined]

        return {
            "masks": refined,
            "labels": label_names,
            "sam_masks": sam_masks,
            "sam_predictions": sam_predictions,
            "object_groups": object_groups,
            "object_grouping_enabled": True,
            "class_order": class_order,
            "scores": scores_obj.detach().cpu(),
        }
