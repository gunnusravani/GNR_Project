"""Dense DINOv2 patch features for a single image (inference only)."""

from __future__ import annotations

from typing import Dict, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model


class DINOImageEncoder:
    """Extract patch tokens (no CLS / registers) on one forward pass at model resolution."""

    def __init__(self, model_id: str = "facebook/dinov2-base", device: str = "cuda") -> None:
        self.device = device
        self.model_id = model_id
        self._processor = AutoImageProcessor.from_pretrained(model_id)
        self._model = Dinov2Model.from_pretrained(model_id).to(device)
        self._model.eval()
        self.patch_size = int(self._model.config.patch_size)

    def _to_rgb_uint8(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        if isinstance(image, Image.Image):
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    @torch.no_grad()
    def encode(self, image: Union[np.ndarray, Image.Image]) -> Dict:
        """
        Returns:
            Dict with:
                "features": (H', W', D) tensor on device (patch grid)
                "orig_size": (H, W) of input image before resize
        """
        rgb = self._to_rgb_uint8(image)
        h0, w0 = rgb.shape[0], rgb.shape[1]
        pil = Image.fromarray(rgb)
        inputs = self._processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        pv = inputs["pixel_values"][0]
        h_proc, w_proc = int(pv.shape[-2]), int(pv.shape[-1])
        gh = h_proc // self.patch_size
        gw = w_proc // self.patch_size
        n_patches = gh * gw

        out = self._model(**inputs)
        seq = out.last_hidden_state[0]
        patches = seq[1 : 1 + n_patches]
        if patches.shape[0] != n_patches:
            raise RuntimeError(
                f"DINO sequence layout unexpected: need {n_patches} patches, got {patches.shape[0]}."
            )
        feats = patches.reshape(gh, gw, -1)
        return {"features": feats, "orig_size": (h0, w0)}
