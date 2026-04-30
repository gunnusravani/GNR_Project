"""Dense CLIP patch features via sliding-window stitching."""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor

from segmentation.clip_text_encoder import _hf_vision_text_id


class CLIPImageEncoder:
    """
    Extract patch tokens (no CLS) on a sliding window over the image.

    Windows are cropped from the original image, resized to the CLIP input size,
    then patch features are scattered into a full-resolution grid with overlap averaging.
    """

    def __init__(self, model_name: str, device: str = "cuda") -> None:
        self.device = device
        self.model_id = _hf_vision_text_id(model_name)
        self._clip = CLIPModel.from_pretrained(self.model_id).to(device)
        self._processor = CLIPImageProcessor.from_pretrained(self.model_id)
        self._vision = self._clip.vision_model
        self.input_size = int(self._vision.config.image_size)
        self.patch_size = int(self._vision.config.patch_size)
        self._clip.eval()

    def _patch_grid_hw(self) -> Tuple[int, int]:
        g = self.input_size // self.patch_size
        return g, g

    @torch.no_grad()
    def _encode_window_batch(self, batch: torch.Tensor) -> torch.Tensor:
        """batch: (B,3,H,W) in processor scale -> (B, Gh, Gw, D) patch tokens."""
        out = self._vision(pixel_values=batch, output_hidden_states=False)
        hs = out.last_hidden_state
        patches = hs[:, 1:, :]
        gh, gw = self._patch_grid_hw()
        b, n, d = patches.shape
        if n != gh * gw:
            raise RuntimeError(f"Unexpected patch count {n}, expected {gh*gw}")
        return patches.reshape(b, gh, gw, d)

    @torch.no_grad()
    def encode(
        self,
        image: Union[np.ndarray, Image.Image],
        window_size: int,
        stride: int,
    ) -> Dict:
        """
        Args:
            image: HxWx3 uint8 or PIL RGB
            window_size: crop size on the original image
            stride: step between window top-left corners

        Returns:
            Dict with:
                "features": (H', W', D) tensor
                "stride": int (feature grid stride in **original** pixels)
                "orig_size": (H, W)
        """
        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        else:
            rgb = np.asarray(image)
            if rgb.ndim == 2:
                rgb = np.stack([rgb, rgb, rgb], axis=-1)
        h0, w0 = rgb.shape[0], rgb.shape[1]
        gh, gw = self._patch_grid_hw()
        scale = window_size / float(self.input_size)
        stride_feat = int(round(self.patch_size * scale))
        h_out = max(1, int(np.ceil(h0 / stride_feat)))
        w_out = max(1, int(np.ceil(w0 / stride_feat)))
        d = int(self._vision.config.hidden_size)
        device = self.device
        acc = torch.zeros(h_out, w_out, d, device=device)
        wgt = torch.zeros(h_out, w_out, device=device)

        def _starts(length: int, win: int, st: int) -> List[int]:
            if length <= win:
                return [0]
            out_st: List[int] = list(range(0, length - win + 1, st))
            last = length - win
            if out_st[-1] != last:
                out_st.append(last)
            return out_st

        ys = _starts(h0, window_size, stride)
        xs = _starts(w0, window_size, stride)
        crops: List[Tuple[int, int, np.ndarray]] = []

        for y in ys:
            for x in xs:
                patch = rgb[y : y + window_size, x : x + window_size]
                ph, pw = patch.shape[0], patch.shape[1]
                if ph < window_size or pw < window_size:
                    padded = np.zeros(
                        (window_size, window_size, 3), dtype=np.uint8
                    )
                    padded[:ph, :pw] = patch
                    patch = padded
                crops.append((y, x, patch))

        batch_size = 8
        for start in range(0, len(crops), batch_size):
            chunk = crops[start : start + batch_size]
            pil_list = [Image.fromarray(c[2]) for c in chunk]
            proc = self._processor(images=pil_list, return_tensors="pt")
            pix = proc["pixel_values"].to(device)
            feats_b = self._encode_window_batch(pix)
            for bi in range(feats_b.shape[0]):
                y, x, _ = chunk[bi]
                for pi in range(gh):
                    for pj in range(gw):
                        cy = y + (pi + 0.5) * (window_size / gh)
                        cx = x + (pj + 0.5) * (window_size / gw)
                        gi = int(np.clip(np.floor(cy / stride_feat), 0, h_out - 1))
                        gj = int(np.clip(np.floor(cx / stride_feat), 0, w_out - 1))
                        acc[gi, gj] += feats_b[bi, pi, pj]
                        wgt[gi, gj] += 1.0

        wgt = torch.clamp(wgt.unsqueeze(-1), min=1e-6)
        features = acc / wgt
        # Map vision hidden states into CLIP's shared embedding space (same dim as text).
        features = self._clip.visual_projection(features)
        features = F.normalize(features, dim=-1)
        return {
            "features": features,
            "stride": stride_feat,
            "orig_size": (h0, w0),
        }
