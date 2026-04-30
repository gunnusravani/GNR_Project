"""Image loading and tensor conversion utilities."""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import torch
from PIL import Image


def load_image_rgb(path: str) -> Image.Image:
    """Load an image as RGB PIL.Image."""
    with Image.open(path) as im:
        return im.convert("RGB")


def pil_to_numpy_rgb(image: Image.Image) -> np.ndarray:
    """PIL RGB -> uint8 numpy (H, W, 3)."""
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def numpy_rgb_to_torch_chw(
    array: np.ndarray, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """uint8 (H,W,3) -> float CHW tensor on device, scaled to [0, 1]."""
    t = torch.from_numpy(array).permute(2, 0, 1).to(device=device, dtype=dtype)
    return t / 255.0


def ensure_uint8_hw3(image: Union[np.ndarray, Image.Image]) -> np.ndarray:
    """Return HxWx3 uint8 numpy."""
    if isinstance(image, Image.Image):
        return pil_to_numpy_rgb(image)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def image_hw(image: Union[np.ndarray, Image.Image]) -> Tuple[int, int]:
    """Return (height, width)."""
    if isinstance(image, Image.Image):
        w, h = image.size
        return h, w
    return int(image.shape[0]), int(image.shape[1])
