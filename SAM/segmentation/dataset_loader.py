"""ADE20K image / annotation loading (independent of the segmentation pipeline)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from PIL import Image


def load_ade20k_classes(file_path: str) -> List[str]:
    """
    Parse objectInfo150.txt into 150 human-readable class names (in file order).

    Expected columns include an index and a tab-separated name field.
    """
    names: List[str] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            low = line.lower()
            if low.startswith("idx") or low.startswith("full index"):
                continue
            delim = "," if line.count(",") >= line.count("\t") else "\t"
            parts = [p.strip() for p in line.split(delim)]
            if len(parts) < 2:
                continue
            name = parts[-1]
            if name:
                names.append(name)
    if len(names) > 150:
        names = names[:150]
    return names


def _decode_ade20k_mask(arr: np.ndarray) -> np.ndarray:
    """Decode ADE20K RGB segmentation to class indices (H, W)."""
    if arr.ndim == 2:
        return arr.astype(np.int64)
    r = arr[:, :, 0].astype(np.int32)
    g = arr[:, :, 1].astype(np.int32)
    return ((r // 10) * 256 + g).astype(np.int64)


def _annotation_path_for_image(
    images_dir: Path, ann_dir: Path, image_path: Path
) -> Path:
    rel = image_path.relative_to(images_dir)
    stem = image_path.stem
    return ann_dir / rel.parent / f"{stem}.png"


class ADE20KDataset:
    """Minimal ADE20K Challenge 2016 loader (images + semantic masks)."""

    def __init__(self, root: str, split: str = "validation") -> None:
        self.root = Path(root)
        self.split = split
        self.images_dir = self.root / "images" / split
        self.ann_dir = self.root / "annotations" / split
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Missing images dir: {self.images_dir}")
        if not self.ann_dir.is_dir():
            raise FileNotFoundError(f"Missing annotations dir: {self.ann_dir}")
        exts = {".jpg", ".jpeg", ".png"}
        self._image_paths: List[Path] = sorted(
            p for p in self.images_dir.rglob("*") if p.suffix.lower() in exts
        )

    def __len__(self) -> int:
        return len(self._image_paths)

    def __getitem__(self, idx: int) -> dict:
        image_path = self._image_paths[idx]
        ann_path = _annotation_path_for_image(
            self.images_dir, self.ann_dir, image_path
        )
        if not ann_path.is_file():
            raise FileNotFoundError(f"Missing annotation for {image_path}: {ann_path}")
        image = Image.open(image_path).convert("RGB")
        mask_arr = np.array(Image.open(ann_path))
        mask = _decode_ade20k_mask(mask_arr)
        return {
            "image": image,
            "mask": mask,
            "image_path": str(image_path),
        }
