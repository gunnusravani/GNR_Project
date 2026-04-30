"""Save PNG debug views: SAM, CLIP labels, optional object clusters, refined output."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from utils.image_utils import image_hw


def _color_for_index(i: int) -> Tuple[int, int, int]:
    """Deterministic saturated RGB for mask index i."""
    h = (i * 2654435761) % (2**32)
    r = 55 + (h & 0xFF) % 200
    g = 55 + ((h >> 8) & 0xFF) % 200
    b = 55 + ((h >> 16) & 0xFF) % 200
    return int(r), int(g), int(b)


def _centroid(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.where(mask.astype(bool))
    if ys.size == 0:
        return 0.0, 0.0
    return float(ys.mean()), float(xs.mean())


def _short_label(text: str, max_len: int = 44) -> str:
    t = text.replace("\n", " ")
    return t if len(t) <= max_len else t[: max_len - 3] + "..."


def _font(size: int = 11) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()


def _cluster_union(sam_masks: List[Dict[str, Any]], member_ids: List[int], h: int, w: int) -> np.ndarray:
    u = np.zeros((h, w), dtype=bool)
    for mid in member_ids:
        u |= np.asarray(sam_masks[mid]["mask"], dtype=bool)
    return u


def _draw_fragment_clip_overlay(
    base: np.ndarray,
    h: int,
    w: int,
    sam_masks: List[Dict[str, Any]],
    preds: List[Dict[str, Any]],
    banner: Optional[str],
) -> Image.Image:
    """Per-SAM-mask colors + one CLIP text per fragment."""
    canvas = base * 0.28
    for i, item in enumerate(sam_masks):
        m = np.asarray(item["mask"], dtype=bool)
        if m.shape != (h, w):
            continue
        col = np.array(_color_for_index(i), dtype=np.float32)
        canvas[m] = canvas[m] * 0.22 + col * 0.78
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    font = _font(11)
    font_small = _font(10)
    top_pad = 0
    if banner:
        top_pad = 28
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            draw.text((8 + dx, 6 + dy), banner, fill=(0, 0, 0), font=font_small)
        draw.text((8, 6), banner, fill=(255, 220, 100), font=font_small)
    for i, item in enumerate(sam_masks):
        m = np.asarray(item["mask"], dtype=bool)
        if m.shape != (h, w) or not np.any(m):
            continue
        cy, cx = _centroid(m)
        if i < len(preds):
            p = preds[i]
            line = f"{i}: {_short_label(p['label_name'], 38)} ({p['score']:.2f})"
        else:
            line = f"{i}: ?"
        ox = int(np.clip(cx - 2, 0, w - 1))
        oy = int(np.clip(cy + (i % 7) * 10 - 20, top_pad, h - 1))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            draw.text((ox + dx, oy + dy), line, fill=(0, 0, 0), font=font)
        draw.text((ox, oy), line, fill=(255, 255, 255), font=font)
    return img


def _draw_object_clip_overlay(
    base: np.ndarray,
    h: int,
    w: int,
    refined: List[Dict[str, Any]],
    label_strings: List[str],
    class_order: List[str],
    banner: str,
) -> Image.Image:
    """One color + one label per merged object (same cardinality as pipeline masks)."""
    canvas = base * 0.28
    for j, item in enumerate(refined):
        m = np.asarray(item["mask"], dtype=bool)
        if m.shape != (h, w):
            continue
        col = np.array(_color_for_index(j), dtype=np.float32)
        canvas[m] = canvas[m] * 0.22 + col * 0.78
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    fs = _font(10)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        draw.text((8 + dx, 6 + dy), banner, fill=(0, 0, 0), font=fs)
    draw.text((8, 6), banner, fill=(200, 255, 200), font=fs)
    font = _font(11)
    top_pad = 28
    for j, item in enumerate(refined):
        m = np.asarray(item["mask"], dtype=bool)
        if m.shape != (h, w) or not np.any(m):
            continue
        li = int(item["label"])
        name = (
            label_strings[j]
            if j < len(label_strings)
            else (class_order[li] if li < len(class_order) else str(li))
        )
        conf = float(item.get("confidence", 0.0))
        members = item.get("member_indices")
        frag = f" | {len(members)} frags" if members is not None else ""
        line = f"{j}: {_short_label(name, 34)} ({conf:.2f}){frag}"
        cy, cx = _centroid(m)
        ox = int(np.clip(cx - 2, 0, w - 1))
        oy = int(np.clip(cy + (j % 7) * 10 - 20, top_pad, h - 1))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            draw.text((ox + dx, oy + dy), line, fill=(0, 0, 0), font=font)
        draw.text((ox, oy), line, fill=(255, 255, 255), font=font)
    return img


def save_pipeline_debug_visuals(
    image: Image.Image,
    pipeline_out: Dict[str, Any],
    output_prefix: Path,
) -> None:
    """
    Writes:

        {output_prefix}_sam_masks.png
            Each SAM proposal tinted (fragment index → color).

        {output_prefix}_sam_clip_labels.png
            **Without** object grouping: per-SAM-fragment CLIP (``sam_predictions``).
            **With** object grouping: **one label per merged object** (same count as
            ``pipeline_out["masks"]`` / ``labels``), i.e. post-merge CLIP decode.

        {output_prefix}_sam_fragments_clip_labels.png  (only if object grouping on)
            Full per-SAM-fragment CLIP view (many labels); use for debugging collapse.

        {output_prefix}_object_clusters.png  (only if grouping on **and** ``object_groups`` non-empty)
            Fragments colored by cluster; text lists SAM member ids per cluster.

    Extra panels require ``pipeline_out["object_grouping_enabled"] is True`` (set by the
    pipeline when ``config object_grouping.enabled`` is true). If that flag is false, only
    three files are written (SAM / fragment CLIP / refined).

        {output_prefix}_refined.png
            After ``MaskRefiner`` (overlap / area / smoothing).
    """
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = image_hw(image)

    sam_masks: List[Dict[str, Any]] = pipeline_out["sam_masks"]
    preds: List[Dict[str, Any]] = pipeline_out.get("sam_predictions", [])
    object_groups: List[List[int]] = pipeline_out.get("object_groups") or []
    # Rely on pipeline flag: when grouping is off, object_groups is always [] so length
    # alone would wrongly hide the 4th/5th debug panels. Config must set object_grouping.enabled.
    og_flag = pipeline_out.get("object_grouping_enabled", None)
    if og_flag is None:
        has_objects = len(object_groups) > 0
    else:
        has_objects = bool(og_flag)
    refined: List[Dict[str, Any]] = pipeline_out["masks"]
    label_strings: List[str] = list(pipeline_out.get("labels", []))
    class_order: List[str] = pipeline_out.get("class_order", [])

    # --- SAM-only colored overlay (per-fragment index) ---
    canvas = base * 0.28
    for i, item in enumerate(sam_masks):
        m = np.asarray(item["mask"], dtype=bool)
        if m.shape != (h, w):
            continue
        col = np.array(_color_for_index(i), dtype=np.float32)
        canvas[m] = canvas[m] * 0.22 + col * 0.78
    out_sam = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    out_sam.save(f"{output_prefix}_sam_masks.png")

    # --- CLIP label panels ---
    if has_objects:
        frag_banner = (
            "Per-SAM fragment CLIP (pre-merge) — expect many labels; see sam_clip_labels for objects"
        )
        img_frag = _draw_fragment_clip_overlay(
            base, h, w, sam_masks, preds, banner=frag_banner
        )
        img_frag.save(f"{output_prefix}_sam_fragments_clip_labels.png")

        obj_banner = (
            f"One label per object (n={len(refined)}); same masks/labels as pipeline output"
        )
        img_obj = _draw_object_clip_overlay(
            base, h, w, refined, label_strings, class_order, banner=obj_banner
        )
        img_obj.save(f"{output_prefix}_sam_clip_labels.png")
    else:
        img_clip = _draw_fragment_clip_overlay(base, h, w, sam_masks, preds, banner=None)
        img_clip.save(f"{output_prefix}_sam_clip_labels.png")

    # --- Object clusters (needs non-empty object_groups) ---
    if has_objects and object_groups:
        canvas_c = base * 0.28
        for cid, memb in enumerate(object_groups):
            col = np.array(_color_for_index(cid), dtype=np.float32)
            for mid in memb:
                if mid < 0 or mid >= len(sam_masks):
                    continue
                m = np.asarray(sam_masks[mid]["mask"], dtype=bool)
                if m.shape != (h, w):
                    continue
                canvas_c[m] = canvas_c[m] * 0.22 + col * 0.78
        img_c = Image.fromarray(np.clip(canvas_c, 0, 255).astype(np.uint8))
        draw_c = ImageDraw.Draw(img_c)
        font_c = _font(11)
        for cid, memb in enumerate(object_groups):
            uni = _cluster_union(sam_masks, memb, h, w)
            if not np.any(uni):
                continue
            cy, cx = _centroid(uni)
            memb_s = ",".join(str(x) for x in memb[:12])
            if len(memb) > 12:
                memb_s += "..."
            line = f"obj{cid} [{memb_s}]"
            ox = int(np.clip(cx - 2, 0, w - 1))
            oy = int(np.clip(cy + (cid % 6) * 12 - 18, 0, h - 1))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                draw_c.text((ox + dx, oy + dy), line, fill=(0, 0, 0), font=font_c)
            draw_c.text((ox, oy), line, fill=(255, 255, 255), font=font_c)
        img_c.save(f"{output_prefix}_object_clusters.png")

    # --- Refined ---
    canvas3 = base * 0.28
    for j, item in enumerate(refined):
        m = np.asarray(item["mask"], dtype=bool)
        if m.shape != (h, w):
            continue
        col = np.array(_color_for_index(j + 1000), dtype=np.float32)
        canvas3[m] = canvas3[m] * 0.22 + col * 0.78
    img3 = Image.fromarray(np.clip(canvas3, 0, 255).astype(np.uint8))
    draw3 = ImageDraw.Draw(img3)
    top_pad = 28 if has_objects else 0
    if has_objects:
        banner = "Refined → objects (overlap / area / smooth)"
        fs = _font(10)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            draw3.text((8 + dx, 6 + dy), banner, fill=(0, 0, 0), font=fs)
        draw3.text((8, 6), banner, fill=(180, 255, 180), font=fs)
    for j, item in enumerate(refined):
        m = np.asarray(item["mask"], dtype=bool)
        if m.shape != (h, w) or not np.any(m):
            continue
        li = int(item["label"])
        name = (
            label_strings[j]
            if j < len(label_strings)
            else (class_order[li] if li < len(class_order) else str(li))
        )
        conf = float(item.get("confidence", 0.0))
        cy, cx = _centroid(m)
        members = item.get("member_indices")
        extra = ""
        if members is not None:
            extra = f" | {len(members)} frags"
        line = f"{j}: {_short_label(name, 30)} ({conf:.2f}){extra}"
        ox = int(np.clip(cx - 2, 0, w - 1))
        oy = int(np.clip(cy + (j % 7) * 10 - 20, top_pad, h - 1))
        font3 = _font(11)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            draw3.text((ox + dx, oy + dy), line, fill=(0, 0, 0), font=font3)
        draw3.text((ox, oy), line, fill=(255, 255, 255), font=font3)
    img3.save(f"{output_prefix}_refined.png")
