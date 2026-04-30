#!/usr/bin/env python3
"""CLI entry: single image or ADE20K iteration driven by configs/config.yaml."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from segmentation.dataset_loader import ADE20KDataset, load_ade20k_classes
from segmentation.pipeline import SegmentationPipeline
from utils.visualize_debug import save_pipeline_debug_visuals


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM + CLIP open-vocabulary masks")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "config.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument("--image", type=str, default="", help="RGB input image path")
    parser.add_argument(
        "--labels",
        type=str,
        default="",
        help='Comma-separated class names, e.g. "dog,cat,car"',
    )
    parser.add_argument(
        "--use-dataset",
        action="store_true",
        help="Iterate ADE20K using dataset.* entries in config",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max samples when using --use-dataset (0 = all)",
    )
    parser.add_argument(
        "--viz-dir",
        type=str,
        default="",
        help="Save debug PNGs here (3 without object grouping; 4–5 when grouping is on)",
    )
    og = parser.add_mutually_exclusive_group()
    og.add_argument(
        "--object-grouping",
        action="store_true",
        help="Force DINO + mask grouping (overrides config object_grouping.enabled)",
    )
    og.add_argument(
        "--no-object-grouping",
        action="store_true",
        help="Disable DINO grouping even if enabled in config",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(int(cfg.get("seed", 0)))

    og_override = None
    if args.object_grouping:
        og_override = True
    elif args.no_object_grouping:
        og_override = False
    pipeline = SegmentationPipeline(args.config, object_grouping=og_override)

    if args.use_dataset:
        ds_cfg = cfg["dataset"]
        root = str(ds_cfg["root"])
        split = str(ds_cfg["split"])
        obj_path = ds_cfg.get("object_info_path")
        if not obj_path:
            obj_path = str(Path(root).parent / "objectInfo150.txt")
        class_names = load_ade20k_classes(obj_path)
        dataset = ADE20KDataset(root, split=split)
        n = len(dataset) if args.limit <= 0 else min(int(args.limit), len(dataset))
        viz_root = Path(args.viz_dir) if args.viz_dir else None
        for i in range(n):
            sample = dataset[i]
            output = pipeline.run(sample["image"], class_names)
            n_grp = len(output.get("object_groups") or [])
            print(
                sample["image_path"],
                len(output["masks"]),
                output["labels"][:5],
                "n_clusters=" + str(n_grp),
            )
            if viz_root is not None:
                stem = Path(sample["image_path"]).stem
                save_pipeline_debug_visuals(
                    sample["image"],
                    output,
                    viz_root / stem,
                )
    else:
        if not args.image or not args.labels:
            parser.error("--image and --labels are required unless --use-dataset is set.")
        from PIL import Image

        names = [s.strip() for s in args.labels.split(",") if s.strip()]
        image = Image.open(args.image).convert("RGB")
        output = pipeline.run(image, names)
        print(
            "num_refined",
            len(output["masks"]),
            "labels",
            output["labels"],
            "scores",
            tuple(output["scores"].shape),
            "object_grouping",
            output.get("object_grouping_enabled", False),
        )
        if args.viz_dir:
            stem = Path(args.image).stem
            save_pipeline_debug_visuals(
                image,
                output,
                Path(args.viz_dir) / stem,
            )


if __name__ == "__main__":
    main()
