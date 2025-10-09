#!/usr/bin/env python
"""Simple inference & visualization script for VGT models."""

import argparse
import glob
import os
from pathlib import Path
from typing import Iterable, List

import cv2
import torch
import yaml
from rich.console import Console
from tqdm import tqdm

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.utils.visualizer import ColorMode, Visualizer

from ditod import DetrDatasetMapper, VGTTrainer, add_vit_config

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference on images and visualize VGT detections."
    )
    parser.add_argument(
        "--config-file",
        default="vgt_config.yaml",
        help="Path to the Detectron2/VGT config file",
    )
    parser.add_argument(
        "--custom-config",
        default="config.yml",
        help="Path to the custom YAML config (for labels, hyper-params)",
    )
    parser.add_argument(
        "--weights",
        default="./output/model_final.pth",
        help="Checkpoint to load for inference",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Image paths, directories, or glob patterns",
    )
    parser.add_argument(
        "--output",
        default="inference_outputs",
        help="Directory to store visualized predictions",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for predicted boxes",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
        help="Device for inference",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on the number of images to process",
    )
    return parser.parse_args()


def gather_images(inputs: Iterable[str]) -> List[Path]:
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    result: List[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            for ext in supported_exts:
                result.extend(sorted(path.rglob(f"*{ext}")))
        elif path.is_file():
            result.append(path)
        else:
            for matched in glob.glob(item):
                candidate = Path(matched)
                if candidate.is_file():
                    result.append(candidate)
    # Deduplicate while preserving order
    seen = set()
    unique_paths: List[Path] = []
    for path in result:
        if path.suffix.lower() not in supported_exts:
            continue
        if path not in seen:
            seen.add(path)
            unique_paths.append(path)
    return unique_paths


def build_cfg(args: argparse.Namespace):
    with open(args.custom_config, "r") as f:
        custom_cfg = yaml.safe_load(f)

    cfg = get_cfg()
    add_vit_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = custom_cfg["model"]["num_labels"]
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.score_threshold
    cfg.MODEL.DEVICE = args.device
    cfg.DATASETS.TEST = ()  # avoid needing registered datasets
    cfg.freeze()
    return cfg, custom_cfg


def prepare_metadata(custom_cfg):
    id2label = custom_cfg["model"].get("id2label", {})
    if not id2label:
        return None
    # Sort by integer class id to keep original ordering
    class_names = [name for _, name in sorted(id2label.items(), key=lambda kv: int(kv[0]))]
    metadata = MetadataCatalog.get("vgt_infer")
    metadata.set(thing_classes=class_names)
    return metadata


def run_inference(args: argparse.Namespace):
    cfg, custom_cfg = build_cfg(args)
    metadata = prepare_metadata(custom_cfg)

    console.print(f"[cyan]Loading checkpoint:[/cyan] {cfg.MODEL.WEIGHTS}")
    model = VGTTrainer.build_model(cfg)
    model.eval()
    model.to(torch.device(cfg.MODEL.DEVICE))
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)

    mapper = DetrDatasetMapper(cfg, is_train=False)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = gather_images(args.input)
    if args.max_images is not None:
        images = images[: args.max_images]

    if not images:
        console.print("[red]No input images found.[/red]")
        return

    console.print(f"[green]Processing {len(images)} images...[/green]")

    for image_path in tqdm(images, desc="Inference"):
        image = cv2.imread(str(image_path))
        if image is None:
            console.print(f"[yellow]Warning: unable to read {image_path}[/yellow]")
            continue

        height, width = image.shape[:2]
        dataset_dict = {"file_name": str(image_path), "height": height, "width": width}
        inputs = mapper(dataset_dict)
        inputs.pop("instances", None)  # Ensure no GT annotations remain

        with torch.no_grad():
            outputs = model([inputs])[0]

        instances = outputs.get("instances")
        if instances is None:
            console.print(f"[yellow]No instances returned for {image_path}[/yellow]")
            continue

        instances = instances.to("cpu")
        if args.score_threshold is not None:
            keep = instances.scores >= args.score_threshold
            instances = instances[keep]
            if len(instances) == 0:
                console.print(f"[yellow]All predictions below threshold for {image_path}[/yellow]")
                continue

        visualizer = Visualizer(
            image[:, :, ::-1],
            metadata=metadata,
            scale=1.0,
            instance_mode=ColorMode.IMAGE,
        )
        vis_output = visualizer.draw_instance_predictions(instances)
        output_path = output_dir / f"{image_path.stem}_pred.png"
        cv2.imwrite(str(output_path), vis_output.get_image()[:, :, ::-1])

    console.print(f"[bold green]Done! Visualizations saved to {output_dir}[/bold green]")


def main():
    args = parse_args()
    run_inference(args)


if __name__ == "__main__":
    main()
