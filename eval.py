#!/usr/bin/env python
"""Evaluation script for VGT models with COCO-style metrics."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from rich.console import Console

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader
from detectron2.evaluation import COCOEvaluator, inference_on_dataset

from ditod import DetrDatasetMapper, VGTTrainer, add_vit_config

from train import register_vietnamese_dataset, setup_cfg

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VGT model and report mAP metrics")
    parser.add_argument(
        "--config-file",
        default="vgt_config.yaml",
        help="Path to the Detectron2 config file",
    )
    parser.add_argument(
        "--custom-config",
        default="config.yml",
        help="Path to the custom YAML config (training hyper-parameters)",
    )
    parser.add_argument(
        "--weights",
        default="./output/model_final.pth",
        help="Path to the model checkpoint to evaluate",
    )
    parser.add_argument(
        "--dataset",
        choices=["train", "val", "test"],
        default="test",
        help="Dataset split to evaluate",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
        help="Device to run evaluation on",
    )
    parser.add_argument(
        "--output",
        default="result",
        help="Directory to store evaluation results",
    )
    parser.add_argument(
        "--opts",
        nargs=argparse.REMAINDER,
        default=None,
        help="Additional config options (format: KEY VALUE)",
    )
    return parser.parse_args()


def build_cfg(args: argparse.Namespace, dataset_stats) -> tuple:
    # Load custom config for overrides
    with open(args.custom_config, "r") as f:
        custom_cfg = yaml.safe_load(f)

    temp_args = SimpleNamespace(
        config_file=args.config_file,
        opts=args.opts or [],
        eval_only=True,
        resume=False,
        num_gpus=1,
        num_machines=1,
        machine_rank=0,
        dist_url="tcp://127.0.0.1:29500",
    )

    cfg, custom_cfg, derived = setup_cfg(temp_args, dataset_stats=dataset_stats)
    cfg = cfg.clone()
    cfg.defrost()
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.DEVICE = args.device
    cfg.freeze()
    return cfg, custom_cfg, derived


def run_evaluation(args: argparse.Namespace) -> None:
    console.print("[cyan]🔧 Registering datasets...[/cyan]")
    dataset_stats = register_vietnamese_dataset()

    if dataset_stats.get(args.dataset) is None:
        raise ValueError(f"Dataset split '{args.dataset}' is not available. Please ensure annotations exist.")

    cfg, custom_cfg, derived = build_cfg(args, dataset_stats)

    dataset_name = dataset_stats[args.dataset]["name"]
    cfg = cfg.clone()
    cfg.defrost()
    cfg.DATASETS.TEST = (dataset_name,)
    cfg.freeze()

    result_dir = Path(args.output)
    result_dir.mkdir(parents=True, exist_ok=True)
    save_path = result_dir / f"eval_{args.dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    console.print(f"[cyan]📦 Loading weights from[/cyan] {args.weights}")
    model = VGTTrainer.build_model(cfg)
    model.to(torch.device(cfg.MODEL.DEVICE))
    DetectionCheckpointer(model).load(args.weights)
    model.eval()

    data_loader = build_detection_test_loader(
        cfg,
        dataset_name,
        mapper=DetrDatasetMapper(cfg, is_train=False),
    )

    evaluator = COCOEvaluator(dataset_name, cfg, distributed=False, output_dir=str(result_dir / "coco_eval"))
    console.print(f"[green]🚀 Evaluating on dataset:[/green] {dataset_name}")
    results = inference_on_dataset(model, data_loader, evaluator)

    metrics = results.get("bbox", results)
    summary = {
        "dataset": dataset_name,
        "weights": args.weights,
        "timestamp": datetime.now().isoformat(),
        "metrics": {
            "mAP_50_95": metrics.get("AP"),
            "mAP_50": metrics.get("AP50"),
            "mAP_75": metrics.get("AP75"),
        },
    }

    with save_path.open("w") as f:
        json.dump(summary, f, indent=2)

    console.print("[bold green]✅ Evaluation complete![/bold green]")
    console.print(
        f"    mAP@0.5:0.95 = {summary['metrics']['mAP_50_95']:.4f}\n"
        f"    mAP@0.5     = {summary['metrics']['mAP_50']:.4f}\n"
        f"    mAP@0.75    = {summary['metrics']['mAP_75']:.4f}"
    )
    console.print(f"[cyan]📄 Metrics saved to:[/cyan] {save_path}")


def main():
    args = parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
