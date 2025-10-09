#!/usr/bin/env python
"""
VGT Training Script cho Vietnamese Document Layout Analysis.
Sử dụng VGT architecture thực tế từ Alibaba Research với Detectron2.
"""

import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import torch
import wandb
import yaml

# Detectron2 imports
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.engine import default_argument_parser, default_setup, launch
from detectron2.engine.hooks import HookBase
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data.datasets import register_coco_instances
from detectron2.utils import comm
from detectron2.utils.logger import setup_logger
from detectron2.utils.visualizer import ColorMode, Visualizer

# VGT imports
from ditod import add_vit_config, DetrDatasetMapper, VGTTrainer

# Rich console imports
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

console = Console()


class PeriodicTestVisualizer(HookBase):
    """Visualize model predictions on a held-out dataset at a fixed iteration period."""

    def __init__(
        self,
        cfg,
        dataset_name,
        period,
        output_dir,
        num_images=10,
        score_threshold=0.5,
    ):
        super().__init__()
        self.cfg = cfg.clone()
        self.dataset_name = dataset_name
        self.period = max(int(period), 0)
        self.num_images = max(int(num_images), 1)
        self.score_threshold = score_threshold
        self.output_dir = Path(output_dir) / "visualizations"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = MetadataCatalog.get(dataset_name)

    def after_step(self):
        if self.period <= 0 or not comm.is_main_process():
            return

        iteration = self.trainer.iter + 1
        if iteration % self.period != 0:
            return

        try:
            self._render_samples(iteration)
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Visualization hook failed: {exc}[/red]")

    def _render_samples(self, iteration: int):
        model = self.trainer.model
        was_training = model.training
        model.eval()

        data_loader = build_detection_test_loader(
            self.cfg,
            self.dataset_name,
            mapper=DetrDatasetMapper(self.cfg, is_train=False),
        )

        with torch.no_grad():
            for idx, inputs in zip(range(self.num_images), data_loader):
                if not inputs:
                    continue

                outputs = model(inputs)
                instances = outputs[0].get("instances")
                if instances is None or len(instances) == 0:
                    continue

                instances = instances.to("cpu")
                if self.score_threshold is not None:
                    keep = instances.scores >= self.score_threshold
                    instances = instances[keep]
                    if len(instances) == 0:
                        continue

                image_path = inputs[0]["file_name"]
                image = cv2.imread(image_path)
                if image is None:
                    continue

                visualizer = Visualizer(
                    image[:, :, ::-1],
                    metadata=self.metadata,
                    scale=1.0,
                    instance_mode=ColorMode.IMAGE,
                )
                vis_image = visualizer.draw_instance_predictions(instances).get_image()[:, :, ::-1]
                out_path = self.output_dir / f"iter_{iteration:07d}_sample_{idx + 1}.png"
                cv2.imwrite(str(out_path), vis_image)

        if was_training:
            model.train()

class PeriodicDatasetEvaluator(HookBase):
    """Evaluate model on a dataset periodically and persist metrics."""

    def __init__(
        self,
        cfg,
        dataset_name,
        period,
        result_dir,
        iterations_per_epoch=None,
        prefix="test",
    ):
        super().__init__()
        self.cfg = cfg.clone()
        self.dataset_name = dataset_name
        self.period = max(int(period), 0)
        self.iterations_per_epoch = iterations_per_epoch
        self.prefix = prefix
        self.result_dir = Path(result_dir)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = MetadataCatalog.get(dataset_name)

    def after_step(self):
        if self.period <= 0 or not comm.is_main_process():
            return

        iteration = self.trainer.iter + 1
        if iteration % self.period != 0:
            return

        try:
            self._run_evaluation(iteration)
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Evaluation hook failed: {exc}[/red]")

    def _run_evaluation(self, iteration: int):
        model = self.trainer.model
        was_training = model.training
        model.eval()

        data_loader = build_detection_test_loader(
            self.cfg,
            self.dataset_name,
            mapper=DetrDatasetMapper(self.cfg, is_train=False),
        )

        output_dir = self.result_dir / f"{self.dataset_name}_coco_eval"
        output_dir.mkdir(parents=True, exist_ok=True)

        evaluator = COCOEvaluator(
            self.dataset_name,
            self.cfg,
            distributed=comm.get_world_size() > 1,
            output_dir=str(output_dir),
        )

        results = inference_on_dataset(model, data_loader, evaluator)

        if was_training:
            model.train()

        metrics = results.get("bbox", results)
        epoch = None
        if self.iterations_per_epoch:
            epoch = iteration / self.iterations_per_epoch

        record = {
            "dataset": self.dataset_name,
            "iteration": iteration,
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                "mAP_50_95": metrics.get("AP"),
                "mAP_50": metrics.get("AP50"),
                "mAP_75": metrics.get("AP75"),
            },
        }

        metrics_path = self.result_dir / f"{self.prefix}_metrics_iter_{iteration:07d}.json"
        with metrics_path.open("w") as f:
            json.dump(record, f, indent=2)

        epoch_str = f"{epoch:.2f}" if epoch is not None else "N/A"
        map_50_95 = record['metrics']['mAP_50_95'] or 0.0
        map_50 = record['metrics']['mAP_50'] or 0.0
        map_75 = record['metrics']['mAP_75'] or 0.0

        console.print(
            f"[cyan]📈 {self.prefix.capitalize()} evaluation @ iter {iteration} (epoch {epoch_str})"
        )
        console.print(
            f"    mAP@0.5:0.95={map_50_95:.4f} | mAP@0.5={map_50:.4f} | mAP@0.75={map_75:.4f}"
        )

        if wandb.run:
            wandb.log({
                "iteration": iteration,
                f"eval/{self.prefix}/mAP_50_95": record['metrics']['mAP_50_95'],
                f"eval/{self.prefix}/mAP_50": record['metrics']['mAP_50'],
                f"eval/{self.prefix}/mAP_75": record['metrics']['mAP_75'],
            })


class VGTTrainerWithWandb(VGTTrainer):
    """
    VGT Trainer với Wandb integration và Rich logging.
    Kế thừa từ VGTTrainer gốc của Alibaba.
    """

    def __init__(self, cfg, wandb_config=None, visualization_cfg=None, evaluation_cfg=None):
        self.wandb_config = wandb_config
        self.visualization_cfg = visualization_cfg or {}
        self.evaluation_cfg = evaluation_cfg or {}
        super().__init__(cfg)
        self.setup_wandb()
    
    def setup_wandb(self):
        """Initialize Wandb tracking"""
        if self.wandb_config and self.wandb_config.get('api_key'):
            try:
                wandb.login(key=self.wandb_config['api_key'])
                wandb.init(
                    project=self.wandb_config['project'],
                    job_type=self.wandb_config.get('job_type', 'train'),
                    name=f"vgt_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    config={
                        "learning_rate": self.cfg.SOLVER.BASE_LR,
                        "batch_size": self.cfg.SOLVER.IMS_PER_BATCH,
                        "max_iter": self.cfg.SOLVER.MAX_ITER,
                        "num_classes": self.cfg.MODEL.ROI_HEADS.NUM_CLASSES,
                    }
                )
                console.print("[green]✅ Wandb initialized successfully[/green]")
            except Exception as e:
                console.print(f"[yellow]⚠️  Wandb initialization failed: {e}[/yellow]")

    def build_hooks(self):
        hooks = super().build_hooks()
        dataset_name = self.visualization_cfg.get("dataset_name")
        period = self.visualization_cfg.get("period")
        if dataset_name and period:
            hooks.append(
                PeriodicTestVisualizer(
                    cfg=self.cfg,
                    dataset_name=dataset_name,
                    period=period,
                    output_dir=self.cfg.OUTPUT_DIR,
                    num_images=self.visualization_cfg.get("num_images", 10),
                    score_threshold=self.visualization_cfg.get("score_threshold", 0.5),
                )
            )
        eval_dataset = self.evaluation_cfg.get("dataset_name")
        eval_period = self.evaluation_cfg.get("period")
        if eval_dataset and eval_period:
            hooks.append(
                PeriodicDatasetEvaluator(
                    cfg=self.cfg,
                    dataset_name=eval_dataset,
                    period=eval_period,
                    result_dir=self.evaluation_cfg.get("result_dir", "result"),
                    iterations_per_epoch=self.evaluation_cfg.get("iterations_per_epoch"),
                    prefix=self.evaluation_cfg.get("prefix", "test"),
                )
            )
        return hooks
    
    def run_step(self):
        """Override run_step để thêm wandb logging"""
        super().run_step()
        
        # Log to wandb every N iterations
        if self.iter % 100 == 0:
            loss_dict = self._trainer.get_loss_dict()
            if wandb.run:
                wandb.log({
                    "iteration": self.iter,
                    **{f"train/{k}": v for k, v in loss_dict.items()}
                })
    
    @classmethod
    def build_evaluator(cls, cfg, dataset_name):
        """Build COCO evaluator"""
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, output_dir=output_folder)


def setup_cfg(args, config_path='config.yml', dataset_stats=None):
    """
    Tạo Detectron2 config từ config.yml và VGT yaml.
    """
    # Load custom config
    with open(config_path, 'r') as f:
        custom_cfg = yaml.safe_load(f)
    
    # Create Detectron2 config
    cfg = get_cfg()
    add_vit_config(cfg)  # Add VGT-specific configs
    
    # Load base VGT config
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    
    # Override with custom settings from config.yml
    cfg.SOLVER.IMS_PER_BATCH = custom_cfg['data']['batch_size']
    cfg.SOLVER.BASE_LR = custom_cfg['training']['learning_rate']
    cfg.SOLVER.WARMUP_ITERS = custom_cfg['training'].get('warmup_steps', 500)
    cfg.SOLVER.AMP.ENABLED = custom_cfg['training'].get('mixed_precision', True)
    cfg.OUTPUT_DIR = custom_cfg['training']['output_dir']
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = custom_cfg['model']['num_labels']
    
    derived = {}
    num_epochs = custom_cfg['training']['num_epochs']
    train_images = None
    if dataset_stats and dataset_stats.get('train'):
        train_images = dataset_stats['train'].get('images')

    if train_images:
        iterations_per_epoch = max(math.ceil(train_images / cfg.SOLVER.IMS_PER_BATCH), 1)
        derived['iterations_per_epoch'] = iterations_per_epoch
        cfg.SOLVER.MAX_ITER = iterations_per_epoch * num_epochs
        cfg.SOLVER.STEPS = (
            max(int(cfg.SOLVER.MAX_ITER * 0.6), 1),
            max(int(cfg.SOLVER.MAX_ITER * 0.8), 1),
        )
        checkpoint_epochs = custom_cfg['training'].get('checkpoint_interval', 5)
        derived['checkpoint_epochs'] = checkpoint_epochs
        derived['checkpoint_period_iters'] = max(iterations_per_epoch * checkpoint_epochs, 1)
        cfg.SOLVER.CHECKPOINT_PERIOD = derived['checkpoint_period_iters']

        eval_interval_epochs = custom_cfg['training'].get('eval_interval_epochs')
        if eval_interval_epochs:
            cfg.TEST.EVAL_PERIOD = max(iterations_per_epoch * eval_interval_epochs, 1)
        elif custom_cfg['training'].get('eval_steps'):
            cfg.TEST.EVAL_PERIOD = custom_cfg['training']['eval_steps']
    else:
        # Fallback to previous heuristic if dataset size is unknown
        cfg.SOLVER.CHECKPOINT_PERIOD = custom_cfg['training'].get('checkpoint_interval', 5) * 1000
        cfg.SOLVER.MAX_ITER = num_epochs * 5000
        cfg.SOLVER.STEPS = (
            int(cfg.SOLVER.MAX_ITER * 0.6),
            int(cfg.SOLVER.MAX_ITER * 0.8),
        )
        derived['iterations_per_epoch'] = None
        derived['checkpoint_epochs'] = custom_cfg['training'].get('checkpoint_interval', 5)
        derived['checkpoint_period_iters'] = cfg.SOLVER.CHECKPOINT_PERIOD
    
    cfg.freeze()
    default_setup(cfg, args)
    
    return cfg, custom_cfg, derived


def register_vietnamese_dataset():
    """
    Register Vietnamese document dataset in COCO format.
    """
    console.print("[cyan]📊 Registering Vietnamese document dataset...[/cyan]")
    
    # Check if COCO format exists
    train_json = "data/annotations/train.json"
    val_json = "data/annotations/val.json"
    test_json = "data/annotations/test.json"
    
    if not os.path.exists(train_json) or not os.path.exists(val_json):
        console.print("[red]❌ COCO format annotations not found![/red]")
        console.print("[yellow]Please run: python convert_to_coco.py[/yellow]")
        sys.exit(1)
    
    # Load label names for metadata
    with open('config.yml', 'r') as f:
        config_data = yaml.safe_load(f)
    id2label = config_data['model'].get('id2label', {})
    class_names = [name for _, name in sorted(id2label.items(), key=lambda kv: int(kv[0]))]

    # Register datasets
    register_coco_instances(
        "vietnamese_doc_train",
        {},
        train_json,
        ""  # Image root will be read from file_name in JSON
    )
    
    register_coco_instances(
        "vietnamese_doc_val",
        {},
        val_json,
        ""
    )

    test_data = None
    if os.path.exists(test_json):
        register_coco_instances(
            "vietnamese_doc_test",
            {},
            test_json,
            ""
        )
    else:
        console.print("[yellow]⚠️ Test annotations not found. Skipping test dataset registration.[/yellow]")
    
    console.print("[green]✅ Dataset registered successfully![/green]")
    
    # Display dataset info
    import json
    with open(train_json) as f:
        train_data = json.load(f)
    with open(val_json) as f:
        val_data = json.load(f)
    if os.path.exists(test_json):
        with open(test_json) as f:
            test_data = json.load(f)
    
    table = Table(title="Dataset Statistics")
    table.add_column("Split", style="cyan")
    table.add_column("Images", style="magenta")
    table.add_column("Annotations", style="green")
    table.add_column("Categories", style="yellow")
    
    table.add_row(
        "Train",
        str(len(train_data['images'])),
        str(len(train_data['annotations'])),
        str(len(train_data['categories']))
    )
    table.add_row(
        "Validation",
        str(len(val_data['images'])),
        str(len(val_data['annotations'])),
        str(len(val_data['categories']))
    )
    if test_data:
        table.add_row(
            "Test",
            str(len(test_data['images'])),
            str(len(test_data['annotations'])),
            str(len(test_data['categories']))
        )
    
    console.print(table)

    # Set metadata for consistent label names
    if class_names:
        for name in ["vietnamese_doc_train", "vietnamese_doc_val"]:
            MetadataCatalog.get(name).set(thing_classes=class_names)
        if test_data:
            MetadataCatalog.get("vietnamese_doc_test").set(thing_classes=class_names)

    return {
        "train": {
            "name": "vietnamese_doc_train",
            "images": len(train_data['images']),
            "annotations": len(train_data['annotations']),
            "categories": len(train_data['categories']),
        },
        "val": {
            "name": "vietnamese_doc_val",
            "images": len(val_data['images']),
            "annotations": len(val_data['annotations']),
            "categories": len(val_data['categories']),
        },
        "test": {
            "name": "vietnamese_doc_test",
            "images": len(test_data['images']),
            "annotations": len(test_data['annotations']),
            "categories": len(test_data['categories']),
        } if test_data else None,
        "class_names": class_names,
    }


def main(args):
    """Main training function"""
    
    # Print banner
    console.print("""
[bold cyan]
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║     Vision Grid Transformer (VGT) Training Pipeline      ║
║        Vietnamese Document Layout Analysis              ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
[/bold cyan]
    """)
    
    # Register dataset
    dataset_stats = register_vietnamese_dataset()
    
    # Setup config
    cfg, custom_cfg, derived_stats = setup_cfg(args, dataset_stats=dataset_stats)
    
    # Print training configuration
    config_table = Table(title="Training Configuration")
    config_table.add_column("Parameter", style="cyan")
    config_table.add_column("Value", style="magenta")
    
    config_table.add_row("Batch Size", str(cfg.SOLVER.IMS_PER_BATCH))
    config_table.add_row("Learning Rate", f"{cfg.SOLVER.BASE_LR:.2e}")
    config_table.add_row("Max Iterations", str(cfg.SOLVER.MAX_ITER))
    config_table.add_row("Warmup Iterations", str(cfg.SOLVER.WARMUP_ITERS))
    config_table.add_row("Num Classes", str(cfg.MODEL.ROI_HEADS.NUM_CLASSES))
    config_table.add_row("Mixed Precision", str(cfg.SOLVER.AMP.ENABLED))
    config_table.add_row("Output Directory", cfg.OUTPUT_DIR)
    
    console.print(config_table)
    
    # Evaluation only mode
    if args.eval_only:
        console.print("[yellow]🔍 Evaluation mode[/yellow]")
        model = VGTTrainerWithWandb.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = VGTTrainerWithWandb.test(cfg, model)
        return res
    
    # Configure visualization hook (default every 5 epochs)
    visualization_cfg = {}
    iterations_per_epoch = derived_stats.get('iterations_per_epoch')
    if iterations_per_epoch:
        visualization_epochs = custom_cfg['training'].get(
            'visualization_interval',
            custom_cfg['training'].get('checkpoint_interval', 5),
        )
        visualization_period = max(int(iterations_per_epoch * visualization_epochs), 1)
        visualization_dataset = None
        if dataset_stats.get('test'):
            visualization_dataset = dataset_stats['test']['name']
        elif cfg.DATASETS.TEST:
            visualization_dataset = cfg.DATASETS.TEST[0]

        if visualization_dataset:
            visualization_cfg = {
                'dataset_name': visualization_dataset,
                'period': visualization_period,
                'num_images': custom_cfg['training'].get('visualization_samples', 10),
                'score_threshold': custom_cfg['training'].get('visualization_score_threshold', 0.5),
            }

    evaluation_cfg = {}
    if iterations_per_epoch and dataset_stats.get('test'):
        test_eval_epochs = custom_cfg['training'].get('test_eval_interval', 5)
        evaluation_cfg = {
            'dataset_name': dataset_stats['test']['name'],
            'period': max(int(iterations_per_epoch * test_eval_epochs), 1),
            'iterations_per_epoch': iterations_per_epoch,
            'result_dir': custom_cfg['training'].get('result_dir', 'result'),
            'prefix': 'test',
        }

    # Create trainer
    console.print("[green]🚀 Starting training...[/green]")
    trainer = VGTTrainerWithWandb(
        cfg,
        wandb_config=custom_cfg.get('wandb'),
        visualization_cfg=visualization_cfg,
        evaluation_cfg=evaluation_cfg,
    )
    trainer.resume_or_load(resume=args.resume)
    
    # Train
    result = trainer.train()
    
    # Finish wandb
    if wandb.run:
        wandb.finish()
    
    console.print(Panel.fit(
        "[bold green]✅ Training Complete![/bold green]",
        border_style="green"
    ))
    
    return result


if __name__ == "__main__":
    # Setup argument parser
    parser = default_argument_parser()
    parser.add_argument(
        "--config-file",
        default="vgt_config.yaml",
        metavar="FILE",
        help="path to VGT config file"
    )
    parser.add_argument("--debug", action="store_true", help="enable debug mode")
    
    args = parser.parse_args()
    
    # Disable tokenizer parallelism warning
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    print("Command Line Args:", args)
    
    # Launch training
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )

