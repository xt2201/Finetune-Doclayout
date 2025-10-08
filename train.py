#!/usr/bin/env python
"""
VGT Training Script cho Vietnamese Document Layout Analysis.
Sử dụng VGT architecture thực tế từ Alibaba Research với Detectron2.
"""

import os
import sys
import torch
import wandb
from pathlib import Path
import yaml
from datetime import datetime

# Detectron2 imports
from detectron2.data import build_detection_train_loader
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from detectron2.evaluation import COCOEvaluator
from detectron2.data.datasets import register_coco_instances
from detectron2.utils.logger import setup_logger

# VGT imports
from ditod import add_vit_config, DetrDatasetMapper, VGTTrainer

# Rich console imports
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

console = Console()


class VGTTrainerWithWandb(VGTTrainer):
    """
    VGT Trainer với Wandb integration và Rich logging.
    Kế thừa từ VGTTrainer gốc của Alibaba.
    """
    
    def __init__(self, cfg, wandb_config=None):
        super().__init__(cfg)
        self.wandb_config = wandb_config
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


def setup_cfg(args, config_path='config.yml'):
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
    cfg.SOLVER.CHECKPOINT_PERIOD = custom_cfg['training'].get('checkpoint_interval', 5) * 1000
    cfg.SOLVER.AMP.ENABLED = custom_cfg['training'].get('mixed_precision', True)
    cfg.OUTPUT_DIR = custom_cfg['training']['output_dir']
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = custom_cfg['model']['num_labels']
    
    # Calculate max iterations based on epochs
    # Approximate: num_epochs * samples_per_epoch / batch_size
    num_epochs = custom_cfg['training']['num_epochs']
    cfg.SOLVER.MAX_ITER = num_epochs * 5000  # Approximate for ~10k samples
    cfg.SOLVER.STEPS = (int(cfg.SOLVER.MAX_ITER * 0.6), int(cfg.SOLVER.MAX_ITER * 0.8))
    
    cfg.freeze()
    default_setup(cfg, args)
    
    return cfg, custom_cfg


def register_vietnamese_dataset():
    """
    Register Vietnamese document dataset in COCO format.
    """
    console.print("[cyan]📊 Registering Vietnamese document dataset...[/cyan]")
    
    # Check if COCO format exists
    train_json = "data/annotations/train.json"
    val_json = "data/annotations/val.json"
    
    if not os.path.exists(train_json) or not os.path.exists(val_json):
        console.print("[red]❌ COCO format annotations not found![/red]")
        console.print("[yellow]Please run: python convert_to_coco.py[/yellow]")
        sys.exit(1)
    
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
    
    console.print("[green]✅ Dataset registered successfully![/green]")
    
    # Display dataset info
    import json
    with open(train_json) as f:
        train_data = json.load(f)
    with open(val_json) as f:
        val_data = json.load(f)
    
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
    
    console.print(table)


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
    register_vietnamese_dataset()
    
    # Setup config
    cfg, custom_cfg = setup_cfg(args)
    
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
    
    # Create trainer
    console.print("[green]🚀 Starting training...[/green]")
    trainer = VGTTrainerWithWandb(cfg, wandb_config=custom_cfg.get('wandb'))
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

