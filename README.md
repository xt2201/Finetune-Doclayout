# VGT Document Layout Analysis - Training Pipeline

🚀 **THỰC TẾ** fine-tune Vision Grid Transformer (VGT) từ Alibaba Research cho phân tích layout tài liệu Việt Nam.

## 🎯 VGT Architecture

Sử dụng **VGT thực tế** với:
- ✅ Grid Transformer cho 2D layout understanding
- ✅ Vision Transformer (DiT) cho visual features
- ✅ Cascade R-CNN cho object detection
- ✅ Detectron2 framework

## Quick Start

### 1. Cài đặt Dependencies

```bash
pip install -r requirements.txt
```

**Requirements chính:**
- PyTorch >= 1.9.0
- Detectron2 == 0.6
- CUDA (cho GPU training)

### 2. Download Pretrained Models

```bash
python download_model.py
```

Download VGT pretrained weights:
- `VGT_pretrain_model.pth` (Bắt buộc)
- Fine-tuned models khác (Optional)

### 3. Chuyển Dataset sang COCO Format

VGT sử dụng COCO format thay vì YOLO:

```bash
python convert_to_coco.py
```

Output: `data/annotations/{train,val,test}.json`

### 4. Training

```bash
# Single GPU
python train.py --config-file vgt_config.yaml --num-gpus 1

# Multi-GPU
python train.py --config-file vgt_config.yaml --num-gpus 4

# Hoặc dùng script tự động
./setup_and_train.sh
```

## Features

✨ **VGT Real Architecture** - Sử dụng VGT thực từ Alibaba (không phải placeholder)  
🔥 **Detectron2 Framework** - Professional object detection framework  
📊 **Wandb Integration** - Real-time monitoring và experiment tracking  
💾 **Smart Checkpointing** - Tự động lưu checkpoints theo iterations  
🎯 **COCO Format** - Chuẩn format cho object detection  
� **Rich Logging** - Beautiful terminal output

## Configuration

### config.yml (Custom settings)
```yaml
wandb:
  api_key: your_key
  project: doclayout

model:
  num_labels: 8
  
data:
  batch_size: 2  # Tùy GPU memory

training:
  num_epochs: 50
  learning_rate: 5.0e-5
```

### vgt_config.yaml (VGT Detectron2 config)
- Model architecture settings
- Training hyperparameters
- Data augmentation
- Evaluation metrics

## Monitoring

- **Terminal**: Real-time Rich output với training progress
- **Wandb Dashboard**: https://wandb.ai/ - Metrics, loss curves, mAP
- **Checkpoints**: `./output/` directory
- **Logs**: Detectron2 logs in console

## Output Structure

```
output/
├── model_final.pth           # Final model
├── model_0004999.pth         # Checkpoint at iteration 5k
├── model_0009999.pth         # Checkpoint at iteration 10k
├── metrics.json              # Training metrics
└── inference/                # Evaluation results
    └── coco_instances_results.json
```

## Evaluation

```bash
# Evaluate trained model
python train.py \
  --config-file vgt_config.yaml \
  --eval-only \
  MODEL.WEIGHTS ./output/model_final.pth
```

## Troubleshooting

### CUDA Out of Memory
Giảm `IMS_PER_BATCH` trong `vgt_config.yaml`:
```yaml
SOLVER:
  IMS_PER_BATCH: 1  # Giảm từ 2 xuống 1
```

### Dataset Format Errors
Chạy lại convert:
```bash
python convert_to_coco.py
```

### Import Errors (ditod module)
VGT source code đã được copy vào `./ditod/`. Kiểm tra:
```bash
ls ditod/
# Should see: VGT.py, VGTTrainer.py, etc.
```

## Advanced Usage

### Resume Training
```bash
python train.py \
  --config-file vgt_config.yaml \
  --resume
```

### Custom Config Override
```bash
python train.py \
  --config-file vgt_config.yaml \
  --opts SOLVER.BASE_LR 0.0002 SOLVER.MAX_ITER 100000
```

### Multi-machine Training
```bash
python train.py \
  --config-file vgt_config.yaml \
  --num-gpus 8 \
  --num-machines 2 \
  --machine-rank 0 \
  --dist-url tcp://IP:PORT
```

## Documentation

Xem `Report.md` để biết thêm chi tiết về:
- VGT architecture
- Dataset format
- Training configuration
- Advanced usage

## Citation

```bibtex
@inproceedings{da2023vgt,
    title={Vision Grid Transformer for Document Layout Analysis},
    author={Cheng Da and Chuwei Luo and Qi Zheng and Cong Yao},
    year={2023},
    booktitle = {ICCV},
}
```

## License

Apache License 2.0
