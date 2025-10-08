#!/bin/bash

# ============================================================================
# VGT Training Pipeline - Setup và Training Script
# ============================================================================

set -e  # Exit on error

echo "╔══════════════════════════════════════════════════════════╗"
echo "║                                                          ║"
echo "║     Vision Grid Transformer (VGT) Training Setup         ║"
echo "║                                                          ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Bước 1: Kiểm tra môi trường
echo "📋 Bước 1: Kiểm tra môi trường..."
if ! command -v python &> /dev/null; then
    echo "❌ Python not found. Please install Python 3.8+"
    exit 1
fi

echo "✅ Python version: $(python --version)"
echo ""

# Bước 2: Cài đặt dependencies
echo "📦 Bước 2: Cài đặt dependencies..."
read -p "Cài đặt requirements? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    pip install -r requirements.txt
    echo "✅ Dependencies installed"
else
    echo "⏭️  Skipped dependencies installation"
fi
echo ""

# Bước 3: Download pretrained models
echo "💾 Bước 3: Download pretrained models..."
if [ ! -f "pretrained/VGT_pretrain_model.pth" ]; then
    echo "VGT pretrained model not found. Downloading..."
    python download_model.py
    echo "✅ Models downloaded"
else
    echo "✅ VGT pretrained model already exists"
fi
echo ""

# Bước 4: Convert dataset to COCO format
echo "🔄 Bước 4: Convert dataset to COCO format..."
if [ ! -f "data/annotations/train.json" ]; then
    echo "Converting YOLO format to COCO format..."
    python convert_to_coco.py
    echo "✅ Dataset converted"
else
    echo "✅ COCO format annotations already exist"
    read -p "Re-convert dataset? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        python convert_to_coco.py
        echo "✅ Dataset re-converted"
    fi
fi
echo ""

# Bước 5: Kiểm tra cấu hình
echo "⚙️  Bước 5: Kiểm tra cấu hình..."
echo "Config file: config.yml"
echo "VGT config: vgt_config.yaml"

# Hiển thị thông tin quan trọng
echo ""
echo "📊 Dataset Info:"
if [ -f "data/annotations/train.json" ]; then
    TRAIN_IMAGES=$(python -c "import json; print(len(json.load(open('data/annotations/train.json'))['images']))")
    VAL_IMAGES=$(python -c "import json; print(len(json.load(open('data/annotations/val.json'))['images']))")
    echo "  - Training images: $TRAIN_IMAGES"
    echo "  - Validation images: $VAL_IMAGES"
fi
echo ""

# Bước 6: Training
echo "🚀 Bước 6: Bắt đầu training..."
echo ""
echo "Lệnh training:"
echo "python train.py --config-file vgt_config.yaml --num-gpus 1"
echo ""
read -p "Bắt đầu training ngay bây giờ? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Starting training..."
    python train.py --config-file vgt_config.yaml --num-gpus 1
else
    echo ""
    echo "Để bắt đầu training, chạy lệnh:"
    echo "  python train.py --config-file vgt_config.yaml --num-gpus 1"
    echo ""
    echo "Hoặc với multi-GPU:"
    echo "  python train.py --config-file vgt_config.yaml --num-gpus 4"
    echo ""
    echo "Evaluation only:"
    echo "  python train.py --config-file vgt_config.yaml --eval-only MODEL.WEIGHTS ./output/model_final.pth"
fi

echo ""
echo "✅ Setup complete!"
