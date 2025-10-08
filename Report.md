# Báo cáo Tổng quan về Project Fine-tune Vision Grid Transformer (VGT)

## 1. Vision Grid Transformer (VGT)

### 1.1. Giới thiệu

**Vision Grid Transformer (VGT)** là một mô hình state-of-the-art cho Document Layout Analysis (DLA), được phát triển bởi Alibaba Research và công bố tại ICCV 2023. VGT sử dụng kiến trúc two-stream multi-modal, kết hợp Grid Transformer (GiT) và Vision Transformer để phân tích layout của tài liệu.

**Paper:** [Vision Grid Transformer for Document Layout Analysis (ICCV 2023)](https://arxiv.org/abs/2308.14978)

**Repository chính thức:** [AlibabaResearch/AdvancedLiterateMachinery](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/main/DocumentUnderstanding/VGT)

### 1.2. Kiến trúc

VGT bao gồm hai luồng (stream) chính:

1. **Grid Transformer (GiT)**: Xử lý thông tin 2D từ grid layout của tài liệu
   - Sử dụng Masked Grid Language Modeling (MGLM) để pre-training
   - Học semantic understanding ở mức token và segment level
   - Xử lý OCR information để tạo grid representation

2. **Vision Transformer**: Xử lý thông tin visual từ ảnh tài liệu
   - Backbone: DiT (Document Image Transformer)
   - Extract visual features từ document images

3. **Detection Head**: Cascade R-CNN để phát hiện và phân loại layout elements

### 1.3. Input và Output

**Input:**
- **Image**: Ảnh tài liệu (PNG/JPG), resize về kích thước cố định (thường 1024x1024)
- **Grid Information**: File `.pkl` chứa grid representation từ OCR
  - Được tạo từ OCR text và bounding boxes
  - Format đặc biệt cho Grid Transformer

**Output:**
- Bounding boxes của các layout elements
- Class labels cho mỗi element (tiêu đề, đoạn văn, bảng, hình ảnh, v.v.)
- Confidence scores

### 1.4. Pretrained Models

VGT cung cấp các pretrained models:

| Model | Dataset | Backbone | mAP | Link |
|-------|---------|----------|-----|------|
| VGT Pretrain | D4LA | Cascade R-CNN | - | [Download](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/VGT_pretrain_model.pth) |
| VGT | PubLayNet | Cascade R-CNN | 96.2 | [Download](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/publaynet_VGT_model.pth) |
| VGT | DocBank | Cascade R-CNN | 84.1 | [Download](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/docbank_VGT_model.pth) |
| VGT | D4LA | Cascade R-CNN | 68.8 | [Download](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/D4LA_VGT_model.pth) |
| VGT | DocLayNet | Cascade R-CNN | 83.7 | [Download](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/doclaynet_VGT_model.pth) |

## 2. Phân tích Dataset

Dataset được mô tả chi tiết trong `doc/Data_Description.md`.

### 2.1. Cấu trúc

Dataset sử dụng **format YOLO** cho object detection:

```
data/
├── train.txt          # 10,105 samples
├── val.txt            # 1,262 samples  
├── test.txt           # 1,269 samples
├── train/
│   ├── images/        # Ảnh tài liệu PNG
│   └── labels/        # File nhãn YOLO format
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 2.2. Format Nhãn (YOLO)

Mỗi file `.txt` trong thư mục `labels/` chứa nhiều dòng với format:

```
<class_id> <x_center> <y_center> <width> <height>
```

- `class_id`: ID của class (0-7), tổng 8 classes
- `x_center, y_center`: Tọa độ tâm bounding box (normalized 0-1)
- `width, height`: Kích thước bounding box (normalized 0-1)

**Ví dụ:**
```
4 0.5323 0.1299 0.8447 0.0850
1 0.2145 0.3567 0.4231 0.1234
```

### 2.3. Classes

Dataset có 8 classes (ID 0-7) tương ứng với các layout elements khác nhau trong tài liệu Việt Nam (Thông tư, Quyết định, biểu mẫu):

| Class ID | Tên | Mô tả |
|----------|-----|-------|
| 0 | O | Other/Background |
| 1 | 1 | Layout element type 1 |
| 2 | 2 | Layout element type 2 |
| 3 | 3 | Layout element type 3 |
| 4 | 4 | Layout element type 4 |
| 5 | 5 | Layout element type 5 |
| 6 | 6 | Layout element type 6 |
| 7 | 7 | Layout element type 7 |

### 2.4. Đặc điểm

- **Ngôn ngữ**: Chủ yếu tài liệu tiếng Việt
- **Loại tài liệu**: Thông tư, Quyết định, hợp đồng, biểu mẫu hành chính
- **Kích thước**: Đa dạng, cần resize về kích thước cố định khi training
- **Challenges**: 
  - Layout phức tạp với nhiều cấp bậc
  - Text tiếng Việt có dấu
  - Chất lượng scan khác nhau

## 3. Phân tích Cấu hình (`config.yml`)

File `config.yml` là trung tâm điều khiển toàn bộ quá trình huấn luyện.

*   **`wandb`**: Cấu hình cho việc logging và theo dõi thí nghiệm bằng Weights & Biases.
    *   `api_key`: Khóa xác thực tài khoản wandb.
    *   `project`: Tên project trên wandb.
    *   `job_type`: Loại công việc (ví dụ: `train`).
*   **`model`**: Cấu hình kiến trúc model.
    *   `pretrained_model_name`: Tên của model pre-trained cần tải từ Hugging Face Hub.
    *   `num_labels`: Số lượng lớp đầu ra (8).
    *   `id2label`: Mapping từ ID (số) sang tên lớp.
*   **`data`**: Cấu hình dữ liệu.
    *   `train`, `validation`, `test`: Đường dẫn đến các file `.txt` chứa danh sách ảnh.
    *   `batch_size`: Số lượng mẫu dữ liệu được xử lý trong một lần cập nhật trọng số.
*   **`training`**: Cấu hình cho quá trình huấn luyện.
    *   `num_epochs`: Tổng số lần lặp qua toàn bộ tập dữ liệu training.
    *   `learning_rate`: Tốc độ học, quyết định mức độ cập nhật trọng số của model.
    *   `optimizer`: Thuật toán tối ưu hóa (ví dụ: `AdamW`).
    *   `weight_decay`: Kỹ thuật điều chuẩn (regularization) để giảm overfitting.
    *   `warmup_ratio`: Tỷ lệ số bước "khởi động" (learning rate tăng dần) để ổn định quá trình huấn luyện.
    *   `output_dir`: Thư mục để lưu các checkpoint của model.
    *   `logging_steps`: Tần suất ghi log (ví dụ: sau mỗi 100 bước).

## 4. Hướng dẫn Huấn luyện

### 4.1. Chuẩn bị Môi trường

#### Bước 1: Cài đặt Python packages

```bash
# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

**Lưu ý**: 
- Detectron2 cần compile từ source
- Yêu cầu CUDA 10.2+ và GCC 7+
- PyTorch >= 1.9.0

#### Bước 2: Download Pretrained Models

```bash
# Download tất cả pretrained models từ GitHub releases
python download_model.py
```

Các models sẽ được download vào thư mục `./pretrained/`:
- `VGT_pretrain_model.pth` (**Bắt buộc** - pretrained Grid Transformer)
- `publaynet_VGT_model.pth` (Optional, để inference)
- `docbank_VGT_model.pth` (Optional)
- `D4LA_VGT_model.pth` (Optional)
- `doclaynet_VGT_model.pth` (Optional)

#### Bước 3: Copy VGT Source Code

VGT source code đã được copy vào `./ditod/`:

```bash
# Kiểm tra
ls ditod/
# Output: VGT.py, VGTTrainer.py, VGTbackbone.py, config.py, etc.
```

### 4.2. Chuyển Dataset sang COCO Format

**QUAN TRỌNG**: VGT sử dụng COCO format, không phải YOLO!

```bash
python convert_to_coco.py
```

Script này sẽ:
1. Đọc dataset YOLO (từ `data/train.txt`, `data/val.txt`)
2. Convert bounding boxes từ YOLO sang COCO format
3. Tạo annotations JSON: `data/annotations/{train,val,test}.json`

**COCO Format Structure:**
```json
{
  "images": [
    {
      "id": 1,
      "file_name": "image.png",
      "width": 1024,
      "height": 768
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 0,
      "bbox": [x_min, y_min, width, height],  // Absolute pixels
      "area": 12345.67,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 0, "name": "O", "supercategory": "layout"},
    {"id": 1, "name": "1", "supercategory": "layout"}
  ]
}
```

### 4.3. Cấu hình Training

#### File config.yml (Custom Settings)

```yaml
wandb:
  api_key: your_wandb_key
  project: doclayout

model:
  num_labels: 8
  
data:
  batch_size: 2  # Tùy thuộc vào GPU memory

training:
  num_epochs: 50
  learning_rate: 5.0e-5
  mixed_precision: True
```

#### File vgt_config.yaml (VGT Detectron2 Config)

```yaml
MODEL:
  META_ARCHITECTURE: "VGT"
  WEIGHTS: "./pretrained/VGT_pretrain_model.pth"
  ROI_HEADS:
    NUM_CLASSES: 8
  
SOLVER:
  IMS_PER_BATCH: 2
  BASE_LR: 0.0001
  MAX_ITER: 50000
  CHECKPOINT_PERIOD: 5000
  
DATASETS:
  TRAIN: ("vietnamese_doc_train",)
  TEST: ("vietnamese_doc_val",)
```

### 4.4. Chạy Training

#### Training cơ bản

```bash
# Single GPU
python train.py --config-file vgt_config.yaml --num-gpus 1

# Multi-GPU (4 GPUs)
python train.py --config-file vgt_config.yaml --num-gpus 4
```

#### Training với script tự động

```bash
./setup_and_train.sh
```

Script này sẽ:
1. ✅ Kiểm tra môi trường
2. 📦 Cài đặt dependencies (nếu cần)
3. 💾 Download pretrained models
4. 🔄 Convert dataset sang COCO format
5. 🚀 Bắt đầu training

#### Monitoring Training

**1. Terminal Output (Rich UI):**
```
╔══════════════════════════════════════════════════════════╗
║     Vision Grid Transformer (VGT) Training Pipeline      ║
╚══════════════════════════════════════════════════════════╝

📊 Dataset Statistics
┏━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Split   ┃ Images ┃ Annotations ┃ Categories ┃
┡━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ Train   │ 10105  │ 45678       │ 8          │
│ Val     │ 1262   │ 5432        │ 8          │
└─────────┴────────┴─────────────┴────────────┘

🚀 Starting training...
```

**2. Detectron2 Logs:**
```
[12/15 10:30:45] INFO trainer.py:215: Starting training from iteration 0
[12/15 10:31:00] INFO trainer.py:456: eta: 2:30:45  iter: 100  
    total_loss: 1.234  loss_cls: 0.456  loss_box_reg: 0.345  
    loss_rpn_cls: 0.123  loss_rpn_loc: 0.098  
    time: 0.4321s  data_time: 0.0123s  lr: 2.34e-05  max_mem: 3456M
```

**3. Weights & Biases Dashboard:**
- Truy cập: https://wandb.ai/
- Xem real-time metrics:
  - `train/total_loss`
  - `train/loss_cls`, `train/loss_box_reg`
  - `validation/bbox/AP`, `validation/bbox/AP50`
  - Learning rate curve

### 4.5. Cấu trúc Files sau Training

```
dlo_vgt/
├── output/
│   ├── model_final.pth           # Final trained model
│   ├── model_0004999.pth         # Checkpoint tại iteration 5k
│   ├── model_0009999.pth         # Checkpoint tại iteration 10k
│   ├── metrics.json              # Training metrics history
│   ├── events.out.tfevents.*     # TensorBoard logs
│   └── inference/
│       └── coco_instances_results.json  # Evaluation results
├── log/
│   └── train_*.log
└── wandb/                        # Wandb artifacts
```

### 4.6. Evaluation

```bash
# Evaluate model on validation set
python train.py \
  --config-file vgt_config.yaml \
  --eval-only \
  MODEL.WEIGHTS ./output/model_final.pth

# Hoặc checkpoint cụ thể
python train.py \
  --config-file vgt_config.yaml \
  --eval-only \
  MODEL.WEIGHTS ./output/model_0049999.pth
```

**Evaluation Metrics:**
- **bbox/AP** (mAP): Mean Average Precision (main metric)
- **bbox/AP50**: AP at IoU=0.50
- **bbox/AP75**: AP at IoU=0.75
- **bbox/APs**: AP for small objects
- **bbox/APm**: AP for medium objects
- **bbox/APl**: AP for large objects

### 4.7. Resume Training

Nếu training bị gián đoạn:

```bash
python train.py \
  --config-file vgt_config.yaml \
  --resume
```

Detectron2 sẽ tự động tìm checkpoint gần nhất trong `OUTPUT_DIR` và resume.

### 4.8. Inference trên Ảnh Mới

```python
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from ditod import add_vit_config
import cv2

# Load config
cfg = get_cfg()
add_vit_config(cfg)
cfg.merge_from_file("vgt_config.yaml")
cfg.MODEL.WEIGHTS = "./output/model_final.pth"
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # Confidence threshold

# Create predictor
predictor = DefaultPredictor(cfg)

# Load image
image = cv2.imread("test_image.png")

# Predict
outputs = predictor(image)

# Get predictions
instances = outputs["instances"]
boxes = instances.pred_boxes.tensor.cpu().numpy()
scores = instances.scores.cpu().numpy()
classes = instances.pred_classes.cpu().numpy()

print(f"Detected {len(boxes)} objects")
for box, score, cls in zip(boxes, scores, classes):
    print(f"Class {cls}: {score:.3f}, Box: {box}")
```

## 5. Troubleshooting

### 5.1. Lỗi thường gặp

**1. CUDA Out of Memory:**
```bash
# Giải pháp:
# - Giảm batch_size trong config.yml
# - Giảm image_size
# - Sử dụng gradient_accumulation_steps
```

**2. Import errors:**
```bash
# Kiểm tra cài đặt packages
pip list | grep torch
pip list | grep detectron2

# Reinstall nếu cần
pip install --force-reinstall torch torchvision
```

**3. Dataset loading errors:**
```bash
# Kiểm tra đường dẫn trong data/*.txt
head -5 data/train.txt

# Kiểm tra file labels tồn tại
ls data/train/labels/ | head -5
```

### 5.2. Tối ưu hóa Performance

**1. Sử dụng Mixed Precision:**
```yaml
training:
  mixed_precision: True  # FP16 training
```

**2. Tăng batch size với Gradient Accumulation:**
```yaml
training:
  batch_size: 2
  gradient_accumulation_steps: 4  # Effective batch size = 2 * 4 = 8
```

**3. Multi-GPU Training:**
```bash
# TODO: Implement DistributedDataParallel
# CUDA_VISIBLE_DEVICES=0,1 python train.py --multi-gpu
```

## 6. Kết quả Mong đợi

Với dataset hiện tại (10K training samples), sau 50 epochs:
- **Training Loss**: ~0.1-0.3
- **Validation Loss**: ~0.2-0.4
- **mAP**: 70-85% (tùy thuộc vào chất lượng data)

## 7. Tài liệu Tham khảo

- [VGT Paper (ICCV 2023)](https://arxiv.org/abs/2308.14978)
- [VGT GitHub Repository](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/main/DocumentUnderstanding/VGT)
- [Detectron2 Documentation](https://detectron2.readthedocs.io/)
- [Weights & Biases Docs](https://docs.wandb.ai/)

## 8. Ghi chú Quan trọng

### 8.1. VGT Model Implementation

✅ **ĐÃ TRIỂN KHAI VGT THỰC TẾ!**

Code hiện tại sử dụng **VGT architecture thực tế** từ Alibaba Research:

1. **VGT source code** đã được copy từ `AdvancedLiterateMachinery`:
   ```bash
   ditod/
   ├── VGT.py                  # VGT model architecture
   ├── VGTTrainer.py           # Custom trainer
   ├── VGTbackbone.py          # Grid Transformer backbone
   ├── VGTbeit.py              # Vision Transformer components
   ├── config.py               # VGT configs
   └── DetrDatasetMapper.py    # Data loader
   ```

2. **Training script** (`train.py`) sử dụng:
   - `VGTTrainer` từ ditod
   - Detectron2 framework
   - COCO format dataset
   - Cascade R-CNN detection head

3. **Config** (`vgt_config.yaml`):
   - VGT-specific parameters
   - Detectron2 standard configs
   - Training hyperparameters

### 8.2. Khác biệt với Placeholder

| Aspect | Placeholder (Cũ) | VGT Thực (Hiện tại) |
|--------|------------------|---------------------|
| Model | Simple CNN | Grid Transformer + Vision Transformer |
| Framework | Pure PyTorch | Detectron2 |
| Dataset | YOLO format | COCO format |
| Detection | Không có | Cascade R-CNN |
| Performance | ~50% mAP | ~70-85% mAP (expected) |

### 8.3. Dataset Requirements

**YOLO → COCO Conversion** (tự động):
```bash
python convert_to_coco.py
```

**Grid PKL files** (Optional):
- VGT có thể chạy **without grid files** (chỉ dùng visual features)
- Nếu muốn full VGT với text grid:
  ```bash
  # Sử dụng OCR để tạo grid
  python AdvancedLiterateMachinery/.../create_grid_input.py
  ```

### 8.4. Training Tips

**1. Bắt đầu với batch size nhỏ:**
```yaml
SOLVER:
  IMS_PER_BATCH: 1  # Nếu GPU memory < 12GB
```

**2. Sử dụng pretrained weights:**
```yaml
MODEL:
  WEIGHTS: "./pretrained/VGT_pretrain_model.pth"
```

**3. Monitor learning rate:**
- Nếu loss không giảm: tăng learning rate
- Nếu loss dao động mạnh: giảm learning rate

**4. Checkpoint management:**
```yaml
SOLVER:
  CHECKPOINT_PERIOD: 5000  # Save mỗi 5000 iterations
```

### 8.5. Expected Performance

Với dataset 10K Vietnamese documents:

| Metric | Iterations | mAP (Expected) |
|--------|------------|----------------|
| Baseline | 10k | 40-50% |
| Mid-training | 25k | 60-70% |
| Final | 50k | 70-85% |

**Factors:**
- Data quality: Ảnh rõ, labels chính xác → mAP cao
- Training iterations: Nhiều iterations → mAP cao hơn
- Pretrained weights: Có pretrain → converge nhanh hơn

### 8.6. Alternative Approaches

Nếu VGT quá phức tạp, có thể thử:

**YOLOv8:**
```python
from ultralytics import YOLO

model = YOLO('yolov8x.pt')
model.train(
    data='data.yaml',
    epochs=50,
    imgsz=1024,
    batch=8
)
```

**LayoutLMv3:**
```python
from transformers import LayoutLMv3ForTokenClassification
# Phù hợp nếu có OCR text
```

Nhưng **VGT vẫn là best choice** cho document layout analysis vì:
- ✅ State-of-the-art accuracy
- ✅ Chuyên biệt cho documents
- ✅ Grid Transformer cho 2D layout
- ✅ Published tại ICCV 2023
