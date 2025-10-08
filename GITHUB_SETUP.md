# Hướng dẫn tạo GitHub Repository và Push Code

## Bước 1: Tạo Repository trên GitHub

1. Truy cập: https://github.com/new
2. Điền thông tin:
   - **Repository name**: `Finetune-Doclayout`
   - **Description**: VGT Document Layout Analysis - Fine-tuning Pipeline for Vietnamese Documents
   - **Visibility**: Public hoặc Private (tùy chọn)
   - **KHÔNG** chọn "Add a README file"
   - **KHÔNG** chọn "Add .gitignore"
   - **KHÔNG** chọn "Choose a license"
3. Click **"Create repository"**

## Bước 2: Push Code (Chạy các lệnh sau)

```bash
cd /home/thanhnx/dlo_vgt

# Thêm remote repository
git remote add origin https://github.com/xt2201/Finetune-Doclayout.git

# Push code lên GitHub
git push -u origin main
```

## Lưu ý:
- Bạn có thể cần đăng nhập GitHub khi push lần đầu
- Nếu dùng HTTPS, có thể cần Personal Access Token thay vì password
- Tạo token tại: https://github.com/settings/tokens

## Repository đã được chuẩn bị:
✅ Git repository đã được khởi tạo
✅ .gitignore đã được cấu hình (loại bỏ models, cache, outputs)
✅ Code đã được commit
✅ Các thư mục lớn đã được ignore:
   - pretrained/ (4.7GB models)
   - output/ (training outputs)
   - wandb/ (experiment tracking)
   - detectron2/, AdvancedLiterateMachinery/, vgt_repo/ (external repos)

## Các file sẽ được push lên GitHub:
- Source code: ditod/*.py, train.py, utils.py, convert_to_coco.py
- Configuration: vgt_config.yaml, Base-RCNN-FPN.yaml, config.yml
- Documentation: README.md, QUICKSTART.txt, Report.md, doc/*.md
- Data structure: data/*.txt (train/val/test splits)
- Dependencies: requirements.txt
