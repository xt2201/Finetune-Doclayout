#!/usr/bin/env python3
"""
Script để download VGT pretrained models từ GitHub releases.
Download 2 models chính: VGT-pretrain-model và DiT-base
"""

import os
import argparse
import urllib.request
from pathlib import Path
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """Progress bar for download"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_from_url(url: str, save_path: str):
    """
    Download file từ URL với progress bar.
    
    Args:
        url: URL của file cần download
        save_path: Đường dẫn lưu file
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    print(f"📥 Đang download từ: {url}")
    print(f"💾 Lưu vào: {save_path}")
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=os.path.basename(save_path)) as t:
        urllib.request.urlretrieve(url, filename=save_path, reporthook=t.update_to)
    
    print(f"✅ Download thành công!\n")


def download_vgt_models(save_dir: str = "./pretrained"):
    """
    Download tất cả pretrained models cần thiết cho VGT.
    
    Bao gồm:
    1. VGT pretrain model (cho Grid Transformer)
    2. DiT base model (cho Vision Transformer)
    3. Fine-tuned models (optional)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("DOWNLOAD VGT PRETRAINED MODELS")
    print("=" * 70)
    
    # Model URLs từ GitHub releases
    models = {
        "VGT_pretrain_model.pth": {
            "url": "https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/VGT_pretrain_model.pth",
            "description": "VGT Pretrain Model (Grid Transformer)"
        },
        "publaynet_VGT_model.pth": {
            "url": "https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/publaynet_VGT_model.pth",
            "description": "VGT Fine-tuned on PubLayNet (mAP: 96.2)"
        },
        "docbank_VGT_model.pth": {
            "url": "https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/docbank_VGT_model.pth",
            "description": "VGT Fine-tuned on DocBank (mAP: 84.1)"
        },
        "D4LA_VGT_model.pth": {
            "url": "https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/D4LA_VGT_model.pth",
            "description": "VGT Fine-tuned on D4LA (mAP: 68.8)"
        },
        "doclaynet_VGT_model.pth": {
            "url": "https://github.com/AlibabaResearch/AdvancedLiterateMachinery/releases/download/v1.3.0-VGT-release/doclaynet_VGT_model.pth",
            "description": "VGT Fine-tuned on DocLayNet (mAP: 83.7)"
        }
    }
    
    # Download models
    downloaded = []
    for filename, info in models.items():
        save_path = save_dir / filename
        
        if save_path.exists():
            print(f"⏭️  {filename} đã tồn tại, bỏ qua...")
            downloaded.append(str(save_path))
            continue
        
        print(f"\n📦 {info['description']}")
        try:
            download_from_url(info['url'], str(save_path))
            downloaded.append(str(save_path))
        except Exception as e:
            print(f"❌ Lỗi khi download {filename}: {e}")
    
    return downloaded




def main():
    parser = argparse.ArgumentParser(
        description="Download VGT pretrained models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ sử dụng:
  # Download tất cả pretrained models
  python download_model.py
  
  # Download vào thư mục tùy chỉnh
  python download_model.py --save-dir /path/to/models
  
  # Download model cụ thể
  python download_model.py --models VGT_pretrain_model.pth
        """
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./pretrained",
        help="Thư mục lưu pretrained models"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        help="Danh sách models cần download (mặc định: download tất cả)"
    )
    
    args = parser.parse_args()
    
    print("\n🚀 Bắt đầu download VGT pretrained models...")
    downloaded = download_vgt_models(args.save_dir)
    
    print("\n" + "=" * 70)
    print(f"✅ Hoàn thành! Downloaded {len(downloaded)} models:")
    for path in downloaded:
        print(f"   - {path}")
    print("\n📖 Hướng dẫn sử dụng:")
    print("   1. Sử dụng VGT_pretrain_model.pth để train từ scratch")
    print("   2. Sử dụng các fine-tuned models để inference hoặc fine-tune tiếp")
    print("   3. Cập nhật đường dẫn model trong config.yml")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
