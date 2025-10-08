"""
Utility functions cho VGT training pipeline
"""

import yaml
from pathlib import Path


def load_config(config_path='config.yml'):
    """
    Tải cấu hình từ file YAML.

    Args:
        config_path (str): Đường dẫn đến file config.yml.

    Returns:
        dict: Dictionary chứa các thông số cấu hình.
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def save_config(config, save_path):
    """
    Lưu cấu hình vào file YAML.
    
    Args:
        config (dict): Dictionary cấu hình cần lưu
        save_path (str): Đường dẫn file output
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
