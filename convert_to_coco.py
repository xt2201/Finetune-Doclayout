"""
Convert YOLO format dataset to COCO format for VGT training.
"""

import json
import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import yaml


def yolo_to_coco_bbox(yolo_bbox, img_width, img_height):
    """
    Convert YOLO format bbox to COCO format.
    
    YOLO: [x_center, y_center, width, height] (normalized 0-1)
    COCO: [x_min, y_min, width, height] (absolute pixels)
    """
    x_center, y_center, width, height = yolo_bbox
    
    # Convert to absolute coordinates
    x_center_abs = x_center * img_width
    y_center_abs = y_center * img_height
    width_abs = width * img_width
    height_abs = height * img_height
    
    # Convert to COCO format (x_min, y_min, width, height)
    x_min = x_center_abs - width_abs / 2
    y_min = y_center_abs - height_abs / 2
    
    return [x_min, y_min, width_abs, height_abs]


def convert_yolo_to_coco(txt_file, output_json, image_dir_prefix=""):
    """
    Convert YOLO dataset to COCO format.
    
    Args:
        txt_file: Path to txt file containing image paths
        output_json: Output COCO JSON file path
        image_dir_prefix: Prefix to add to image paths
    """
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": []
    }
    
    # Load config to get class names
    with open('config.yml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create categories from id2label (COCO expects category ids starting at 1)
    id2label = config['model']['id2label']
    category_id_map = {}
    for class_id, class_name in id2label.items():
        dataset_category_id = int(class_id) + 1
        category_id_map[int(class_id)] = dataset_category_id
        coco_data["categories"].append({
            "id": dataset_category_id,
            "name": class_name,
            "supercategory": "layout"
        })
    
    # Read image paths
    with open(txt_file, 'r') as f:
        image_paths = [line.strip() for line in f if line.strip()]
    
    annotation_id = 1
    
    print(f"Converting {len(image_paths)} images to COCO format...")
    
    for image_id, img_path in enumerate(tqdm(image_paths), start=1):
        # Get image info
        full_img_path = Path(image_dir_prefix) / img_path if image_dir_prefix else Path(img_path)

        if not full_img_path.exists():
            print(f"Warning: Image not found: {full_img_path}")
            continue

        try:
            img = Image.open(full_img_path)
            img_width, img_height = img.size
        except Exception as e:
            print(f"Error loading image {full_img_path}: {e}")
            continue

        dataset_file_name = Path(img_path).as_posix()

        # Add image info
        coco_data["images"].append({
            "id": image_id,
            "file_name": dataset_file_name,
            "width": img_width,
            "height": img_height
        })
        
        # Get corresponding label file
        label_path = img_path.replace('/images/', '/labels/')
        label_path = os.path.splitext(label_path)[0] + '.txt'
        full_label_path = Path(image_dir_prefix) / label_path if image_dir_prefix else Path(label_path)

        if not full_label_path.exists():
            continue

        # Parse YOLO labels
        with open(full_label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                class_id = int(parts[0])
                if class_id not in category_id_map:
                    raise ValueError(
                        f"Class id {class_id} from {full_label_path} is not defined in config.yml id2label."
                    )
                yolo_bbox = list(map(float, parts[1:5]))
                
                # Convert to COCO bbox
                coco_bbox = yolo_to_coco_bbox(yolo_bbox, img_width, img_height)
                
                # Calculate area
                area = coco_bbox[2] * coco_bbox[3]
                
                # Add annotation
                coco_data["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id_map[class_id],
                    "bbox": coco_bbox,
                    "area": area,
                    "iscrowd": 0,
                    "segmentation": []  # VGT doesn't need segmentation
                })
                
                annotation_id += 1
    
    # Save COCO JSON
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"✅ Saved COCO format to: {output_json}")
    print(f"   Images: {len(coco_data['images'])}")
    print(f"   Annotations: {len(coco_data['annotations'])}")
    print(f"   Categories: {len(coco_data['categories'])}")


if __name__ == "__main__":
    # Convert train set
    convert_yolo_to_coco(
        txt_file="data/train.txt",
        output_json="data/annotations/train.json"
    )
    
    # Convert validation set
    convert_yolo_to_coco(
        txt_file="data/val.txt",
        output_json="data/annotations/val.json"
    )
    
    # Convert test set
    convert_yolo_to_coco(
        txt_file="data/test.txt",
        output_json="data/annotations/test.json"
    )
    
    print("\n✅ All datasets converted to COCO format!")
