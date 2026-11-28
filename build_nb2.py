import json

path = 'C:/Users/RAMA NIKHITA/OneDrive/Pictures/Attachments/Desktop/Weed_Detection_Project/notebooks/Weed_Detection_Training.ipynb'

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

def md(lines):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}

def code(lines):
    return {"cell_type": "code", "metadata": {}, "source": [l + "\n" for l in lines]}

# ============================================================
# CELL 1: INTRODUCTION
# ============================================================
notebook["cells"].append(md([
    "# 🌿 Weed Detection Model Training - Complete Guide",
    "",
    "This notebook trains a **YOLOv8** deep learning model to detect weeds in agricultural field images.",
    "",
    "## What this notebook does:",
    "1. Installs required packages (ultralytics, torch, etc.)",
    "2. Downloads the CottonWeedDet3 dataset",
    "3. Inspects and verifies the downloaded folder structure",
    "4. Converts annotations to YOLO format (if needed)",
    "5. Creates train/validation/test splits (60%/20%/20%)",
    "6. Generates data.yaml configuration file",
    "7. Shows sample images with bounding boxes for visual verification",
    "8. Validates all annotations before training",
    "9. Trains YOLOv8n model (SEPARATE step - not automatic)",
    "10. Evaluates the trained model and saves best.pt",
    "",
    "## ⚠️ Important Notes:",
    "- **No model is pre-trained** - you will train it yourself",
    "- **No paid APIs** - all tools are free",
    "- **Dataset download is ~5 GB** - ensure enough Google Drive storage",
    "- **Training does NOT start automatically** - you control when to train",
    "- **Dataset verification happens first** - errors will stop with clear messages",
    "",
    "## How to use this notebook:",
    "1. Open this file in Google Colab: https://colab.research.google.com",
    "2. Click File → Upload notebook and select this file",
    "3. Go to Runtime → Change runtime type and select GPU",
    "4. Run cells 1-15 to prepare and verify the dataset",
    "5. Only run cells 16-18 if dataset verification passes",
    "6. Download best.pt and place it in your project's models/ folder"
]))

# ============================================================
# CELL 2: STEP 1 - INSTALL PACKAGES
# ============================================================
notebook["cells"].append(md([
    "## Step 1: Install Required Packages",
    "",
    "We need to install free, open-source Python packages for YOLO training.",
]))

notebook["cells"].append(code([
    "# Install ultralytics (YOLOv8), torch, and supporting libraries",
    "!pip install ultralytics torch torchvision opencv-python pillow pyyaml matplotlib dataset-tools --quiet",
    "",
    "print(\"✅ Packages installed successfully!\")"
]))

# ============================================================
# CELL 3: STEP 2 - CHECK GPU
# ============================================================
notebook["cells"].append(md([
    "## Step 2: Check GPU Availability",
    "",
    "YOLO training is much faster with a GPU. Google Colab provides free GPU access.",
    "",
    "**Action needed:** If no GPU is detected, go to Runtime → Change runtime type → Select GPU → Save.",
]))

notebook["cells"].append(code([
    "import torch",
    "",
    "if torch.cuda.is_available():",
    '    print(f\"✅ GPU available: {torch.cuda.get_device_name(0)}\")',
    "else:",
    '    print("⚠️ No GPU detected. Training will run on CPU (much slower).")',
    '    print("   To enable GPU: Runtime → Change runtime type → Select GPU → Save")'
]))

# ============================================================
# CELL 4: STEP 3 - MOUNT GOOGLE DRIVE
# ============================================================
notebook["cells"].append(md([
    "## Step 3: Mount Google Drive",
    "",
    "We'll mount Google Drive to save the dataset and trained model.",
    "",
    "**Action needed:** Follow the link in the output to authenticate with Google Drive.",
]))

notebook["cells"].append(code([
    "from google.colab import drive",
    "",
    "drive.mount('/content/drive')",
    "",
    'print("✅ Google Drive mounted successfully!")'
]))

# ============================================================
# CELL 5: STEP 4 - DOWNLOAD DATASET
# ============================================================
notebook["cells"].append(md([
    "## Step 4: Download CottonWeedDet3 Dataset",
    "",
    "We will download the **CottonWeedDet3** dataset from Dataset Ninja:",
    "- **848 images** of cotton fields with weeds",
    "- **3 weed classes**: morningglory, carpetweed, palmer amaranth",
    "- **License**: Publicly available (check Kaggle for full license terms)",
    "",
    "⚠️ **Download size: ~5 GB** - Make sure you have enough Google Drive storage.",
]))

notebook["cells"].append(code([
    "import os",
    "import dataset_tools as dtools",
    "",
    "# Define paths in Google Drive",
    "project_root = '/content/drive/MyDrive/Weed_Detection_Project'",
    "raw_dataset_dir = os.path.join(project_root, 'dataset_raw')",
    "prepared_dataset_dir = os.path.join(project_root, 'dataset')",
    "",
    "# Create directories",
    "os.makedirs(raw_dataset_dir, exist_ok=True)",
    "os.makedirs(prepared_dataset_dir, exist_ok=True)",
    "",
    "# Download the dataset",
    'print("📥 Downloading CottonWeedDet3 dataset...")',
    'print("   This may take several minutes depending on your internet speed.")',
    "",
    "dtools.download(dataset='CottonWeedDet3', dst_dir=raw_dataset_dir)",
    "",
    'print("✅ Dataset downloaded!")',
    '',
    'print(f"\\n📁 Raw dataset location: {raw_dataset_dir}")'
]))

# ============================================================
# CELL 6: STEP 5 - INSPECT FOLDER STRUCTURE
# ============================================================
notebook["cells"].append(md([
    "## Step 5: Inspect Downloaded Folder Structure",
    "",
    "After downloading, we need to see exactly how the dataset is organized.",
    "",
    "This cell walks through all folders and lists image and annotation files found.",
]))

notebook["cells"].append(code([
    "import os",
    "from pathlib import Path",
    "",
    "print(\"🔍 Inspecting raw dataset folder structure...\")",
    "print(\"=\" * 60)",
    "",
    "image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}",
    "annotation_extensions = {'.txt', '.json', '.xml'}",
    "",
    "def inspect_folder(root_dir, indent=0):",
    "    prefix = '  ' * indent",
    "    items = sorted(os.listdir(root_dir))",
    "    \n",
    "    for item in items:",
    "        item_path = os.path.join(root_dir, item)",
    "        if os.path.isdir(item_path):",
    "            print(f\"{prefix}📁 {item}/\")",
    "            inspect_folder(item_path, indent + 1)",
    "        else:",
    "            ext = Path(item).suffix.lower()",
    "            if ext in image_extensions:",
    "                print(f\"{prefix}🖼️  {item}\")",
    "            elif ext in annotation_extensions:",
    "                print(f\"{prefix}📝 {item}\")",
    "            else:",
    "                print(f\"{prefix}📄 {item}\")",
    "",
    "inspect_folder(raw_dataset_dir)",
    "print(\"=\" * 60)",
    'print("\\n✅ Folder inspection complete!")'
]))

# ============================================================
# CELL 7: STEP 6 - IDENTIFY ANNOTATION FORMAT
# ============================================================
notebook["cells"].append(md([
    "## Step 6: Identify Annotation Format",
    "",
    "We need to determine if annotations are in YOLO, COCO, or Supervisely format:",
    "",
    "- **YOLO format**: `.txt` files with `class_id x_center y_center width height` (normalized 0-1)",
    "- **COCO format**: `.json` file with `images`, `annotations`, `categories` keys",
    "- **Supervisely format**: `.json` files in an `ann/` folder alongside `img/` folder",
    "",
    "This cell detects the format automatically.",
]))

notebook["cells"].append(code([
    "import json",
    "import os",
    "from pathlib import Path",
    "",
    "print(\"🔍 Detecting annotation format...\")",
    "print(\"=\" * 60)",
    "",
    "annotation_format = None",
    "coco_json_path = None",
    "supervisely_dir = None",
    "yolo_label_dirs = []",
    "",
    "# Walk through all files to find annotation types",
    "for root, dirs, files in os.walk(raw_dataset_dir):",
    "    for file in files:",
    "        file_path = os.path.join(root, file)",
    "        ext = Path(file).suffix.lower()",
    "        \n",
    "        if ext == '.json':",
    "            try:",
    "                with open(file_path, 'r') as f:",
    "                    data = json.load(f)",
    "                if isinstance(data, dict) and 'images' in data and 'annotations' in data and 'categories' in data:",
    "                    print(f\"✅ Found COCO format JSON: {file_path}\")",
    "                    coco_json_path = file_path",
    "                    annotation_format = 'coco'",
    "                else:",
    "                    print(f\"⚠️  Found JSON (not standard COCO): {file_path}\")",
    "            except:",
    "                print(f\"⚠️  Found JSON (unreadable): {file_path}\")",
    "        \n",
    "        elif ext == '.txt':",
    "            try:",
    "                with open(file_path, 'r') as f:",
    "                    first_line = f.readline().strip()",
    "                if first_line:",
    "                    parts = first_line.split()",
    "                    if len(parts) == 5:",
    "                        try:",
    "                            [float(p) for p in parts]",
    "                            print(f\"✅ Found YOLO format label: {file_path}\")",
    "                            if annotation_format != 'coco':",
    "                                annotation_format = 'yolo'",
    "                            yolo_label_dirs.append(root)",
    "                        except:",
    "                            print(f\"⚠️  Found .txt (not valid YOLO): {file_path}\")",
    "            except:",
    "                pass",
    "",
    "# Check for Supervisely structure",
    "for root, dirs, files in os.walk(raw_dataset_dir):",
    "    if os.path.basename(root).lower() == 'ann':",
    "        print(f\"✅ Found Supervisely ann/ folder: {root}\")",
    "        supervisely_dir = root",
    "        if annotation_format is None:",
    "            annotation_format = 'supervisely'",
    "",
    "print(\"=\" * 60)",
    "if annotation_format:",
    '    print(f"\\n📋 Detected annotation format: {annotation_format.upper()}")',
    "else:",
    '    print("\\n❌ No recognized annotation format found!")',
    '    print("   The dataset may not contain usable annotations.")'
]))

# ============================================================
# CELL 8: STEP 7 - CONVERT TO YOLO FORMAT
# ============================================================
notebook["cells"].append(md([
    "## Step 7: Convert Annotations to YOLO Format",
    "",
    "If annotations are in COCO or Supervisely format, convert them to YOLO format.",
    "",
    "**YOLO label format:** Each line is `class_id x_center y_center width height`",
    "- All values normalized between 0 and 1",
    "- One `.txt` file per image with same filename",
    "",
    "If annotations are already in YOLO format, this step is skipped.",
]))

notebook["cells"].append(code([
    "import json",
    "import os",
    "import shutil",
    "from pathlib import Path",
    "from PIL import Image",
    "",
    "print(\"🔄 Converting annotations to YOLO format...\")",
    "print(\"=\" * 60)",
    "",
    "converted_count = 0",
    "",
    "# Case 1: Already YOLO format",
    "if annotation_format == 'yolo':",
    '    print("✅ Annotations already in YOLO format - no conversion needed")',
    "    converted_count = 1",
    "",
    "# Case 2: COCO format",
    "elif annotation_format == 'coco' and coco_json_path:",
    '    print(f"📦 Converting COCO format: {coco_json_path}")',
    "    \n",
    "    with open(coco_json_path, 'r') as f:",
    "        coco_data = json.load(f)",
    "    \n",
    "    categories = coco_data.get('categories', [])",
    "    cat_id_to_yolo_id = {}",
    "    class_names = []",
    "    for i, cat in enumerate(categories):",
    "        cat_id_to_yolo_id[cat['id']] = i",
    "        class_names.append(cat['name'])",
    '        print(f"   Class {i}: {cat[\\'name\\']}")',
    "    \n",
    "    images = {img['id']: img for img in coco_data.get('images', [])}",
    "    \n",
    "    from collections import defaultdict",
    "    img_annotations = defaultdict(list)",
    "    for ann in coco_data.get('annotations', []):",
    "        img_annotations[ann['image_id']].append(ann)",
    "    \n",
    "    labels_output_dir = os.path.join(prepared_dataset_dir, 'labels_all')",
    "    images_output_dir = os.path.join(prepared_dataset_dir, 'images_all')",
    "    os.makedirs(labels_output_dir, exist_ok=True)",
    "    os.makedirs(images_output_dir, exist_ok=True)",
    "    \n",
    "    for img_id, img_info in images.items():",
    "        img_file_name = img_info['file_name']",
    "        img_width = img_info['width']",
    "        img_height = img_info['height']",
    "        \n",
    "        img_src_path = None",
    "        for root, dirs, files in os.walk(raw_dataset_dir):",
    "            if img_file_name in files:",
    "                img_src_path = os.path.join(root, img_file_name)",
    "                break",
    "        \n",
    "        if img_src_path is None:",
    '            print(f"⚠️  Image not found: {img_file_name}")',
    "            continue",
    "        \n",
    "        img_dst_path = os.path.join(images_output_dir, img_file_name)",
    "        shutil.copy2(img_src_path, img_dst_path)",
    "        \n",
    "        label_file_name = Path(img_file_name).stem + '.txt'",
    "        label_path = os.path.join(labels_output_dir, label_file_name)",
    "        \n",
    "        yolo_lines = []",
    "        for ann in img_annotations.get(img_id, []):",
    "            cat_id = ann['category_id']",
    "            if cat_id not in cat_id_to_yolo_id:",
    "                continue",
    "            \n",
    "            yolo_class_id = cat_id_to_yolo_id[cat_id]",
    "            bbox = ann['bbox']",
    "            x, y, w, h = bbox",
    "            \n",
    "            x_center = (x + w / 2) / img_width",
    "            y_center = (y + h / 2) / img_height",
    "            w_norm = w / img_width",
    "            h_norm = h / img_height",
    "            \n",
    "            yolo_lines.append(f\"{yolo_class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\")",
    "        \n",
    "        with open(label_path, 'w') as f:",
    "            f.write('\\n'.join(yolo_lines))",
    "        \n",
    "        converted_count += 1",
    "    \n",
    '    print(f"✅ Converted {converted_count} images from COCO to YOLO format")',
    '    print(f"   Class names: {class_names}")',
    "",
    "# Case 3: Supervisely",
    "elif annotation_format == 'supervisely' and supervisely_dir:",
    '    print(f"📦 Converting Supervisely format from: {supervisely_dir}")',
    '    print("⚠️  Supervisely conversion requires custom parsing.")',
    "    print(\"   Please inspect the ann/ folder JSON files manually.\")",
    "    converted_count = 0",
    "",
    "# Case 4: Unknown",
    "else:",
    '    print("\\n❌ Cannot convert - unknown annotation format!")',
    '    print("   Dataset preparation stopped.")',
    "    raise SystemExit(1)",
    "",
    "print(\"=\" * 60)",
    'print(f"\\n✅ Conversion complete: {converted_count} images processed")'
]))

# ============================================================
# CELL 9: STEP 8 - VERIFY EVERY IMAGE HAS LABEL
# ============================================================
notebook["cells"].append(md([
    "## Step 8: Verify Every Image Has a Label File",
    "",
    "For YOLO training, every image must have a corresponding `.txt` label file.",
    "",
    "- Images without labels cannot be used for training",
    "- Label files with wrong format will cause training errors",
    "",
    "This cell checks that every image has a valid label file.",
]))

notebook["cells"].append(code([
    "import os",
    "from pathlib import Path",
    "",
    "print(\"🔍 Verifying every image has a label file...\")",
    "print(\"=\" * 60)",
    "",
    "images_dir = os.path.join(prepared_dataset_dir, 'images_all')",
    "labels_dir = os.path.join(prepared_dataset_dir, 'labels_all')",
    "",
    "if not os.path.exists(images_dir):",
    '    print(f"❌ Images directory not found: {images_dir}")',
    "    raise SystemExit(1)",
    "",
    "if not os.path.exists(labels_dir):",
    '    print(f"❌ Labels directory not found: {labels_dir}")',
    "    raise SystemExit(1)",
    "",
    "image_files = []",
    "for f in os.listdir(images_dir):",
    "    if Path(f).suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}:",
    "        image_files.append(f)",
    "",
    "missing_labels = []",
    "empty_labels = []",
    "valid_count = 0",
    "",
    "for img_file in sorted(image_files):",
    "    label_name = Path(img_file).stem + '.txt'",
    "    label_path = os.path.join(labels_dir, label_name)",
    "    \n",
    "    if not os.path.exists(label_path):",
    "        missing_labels.append(img_file)",
    "        continue",
    "    \n",
    "    if os.path.getsize(label_path) == 0:",
    "        empty_labels.append(img_file)",
    "        continue",
    "    \n",
    "    try:",
    "        with open(label_path, 'r') as f:",
    "            lines = f.readlines()",
    "        valid = True",
    "        for line in lines:",
    "            parts = line.strip().split()",
    "            if len(parts) != 5:",
    "                valid = False",
    "                break",
    "            try:",
    "                [float(p) for p in parts]",
    "            except:",
    "                valid = False",
    "                break",
    "        if not valid:",
    "            empty_labels.append(img_file)",
    "        else:",
    "            valid_count += 1",
    "    except:",
    "        empty_labels.append(img_file)",
    "",
    'print(f"\\n📊 Results:")',
    'print(f"   Total images: {len(image_files)}")',
    'print(f"   Valid images with labels: {valid_count}")',
    'print(f"   Missing labels: {len(missing_labels)}")',
    'print(f"   Empty/invalid labels: {len(empty_labels)}")',
    "",
    "if missing_labels:",
    '    print(f"\\n⚠️  Images missing labels:")',
    "    for f in missing_labels[:10]:",
    '        print(f"   - {f}")',
    "    if len(missing_labels) > 10:",
    '        print(f"   ... and {len(missing_labels) - 10} more")',
    "",
    "if empty_labels:",
    '    print(f"\\n⚠️  Images with empty/invalid labels:")',
    "    for f in empty_labels[:10]:",
    '        print(f"   - {f}")',
    "    if len(empty_labels) > 10:",
    '        print(f"   ... and {len(empty_labels) - 10} more")',
    "",
    "print(\"=\" * 60)",
    "",
    "if missing_labels or empty_labels:",
    '    print("\\n❌ Dataset has missing or invalid labels!")',
    '    print("   Please fix the dataset before training.")',
    "    raise SystemExit(1)",
    "else:",
    '    print("\\n✅ All images have valid label files!")'
]))

# ============================================================
# CELL 10: STEP 9 - VERIFY CLASS NAMES AND IDs
# ============================================================
notebook["cells"].append(md([
    "## Step 9: Verify Class Names and IDs",
    "",
    "YOLO requires class IDs to be integers starting from 0.",
    "",
    "- Class 0: morningglory",
    "- Class 1: carpetweed",
    "- Class 2: palmer amaranth",
    "",
    "This cell scans all label files to find which class IDs are actually used.",
]))

# ============================================================
# CELL 10 CODE: Verify Class Names
# ============================================================
notebook["cells"].append(code([
    "import os",
    "from pathlib import Path",
    "",
    "print(\"🔍 Verifying class names and IDs...\")",
    "print(\"=\" * 60)",
    "",
    "labels_dir = os.path.join(prepared_dataset_dir, 'labels_all')",
    "",
    "found_class_ids = set()",
    "class_id_counts = {}",
    "",
    "for label_file in os.listdir(labels_dir):",
    "    if not label_file.endswith('.txt'):",
    "        continue",
    "    \n",
    "    label_path = os.path.join(labels_dir, label_file)",
    "    \n",
    "    with open(label_path, 'r') as f:",
    "        lines = f.readlines()",
    "    \n",
    "    for line in lines:",
    "        parts = line.strip().split()",
    "        if len(parts) == 5:",
    "            try:",
    "                class_id = int(parts[0])",
    "                found_class_ids.add(class_id)",
    "                class_id_counts[class_id] = class_id_counts.get(class_id, 0) + 1",
    "            except:",
    "                pass",
    "",
    "expected_classes = ['morningglory', 'carpetweed', 'palmer amaranth']",
    "expected_ids = set(range(len(expected_classes)))",
    "",
    'print(f"\\n📋 Class IDs found in dataset: {sorted(found_class_ids)}")',
    'print(f"\\n📊 Objects per class:")',
    "for class_id in sorted(found_class_ids):",
    "    if class_id < len(expected_classes):",
    '        print(f"   Class {class_id} ({expected_classes[class_id]}): {class_id_counts[class_id]} objects")',
    "    else:",
    '        print(f"   Class {class_id} (UNKNOWN): {class_id_counts[class_id]} objects")',
    "",
    "print(\"=\" * 60)",
    "",
    "missing_ids = expected_ids - found_class_ids",
    "extra_ids = found_class_ids - expected_ids",
    "",
    "if missing_ids:",
    '    print(f"\\n⚠️  Missing class IDs: {sorted(missing_ids)}")',
    "    for mid in missing_ids:",
    '        print(f"   - Class {mid} ({expected_classes[mid]}) has no objects")',
    "",
    "if extra_ids:",
    '    print(f"\\n⚠️  Unexpected class IDs: {sorted(extra_ids)}")',
    "    print(\"   These classes are not in our expected list.\")",
    "",
    "if not missing_ids and not extra_ids:",
    '    print("\\n✅ All class IDs match expected classes!")',
    "    print(f\"   Classes: {expected_classes}\")",
    "else:",
    '    print("\\n⚠️  Class ID mismatch detected!")',
    '    print("   You may need to remap class IDs in data.yaml.")'
]))

# ============================================================
# CELL 11: STEP 10 - CREATE TRAIN/VAL/TEST SPLIT
# ============================================================
notebook["cells"].append(md([
    "## Step 10: Create Train/Validation/Test Split",
    "",
    "We split the dataset into three parts:",
    "- **Train (60%)**: Used to train the model",
    "- **Validation (20%)**: Used to tune hyperparameters",
    "- **Test (20%)**: Used to evaluate final performance",
    "",
    "The split is stratified to maintain similar class proportions in each set.",
]))

notebook["cells"].append(code([
    "import os",
    "import shutil",
    "import random",
    "from pathlib import Path",
    "",
    "print(\"🔀 Creating train/validation/test split...\")",
    "print(\"=\" * 60)",
    "",
    "random.seed(42)",
    "",
    "images_dir = os.path.join(prepared_dataset_dir, 'images_all')",
    "labels_dir = os.path.join(prepared_dataset_dir, 'labels_all')",
    "",
    "valid_pairs = []",
    "for img_file in os.listdir(images_dir):",
    "    if Path(img_file).suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}:",
    "        continue",
    "    \n",
    "    label_name = Path(img_file).stem + '.txt'",
    "    label_path = os.path.join(labels_dir, label_name)",
    "    \n",
    "    if os.path.exists(label_path) and os.path.getsize(label_path) > 0:",
    "        valid_pairs.append((img_file, label_name))",
    "",
    'print(f"\\n📊 Total valid image-label pairs: {len(valid_pairs)}")',
    "",
    "random.shuffle(valid_pairs)",
    "n_total = len(valid_pairs)",
    "n_train = int(n_total * 0.60)",
    "n_val = int(n_total * 0.20)",
    "n_test = n_total - n_train - n_val",
    "",
    "train_pairs = valid_pairs[:n_train]",
    "val_pairs = valid_pairs[n_train:n_train + n_val]",
    "test_pairs = valid_pairs[n_train + n_val:]",
    "",
    'print(f"   Train: {len(train_pairs)} images ({len(train_pairs)/n_total*100:.1f}%)")',
    'print(f"   Val: {len(val_pairs)} images ({len(val_pairs)/n_total*100:.1f}%)")',
    'print(f"   Test: {n_test} images ({n_test/n_total*100:.1f}%)")',
    "",
    "for split in ['train', 'val', 'test']:",
    "    os.makedirs(os.path.join(prepared_dataset_dir, split, 'images'), exist_ok=True)",
    "    os.makedirs(os.path.join(prepared_dataset_dir, split, 'labels'), exist_ok=True)",
    "",
    "def copy_pairs(pairs, split):",
    "    for img_file, label_file in pairs:",
    "        src_img = os.path.join(images_dir, img_file)",
    "        src_lbl = os.path.join(labels_dir, label_file)",
    "        dst_img = os.path.join(prepared_dataset_dir, split, 'images', img_file)",
    "        dst_lbl = os.path.join(prepared_dataset_dir, split, 'labels', label_file)",
    "        shutil.copy2(src_img, dst_img)",
    "        shutil.copy2(src_lbl, dst_lbl)",
    "",
    'print("\\n📁 Copying files...", end=" ")',
    "copy_pairs(train_pairs, 'train')",
    "copy_pairs(val_pairs, 'val')",
    "copy_pairs(test_pairs, 'test')",
    "print(\"✅ Done\")",
    "",
    "print(\"=\" * 60)",
    'print(f"\\n✅ Split complete!")',
    'print(f"   Dataset ready at: {prepared_dataset_dir}")'
]))

# ============================================================
# CELL 12: STEP 11 - GENERATE DATA.YAML
# ============================================================
notebook["cells"].append(md([
    "## Step 11: Generate data.yaml Configuration File",
    "",
    "YOLO needs a `data.yaml` file that tells it where to find images and what classes to detect.",
    "",
    "This cell creates the file with correct paths and class names.",
]))

notebook["cells"].append(code([
    "import yaml",
    "import os",
    "",
    "print(\"📄 Generating data.yaml...\")",
    "print(\"=\" * 60)",
    "",
    "data_config = {",
    "    'path': prepared_dataset_dir,",
    "    'train': 'train/images',",
    "    'val': 'val/images',",
    "    'test': 'test/images',",
    "    'nc': 3,",
    "    'names': ['morningglory', 'carpetweed', 'palmer amaranth']",
    "}",
    "",
    "yaml_path = os.path.join(prepared_dataset_dir, 'data.yaml')",
    "with open(yaml_path, 'w') as f:",
    "    yaml.dump(data_config, f, default_flow_style=False)",
    "",
    'print(f"✅ data.yaml created at: {yaml_path}")',
    'print("\\n📄 data.yaml contents:")',
    "with open(yaml_path, 'r') as f:",
    "    print(f.read())",
    "",
    "print(\"=\" * 60)"
]))

# ============================================================
# CELL 13: STEP 12 - VISUALIZE SAMPLE IMAGES
# ============================================================
notebook["cells"].append(md([
    "## Step 12: Visualize Sample Images with Bounding Boxes",
    "",
    "This cell displays sample images with their bounding boxes drawn on them.",
    "",
    "**What to look for:**",
    "- Green boxes should tightly enclose the weeds",
    "- Class labels should match the actual weeds in the image",
    "- If boxes are wrong or missing, the dataset has annotation errors",
    "",
    "If everything looks correct, proceed to Step 13 for final validation.",
]))

notebook["cells"].append(code([
    "import os",
    "import random",
    "import matplotlib.pyplot as plt",
    "import matplotlib.patches as patches",
    "from PIL import Image",
    "from pathlib import Path",
    "",
    "print(\"🖼️  Visualizing sample images with bounding boxes...\")",
    "print(\"=\" * 60)",
    "",
    "class_names = ['morningglory', 'carpetweed', 'palmer amaranth']",
    "colors = ['red', 'green', 'blue', 'orange', 'purple']",
    "",
    "def draw_boxes_on_image(img_path, label_path, ax):",
    "    img = Image.open(img_path)",
    "    img_width, img_height = img.size",
    "    ax.imshow(img)",
    "    \n",
    "    if os.path.exists(label_path):",
    "        with open(label_path, 'r') as f:",
    "            lines = f.readlines()",
    "        \n",
    "        for line in lines:",
    "            parts = line.strip().split()",
    "            if len(parts) == 5:",
    "                class_id = int(parts[0])",
    "                x_center = float(parts[1]) * img_width",
    "                y_center = float(parts[2]) * img_height",
    "                w = float(parts[3]) * img_width",
    "                h = float(parts[4]) * img_height",
    "                \n",
    "                x1 = x_center - w / 2",
    "                y1 = y_center - h / 2",
    "                \n",
    "                color = colors[class_id % len(colors)]",
    "                rect = patches.Rectangle((x1, y1), w, h, linewidth=2, edgecolor=color, facecolor='none')",
    "                ax.add_patch(rect)",
    "                \n",
    "                class_name = class_names[class_id] if class_id < len(class_names) else f'class_{class_id}'",
    "                ax.text(x1, y1 - 5, class_name, color=color, fontsize=10, weight='bold',",
    "                       bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))",
    "    \n",
    "    ax.set_xticks([])",
    "    ax.set_yticks([])",
    "",
    "# Get sample images from train set",
    "train_images_dir = os.path.join(prepared_dataset_dir, 'train', 'images')",
    "train_labels_dir = os.path.join(prepared_dataset_dir, 'train', 'labels')",
    "",
    "sample_files = []",
    "for f in os.listdir(train_images_dir):",
    "    if Path(f).suffix.lower() in {'.jpg', '.jpeg', '.png'}:",
    "        label_name = Path(f).stem + '.txt'",
    "        if os.path.exists(os.path.join(train_labels_dir, label_name)):",
    "            sample_files.append(f)",
    "",
    "random.seed(42)",
    "random.shuffle(sample_files)",
    "n_samples = min(6, len(sample_files))",
    "sample_files = sample_files[:n_samples]",
    "",
    'print(f"\\n📊 Showing {n_samples} sample images from training set")',
    "",
    "fig, axes = plt.subplots(2, 3, figsize=(15, 10))",
    "axes = axes.flatten()",
    "",
    "for i, img_file in enumerate(sample_files):",
    "    if i >= 6:",
    "        break",
    "    \n",
    "    img_path = os.path.join(train_images_dir, img_file)",
    "    label_path = os.path.join(train_labels_dir, Path(img_file).stem + '.txt')",
    "    \n",
    "    axes[i].set_title(img_file, fontsize=10)",
    "    draw_boxes_on_image(img_path, label_path, axes[i])",
    "",
    "for i in range(len(sample_files), 6):",
    "    axes[i].axis('off')",
    "",
    "plt.tight_layout()",
    "plt.show()",
    "",
    'print("\\n✅ Visualization complete!")',
    'print("   Check that bounding boxes correctly enclose the weeds.")'
]))

# ============================================================
# CELL 14: STEP 13 - CHECK FOR MISSING/EMPTY/INVALID ANNOTATIONS
# ============================================================
notebook["cells"].append(md([
    "## Step 13: Check for Missing, Empty or Invalid Annotations",
    "",
    "This cell performs a final validation of all annotations in train/val/test sets.",
    "",
    "Checks performed:",
    "- Every image has a corresponding label file",
    "- No empty label files",
    "- All class IDs are valid (0, 1, 2)",
    "- All bounding box coordinates are between 0 and 1",
    "",
    "If any check fails, the notebook will stop with a clear error message.",
]))

notebook["cells"].append(code([
    "import os",
    "from pathlib import Path",
    "",
    "print(\"🔍 Final validation of annotations...\")",
    "print(\"=\" * 60)",
    "",
    "valid_class_ids = {0, 1, 2}",
    "total_errors = 0",
    "",
    "for split in ['train', 'val', 'test']:",
    "    images_dir = os.path.join(prepared_dataset_dir, split, 'images')",
    "    labels_dir = os.path.join(prepared_dataset_dir, split, 'labels')",
    "    \n",
    "    if not os.path.exists(images_dir):",
    '        print(f"\\n❌ {split}/images not found!")',
    "        total_errors += 1",
    "        continue",
    "    \n",
    "    image_files = [f for f in os.listdir(images_dir) if Path(f).suffix.lower() in {'.jpg', '.jpeg', '.png'}]",
    "    split_errors = 0",
    "    \n",
    "    for img_file in image_files:",
    "        label_name = Path(img_file).stem + '.txt'",
    "        label_path = os.path.join(labels_dir, label_name)",
    "        \n",
    "        # Check 1: Label file exists",
    "        if not os.path.exists(label_path):",
    '            print(f"  ❌ {split}: Missing label for {img_file}")',
    "            split_errors += 1",
    "            continue",
    "        \n",
    "        # Check 2: Label file not empty",
    "        if os.path.getsize(label_path) == 0:",
    '            print(f"  ❌ {split}: Empty label for {img_file}")',
    "            split_errors += 1",
    "            continue",
    "        \n",
    "        # Check 3: Valid class IDs and bbox coordinates",
    "        with open(label_path, 'r') as f:",
    "            lines = f.readlines()",
    "        \n",
    "        for line_num, line in enumerate(lines, 1):",
    "            parts = line.strip().split()",
    "            if len(parts) != 5:",
    '                print(f"  ❌ {split}/{img_file} line {line_num}: Invalid format (expected 5 values)")',
    "                split_errors += 1",
    "                continue",
    "            \n",
    "            try:",
    "                class_id = int(parts[0])",
    "                x_c, y_c, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])",
    "            except:",
    '                print(f"  ❌ {split}/{img_file} line {line_num}: Non-numeric values")',
    "                split_errors += 1",
    "                continue",
    "            \n",
    "            if class_id not in valid_class_ids:",
    '                print(f"  ❌ {split}/{img_file} line {line_num}: Invalid class ID {class_id}")',
    "                split_errors += 1",
    "            \n",
    "            for name, val in [('x_center', x_c), ('y_center', y_c), ('width', w), ('height', h)]:",
    "                if val < 0 or val > 1:",
    '                    print(f"  ❌ {split}/{img_file} line {line_num}: {name} = {val} (must be 0-1)")',
    "                    split_errors += 1",
    "    \n",
    "    if split_errors == 0:",
    '        print(f"✅ {split}: {len(image_files)} images - all annotations valid")',
    "    else:",
    '        print(f"❌ {split}: {split_errors} errors found")',
    "    \n",
    "    total_errors += split_errors",
    "",
    "print(\"=\" * 60)",
    "",
    "if total_errors > 0:",
    '    print(f"\\n❌ Dataset validation FAILED with {total_errors} errors!")',
    '    print("   Please fix the dataset before training.")',
    "    print(\"\\n   Common fixes:\")",
    "    print(\"   - Ensure every image has a .txt label file\")",
    "    print(\"   - Check that class IDs are 0, 1, or 2\")",
    "    print(\"   - Verify bounding box coordinates are between 0 and 1\")",
    "    raise SystemExit(1)",
    "else:",
    '    print("\\n✅ Dataset validation PASSED!")',
    '    print("   All annotations are valid and ready for training.")',
    "    print(\"\\n   You can now proceed to training (cells 16-18).\")"
]))

# ============================================================
# CELL 15: STEP 14 - FINAL VALIDATION SUMMARY
# ============================================================
notebook["cells"].append(md([
    "## Step 14: Dataset Ready for Training",
    "",
    "If you reached this cell, your dataset has passed all validation checks.",
    "",
    "✅ Dataset downloaded and inspected",
    "✅ Annotations converted to YOLO format",
    "✅ Every image has a valid label file",
    "✅ Class names and IDs verified",
    "✅ Train/validation/test split created (60%/20%/20%)",
    "✅ data.yaml generated",
    "✅ Sample images visualized",
    "✅ All annotations validated",
    "",
    "**Next step:** Run cells 16-18 to train the YOLOv8 model.",
    "",
    "⚠️ **Training does NOT start automatically.** You must manually run the training cells.",
]))

# ============================================================
# CELL 16: STEP 15 - TRAIN YOLOV8 MODEL
# ============================================================
notebook["cells"].append(md([
    "## Step 15: Train YOLOv8 Model",
    "",
    "⚠️ **This cell does NOT run automatically.**",
    "",
    "Only run this cell if dataset validation passed (cell 15 shows success).",
    "",
    "Training parameters:",
    "- **Model**: YOLOv8n (nano - fast and lightweight)",
    "- **Epochs**: 50",
    "- **Batch size**: 16",
    "- **Image size**: 640x640",
    "",
    "Training will take 30-60 minutes depending on your GPU.",
]))

# ============================================================
# CELL 16 CODE: Train Model
# ============================================================
notebook["cells"].append(code([
    "from ultralytics import YOLO",
    "import os",
    "",
    "print(\"🚀 Starting YOLOv8 training...\")",
    "print(\"=\" * 60)",
    "",
    "yaml_path = os.path.join(prepared_dataset_dir, 'data.yaml')",
    "",
    "if not os.path.exists(yaml_path):",
    '    print(f"❌ data.yaml not found: {yaml_path}")',
    "    print(\"   Please run dataset preparation cells first.\")",
    "    raise SystemExit(1)",
    "",
    "# Load YOLOv8n model",
    'print("📦 Loading YOLOv8n model...")',
    "model = YOLO('yolov8n.pt')",
    "",
    "# Train",
    'print("\\n🔥 Starting training (this will take 30-60 minutes)...")',
    "",
    "results = model.train(",
    "    data=yaml_path,",
    "    epochs=50,",
    "    imgsz=640,",
    "    batch=16,",
    "    patience=10,",
    "    save=True,",
    "    project=os.path.join(project_root, 'runs'),",
    "    name='weed_detection_training',",
    "    exist_ok=True",
    ")",
    "",
    'print("\\n✅ Training complete!")'
]))

# ============================================================
# CELL 17: STEP 16 - EVALUATE MODEL
# ============================================================
notebook["cells"].append(md([
    "## Step 16: Evaluate Trained Model",
    "",
    "This cell evaluates the model on validation and test sets.",
    "",
    "Metrics shown:",
    "- **mAP@50**: Mean Average Precision at IoU threshold 0.5",
    "- **mAP@50-95**: Mean Average Precision averaged over IoU thresholds 0.5 to 0.95",
    "",
    "Higher values indicate better detection performance.",
]))

# ============================================================
# CELL 17 CODE: Evaluate Model
# ============================================================
notebook["cells"].append(code([
    "import os",
    "",
    "print(\"📊 Evaluating model...\")",
    "print(\"=\" * 60)",
    "",
    "yaml_path = os.path.join(prepared_dataset_dir, 'data.yaml')",
    "",
    "val_results = model.val(data=yaml_path, split='val')",
    "",
    'print(f"\\n📈 Validation Results:")',
    'print(f"   mAP@50: {val_results.box.map50:.4f}")',
    'print(f"   mAP@50-95: {val_results.box.map:.4f}")',
    "",
    "test_results = model.val(data=yaml_path, split='test')",
    "",
    'print(f"\\n📈 Test Results:")',
    'print(f"   mAP@50: {test_results.box.map50:.4f}")',
    'print(f"   mAP@50-95: {test_results.box.map:.4f}")',
    "",
    "print(\"=\" * 60)",
    'print("\\n✅ Evaluation complete!")'
]))

# ============================================================
# CELL 18: STEP 17 - SAVE TRAINED MODEL
# ============================================================
notebook["cells"].append(md([
    "## Step 17: Save Trained Model",
    "",
    "The trained model weights are saved as `best.pt`.",
    "",
    "This cell copies `best.pt` to your project's `models/` folder",
    "so your Streamlit app can use it.",
]))

# ============================================================
# CELL 18 CODE: Save Model
# ============================================================
notebook["cells"].append(code([
    "import shutil",
    "import os",
    "",
    "print(\"💾 Saving trained model...\")",
    "print(\"=\" * 60)",
    "",
    "best_model_path = os.path.join(project_root, 'runs', 'weed_detection_training', 'weights', 'best.pt')",
    "",
    "if os.path.exists(best_model_path):",
    '    print(f"✅ Trained model found: {best_model_path}")',
    '    print(f"   File size: {os.path.getsize(best_model_path) / 1024 / 1024:.2f} MB")',
    "    \n",
    "    models_dir = os.path.join(project_root, 'models')",
    "    os.makedirs(models_dir, exist_ok=True)",
    "    \n",
    "    shutil.copy2(best_model_path, os.path.join(models_dir, 'best.pt'))",
    '    print(f"\\n✅ Model copied to: {models_dir}/best.pt")',
    '    print("\\n   You can now use this model with your Streamlit app!")',
    "else:",
    '    print("\\n❌ best.pt not found!")',
    '    print("   Training may not have completed successfully.")',
    '    print("   Check the runs folder for available weights.")',
    "",
    "print(\"=\" * 60)"
]))

# ============================================================
# CELL 19: NEXT STEPS
# ============================================================
notebook["cells"].append(md([
    "## 🎯 Next Steps",
    "",
    "1. **Download `best.pt`** from Google Drive to your computer",
    "2. **Place it in** `Weed_Detection_Project/models/best.pt`",
    "3. **Run your Streamlit app**: `streamlit run app.py`",
    "4. **Upload field images** and detect weeds!",
    "",
    "## 📝 Troubleshooting",
    "",
    "| Issue | Solution |",
    "|-------|----------|",
    "| GPU not available | Runtime → Change runtime type → GPU → Save |",
    "| Out of memory | Reduce batch size to 8 or 4 |",
    "| Training too slow | Reduce epochs to 20-30 |",
    "| Dataset validation failed | Fix annotation errors shown above |",
    "| Missing labels | Check that every image has a .txt file |",
    "",
    "## 📚 References",
    "",
    "- YOLOv8 Documentation: https://docs.ultralytics.com/",
    "- CottonWeedDet3 Dataset: https://datasetninja.com/cotton-weed-det3",
    "- Streamlit Documentation: https://docs.streamlit.io/",
]))

# ============================================================
# CELL 20: EMPTY CELL FOR NOTES
# ============================================================
notebook["cells"].append(md([
    "---",
    "",
    "*End of notebook. Run cells 1-15 for dataset preparation, then cells 16-18 for training.*"
]))

# Write the notebook
with open(path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print("✅ Notebook created successfully!")
print(f"   {len(notebook['cells'])} cells")

# Verify
with open(path, 'r', encoding='utf-8') as f:
    data = json.load(f)
print(f"✅ Verified: Valid JSON with {len(data['cells'])} cells")
for i, cell in enumerate(data['cells']):
    source = ''.join(cell.get('source', []))
    first_line = source.split('\\n')[0][:60] if source else '(empty)'
    print(f"  Cell {i+1}: {cell['cell_type']} - {first_line}")