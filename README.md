# Wind Turbine Inspection

Computer vision experiments for detecting defects in wind turbine images. The repository contains YOLOv8 training scripts and Faster R-CNN / RetinaNet training and evaluation scripts.

## Repository contents

- `src/` — training, evaluation, data preparation, and dataset download scripts.
- `configs/` — YOLO dataset configuration templates.
- `requirements.txt` — Python package dependencies.

Image datasets, trained weights, experiment outputs, and source PDFs are intentionally excluded from Git. Obtain the dataset through its [Roboflow project](https://universe.roboflow.com/chester-v9fpr/wind-turbine-defect-detection-rtbkh/dataset/1) and confirm its terms before redistribution. Place the processed YOLO dataset under `data/processed/` with `train/images`, `train/labels`, `valid/images`, `valid/labels`, `test/images`, and `test/labels` subfolders. The class order in `configs/data.yaml` is `crack`, `damage`, `erosion`.

## Setup

Use Python 3.10 or newer. Install PyTorch and torchvision versions appropriate for your operating system and accelerator, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Windows, activate the environment with `.venv\\Scripts\\activate`.

## Download data from Roboflow

Set an API key in your shell; do not put it in source code or commit it:

```bash
export ROBOFLOW_API_KEY="your-key"
python "src/roboflow download.py"
```

The Roboflow download script fetches dataset version 1. Check the output path and arrange the files to match the directory layout above if needed.

## Train YOLOv8

From the project root, run one of:

```bash
python src/train_yolov8n.py
python src/train_yolov8.py
```

These scripts expect an Apple Silicon Mac with MPS available, and their training results are written under `results/`. Adjust the `device` and batch size in the script for your hardware. Ultralytics can download the named pretrained checkpoint when it is not already available locally.

## Notes

- The Faster R-CNN and RetinaNet scripts were developed for different local or Google Colab workflows and may need their checkpoint and data paths adjusted before use.
- No trained model weights are included. Review the licenses of the datasets, pretrained models, and dependencies before redistribution or commercial use.
- The project does not yet include a formal software license; all rights are reserved unless a license is added.
