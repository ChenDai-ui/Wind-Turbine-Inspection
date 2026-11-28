# UAV Wind Turbine Blade Defect Detection

This project studies **model selection and confidence-aware refinement** for detecting wind turbine blade defects in UAV imagery. It compares four detector configurations—Faster R-CNN, RetinaNet, YOLOv8s, and YOLOv8n—and evaluates them across accuracy, inference cost, and robustness to image degradation.

The work is based on the dissertation *A Comparative Study of Deep Learning Algorithms for Drone-based Wind Turbine Blade Defect Detection*. The dissertation PDF is not included in this repository.

## Research question

Which detector is the best fit for a given inspection setting? A UAV system must find small, low-contrast defects while operating under limits on latency and compute. A single metric such as mAP does not capture that trade-off, so this project compares detection quality, model size, FLOPs, inference speed, confidence-threshold sensitivity, and performance under simulated lighting changes and motion blur.

The target classes are **crack**, **damage**, and **erosion**. Cracks are often thin and small; erosion can have low-contrast boundaries; damage varies in size and appearance.

## Models and selection findings

| Model | mAP@0.5 | mAP@0.5:0.95 | Parameters | FPS | Selection takeaway |
| --- | ---: | ---: | ---: | ---: | --- |
| Faster R-CNN (ResNet-50-FPN) | 0.9327 | 0.5411 | 41.31M | 10.53 | Highest reported accuracy; suited to detailed or offline review where localization quality matters most. |
| RetinaNet (ResNet-50-FPN, Focal Loss) | 0.9123 | 0.5291 | 32.21M | 10.18 | One-stage comparison with hard-example weighting; intermediate accuracy and compute profile. |
| YOLOv8s | 0.8654 | 0.5123 | 11.14M | 47.76 | The dissertation identifies it as the most balanced deployment candidate. |
| YOLOv8n | 0.8123 | 0.4851 | 3.01M | 57.91 | Fastest reported inference; suited to latency- and resource-constrained UAV inference. |

The reported efficiency measurements were taken at 640 × 640 input resolution on an NVIDIA Tesla T4. They are environment-dependent and should not be treated as expected speed on other hardware.

The comparison also found that motion blur was the most disruptive tested condition. The YOLOv8 variants retained performance better under the simulated blur and lighting changes, while Faster R-CNN delivered the strongest detection accuracy. The findings support selecting a model for the deployment constraint rather than declaring one detector universally best.

## Proposed improvement: CHD-Det

The dissertation proposes a **Confidence-aware Hierarchical Detection** strategy (CHD-Det) to combine fast screening with selective high-precision review:

1. YOLOv8n handles the initial, low-cost detection pass.
2. Predictions with confidence at or above 0.05 are accepted.
3. Predictions between 0.01 and 0.05 are sent to Faster R-CNN for refinement, using a 0.20 confidence threshold.
4. Predictions below 0.01 are discarded.

This selective-refinement design aims to reserve the more expensive detector for uncertain cases. **CHD-Det is a proposed strategy, not a completed or quantitatively validated implementation in this repository.** The dissertation identifies this and real-UAV deployment as limitations and future work.

## Evaluation protocol

The dissertation describes a shared comparison using a 640 × 640 input size and a 7:2:1 train/validation/test split. It evaluates:

- Detection quality: precision, recall, mAP@0.5, and mAP@0.5:0.95.
- Efficiency: parameter count, GFLOPs, latency, and FPS.
- Confidence sensitivity: PR and F1-versus-confidence curves.
- Image robustness: simulated strong light (1.8× brightness), low light (0.4× brightness), and 15 × 15 motion blur.

The reported experiments use one dataset and simulated image disturbances; they do not establish performance on live UAV hardware or across all wind-farm conditions.

## Repository layout

- `src/train_yolov8n.py` — YOLOv8n training entry point.
- `src/train_yolov8.py` — YOLOv8s training entry point.
- `src/Colab_RetinaNet.py` — RetinaNet training workflow written for Google Colab.
- `src/train_frcnn_feature_extraction.py` — Faster R-CNN feature-extraction continuation workflow.
- `src/test_*.py` — model evaluation scripts; some are tied to Google Colab paths.
- `src/label alignment.py`, `src/route verification.py` — dataset preparation and path-check utilities.
- `configs/` — YOLO dataset configuration files.

Large datasets, checkpoints, experiment outputs, and PDFs are excluded by `.gitignore`.

## Data

The YOLO configuration expects this directory structure beneath `data/processed/`:

```text
data/processed/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

The configuration at `configs/data.yaml` defines the class order as `crack`, `damage`, `erosion`. Retrieve the dataset from the [Roboflow project](https://universe.roboflow.com/chester-v9fpr/wind-turbine-defect-detection-rtbkh/dataset/1) and check its terms before redistribution. The download script reads `ROBOFLOW_API_KEY` from the environment; do not put API keys in source files.

```bash
export ROBOFLOW_API_KEY="your-key"
python "src/roboflow download.py"
```

The downloaded directory may need to be arranged to match the structure above.

## Setup

Use Python 3.10 or newer. Install PyTorch and torchvision versions compatible with your operating system and accelerator, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Training entry points

Run commands from the repository root.

### YOLOv8n

```bash
python src/train_yolov8n.py
```

### YOLOv8s

```bash
python src/train_yolov8.py
```

Both YOLO scripts use `configs/data.yaml` and currently request the Apple Silicon `mps` device. Change the `device` and batch size in the script for your hardware. Ultralytics can fetch the pretrained YOLO checkpoint when it is not present locally. Outputs are written under `results/`.

### RetinaNet

`src/Colab_RetinaNet.py` is a Google Colab workflow, not a portable local command. In Colab, place the project and dataset at the paths configured near the top of that file, then run:

```bash
python src/Colab_RetinaNet.py
```

The script trains a ResNet-50-FPN RetinaNet with Focal Loss, custom anchors, batch size 4, and 50 epochs; it saves checkpoints every 10 epochs. Update `TRAIN_IMG`, `TRAIN_LBL`, and `DRIVE_PATH` if your Colab layout differs.

### Faster R-CNN

`src/train_frcnn_feature_extraction.py` is a **continuation** workflow that expects an epoch-50 checkpoint, rather than a fresh-training script. It currently refers to `SAVE_ROOT`, `DATA_ROOT`, `WindTurbineDataset`, and `collate_fn` without defining or importing them, so it cannot run as-is. Those paths and dataset definitions must be supplied before using it. The dissertation describes a ResNet-50-FPN Faster R-CNN with a four-class detector head and a frozen-backbone feature-extraction stage.

Its intended entry point is:

```bash
python src/train_frcnn_feature_extraction.py
```

## Reproducibility notes

- The scripts reflect different local and Colab workflows; they do not yet provide one turnkey command that reproduces the dissertation's complete four-model comparison.
- The PyTorch evaluation scripts contain hard-coded Colab paths. In addition, their displayed class-name list uses `crease` where `configs/data.yaml` and the dissertation use `crack`; verify class-name mapping before interpreting per-class plots.
- The RetinaNet and Faster R-CNN evaluation scripts estimate mAP@0.5:0.95 as a fixed multiple of mAP@0.5 rather than calculating it across IoU thresholds. Treat those displayed values as estimates, not standard COCO mAP@0.5:0.95.
- No trained weights or datasets are included. Review the licenses for the data, pretrained weights, and dependencies before redistribution or commercial use.
- No software license has been added to this repository.
