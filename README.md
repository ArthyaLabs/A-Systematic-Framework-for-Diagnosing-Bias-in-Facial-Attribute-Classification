# Fairness-XAI Framework

Research pipeline linking **group-level fairness metrics** with **automated, threshold-based quantitative attribution** to explain *why* performance gaps occur—not only *that* they exist.

## Project layout

```
fairness-xai-framework/
├── configs/
│   ├── dataset.yaml
│   ├── training.yaml
│   ├── explainability.yaml
│   └── fairness.yaml
├── datasets/
│   ├── fairface.py
│   ├── celeba.py
│   ├── transforms.py
│   ├── preprocessing.py
│   └── mtcnn_masks.py
├── models/
│   ├── resnet18.py
│   ├── efficientnet.py
│   ├── mobilenetv3.py
│   ├── swin.py
│   └── model_factory.py
├── training/
│   ├── trainer.py
│   ├── losses.py
│   ├── optimizer.py
│   ├── scheduler.py
│   └── callbacks.py
├── evaluation/
│   ├── metrics.py
│   ├── subgroup_metrics.py
│   ├── fairness_metrics.py
│   ├── confusion.py
│   └── evaluation_pipeline.py
├── explainability/
│   ├── shap_analysis.py
│   ├── lime_analysis.py
│   ├── gradcam_analysis.py
│   ├── attribution_metrics.py
│   ├── attention_consistency.py
│   └── visualization.py
├── experiments/
├── figures/
├── notebooks/
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── explain.py
│   └── preprocess.py
└── README.md
```

## Study design

| Component | Specification |
|-----------|----------------|
| **Core dataset** | [FairFace](https://github.com/joojs/fairface) |
| **Transfer dataset** | [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) |
| **Task** | Binary **gender** classification |
| **Protected attribute** | **Race**: White, Black, Asian, Other |
| **Split** | Stratified **70% / 15% / 15%** on gender × race |
| **Face mask** | MTCNN landmarks → convex hull |
| **Architectures** | ResNet-18, EfficientNet-B0, MobileNetV3-Small, Swin-T |
| **Fairness (Layer A)** | DPG, EOG, APG |
| **Attribution (Layer B)** | IoU_face, FBAR, AC |
| **Decision rules (Layer C)** | ΔIoU > 0.15, FBAR < 1.5, AC < 0.7 |

## Setup

```bash
cd facialbias
py -3 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

**Preprocess** (stratified splits + MTCNN masks):

```bash
python scripts/preprocess.py
```

**Train**:

```bash
python scripts/train.py --architecture resnet18
python scripts/train.py --architecture resnet18 --synthetic   # demo without raw images
```

**Evaluate** (classification + fairness):

```bash
python scripts/evaluate.py --architecture resnet18 --synthetic
```

**Explain** (GradCAM + IoU/FBAR/AC + bias flags):

```bash
python scripts/explain.py --architecture resnet18 --synthetic
```

**Generate paper figures**:

```bash
python scripts/generate_figures.py --dataset fairface
```

**Generate publication tables**:

```bash
python scripts/generate_tables.py --dataset fairface
```

**Run timestamped experiments**:

```bash
python scripts/run_experiment.py train --dataset fairface --architecture resnet18 --synthetic
python scripts/run_experiment.py evaluate --dataset fairface --architecture resnet18 --synthetic
python scripts/run_experiment.py explain --dataset fairface --architecture resnet18 --synthetic
python scripts/run_experiment.py benchmark --dataset fairface --synthetic
python scripts/run_experiment.py compare --experiment-dirs experiments/run_a experiments/run_b
```

**Reproduce the full paper workflow**:

```bash
python scripts/reproduce_paper.py --dataset fairface --synthetic
```

## Config files

| File | Purpose |
|------|---------|
| `configs/dataset.yaml` | Paths, splits, task definition |
| `configs/training.yaml` | Epochs, LR, architectures, augmentation |
| `configs/explainability.yaml` | GradCAM, attribution thresholds, decision rules |
| `configs/fairness.yaml` | Sensitive attributes, reporting options |

## Outputs

| Path | Content |
|------|---------|
| `outputs/{dataset}/{arch}/best.pt` | Model checkpoint |
| `outputs/{dataset}/{arch}/predictions.csv` | Per-sample predictions |
| `outputs/{dataset}/{arch}/fairness_summary.json` | DPG / EOG / APG |
| `outputs/{dataset}/{arch}/attribution_metrics.csv` | IoU, FBAR per image |
| `outputs/{dataset}/{arch}/bias_anomalies.json` | Layer C flags |

See `docs/metrics.md` for formulas.
