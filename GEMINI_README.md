# Brain Tumor MRI Classification Research Framework

This project is a comprehensive, research-grade framework for 2D MRI brain tumor classification. It is designed to evaluate in-dataset performance, cross-dataset generalization, calibration, and uncertainty-aware selective prediction.

## Scientific Motivation
The core hypothesis of this research is: **"High in-dataset MRI classification performance does not necessarily imply reliable cross-dataset generalization or trustworthy confidence behavior."**

This framework provides the tools to empirically test this claim by training models on one dataset and evaluating them on another, while analyzing their reliability through calibration metrics and robustness tests.

## Dataset Organization
The framework supports two primary datasets:
- **Dataset A:** Bangladesh Brain Cancer MRI Dataset (located in `Brain_Cancer raw MRI data/`)
- **Dataset B:** PMRAM Bangladeshi Brain Cancer MRI Dataset (located in `PMRAM Bangladeshi Brain Cancer - MRI Dataset/`)

### Label Mapping
To ensure cross-dataset compatibility, we use a canonical mapping to 3 categories:
1. **glioma** (from `brain_glioma`, `512Glioma`)
2. **meningioma** (from `brain_menin`, `512Meningioma`)
3. **tumor** (from `brain_tumor`, `512Pituitary`)

*Note: `512Normal` in Dataset B is excluded by default to maintain class alignment with Dataset A.*

## Project Structure
```text
.
├── configs/                # YAML configuration files for all experiments
├── data/                   # Manifests, splits, and processed metadata
├── src/
│   ├── data/               # Datasets, transforms, and corruption logic
│   ├── models/             # Architecture definitions (ResNet, DenseNet, ViT)
│   ├── losses/             # Specialized research losses (Alignment, Calibration)
│   ├── engine/             # Training, evaluation, and calibration logic
│   ├── analysis/           # Metrics, Grad-CAM, UMAP, and figure generation
│   ├── utils/              # Logging, I/O, and configuration utilities
│   └── scripts/            # Executable entry points for all tasks
├── outputs/                # Results, logs, checkpoints, and figures
├── baseline.sh             # Baseline execution pipeline
├── proposed.sh             # Proposed method execution pipeline
├── run_ablation.sh         # Ablation study driver
└── stress_test.sh          # Robustness and corruption evaluation
```

## Setup and Installation
Install dependencies:
```bash
pip install -r requirements.txt
```

## Running Experiments

### 1. Data Preparation
Index the datasets and create reproducible splits:
```bash
python -m src.scripts.index_datasets
python -m src.scripts.build_splits
```

### 2. Baselines
Run standard supervised training:
```bash
bash baseline.sh
```

### 3. Proposed Method
Run the research-enhanced framework:
```bash
bash proposed.sh
```

### 4. Robustness and Ablations
```bash
bash stress_test.sh
bash run_ablation.sh
```

## Key Research Features
- **Cross-Dataset Transfer:** Train on Dataset A, test on Dataset B (and vice versa).
- **Calibration Analysis:** Temperature scaling and Expected Calibration Error (ECE) monitoring.
- **Selective Prediction:** Risk-coverage curves and uncertainty-based rejection.
- **Robustness Testing:** Evaluation under 6 types of image corruption (Blur, Noise, etc.).
- **Explainability:** Grad-CAM heatmaps and UMAP feature visualizations.

## Outputs
- `outputs/checkpoints/`: Model weights.
- `outputs/figures/`: Reliability diagrams, UMAP plots, Grad-CAM.
- `outputs/tables/`: CSV/Markdown summaries of all experiments.
- `outputs/logs/`: Rich terminal logs saved to file.

## Troubleshooting
- Ensure `timm` and `rich` are installed.
- Check `data/metadata/manifest.csv` if indexing fails.
- All scripts support `--help` for individual parameter tuning.
