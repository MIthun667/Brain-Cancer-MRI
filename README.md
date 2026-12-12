# Brain Tumor MRI Classification: Reliability Beyond Accuracy

A research framework for 2D MRI brain tumor classification that tests whether high in-dataset accuracy translates into **cross-dataset generalization** and **trustworthy confidence**.

> Hypothesis: high in-dataset MRI classification performance does not necessarily imply reliable cross-dataset generalization or trustworthy confidence behavior.

## Datasets

| | Dataset |
|---|---|
| A | Bangladesh Brain Cancer MRI Dataset |
| B | PMRAM Bangladeshi Brain Cancer MRI Dataset |

Labels are mapped to three shared classes (**glioma**, **meningioma**, **tumor/pituitary**) so models can be trained on one dataset and tested on the other. Datasets are not included in this repo.

## What it evaluates

- **Cross-dataset transfer**: train on A, test on B (and vice versa).
- **Calibration**: temperature scaling and Expected Calibration Error.
- **Selective prediction**: risk-coverage curves and uncertainty-based rejection.
- **Robustness**: six image corruption types (blur, noise and others).
- **Baselines vs. proposed method**, with ablations.

## Layout

```text
src/
  data/        datasets, transforms, corruptions
  models/      backbones (ResNet, DenseNet, ViT)
  losses/      classification losses
  engine/      training and evaluation
  analysis/    metrics
  scripts/     index datasets, build splits, train, evaluate, robustness, tables
outputs/metrics/   saved results (in-dataset and A-to-B cross-dataset)
baseline.sh  proposed.sh  run_ablation.sh  stress_test.sh
```

## Run

```bash
pip install -r requirements.txt
python -m src.scripts.index_datasets
python -m src.scripts.build_splits
bash baseline.sh        # standard supervised baselines
bash proposed.sh        # proposed method
bash stress_test.sh     # corruption robustness
bash run_ablation.sh    # ablations
```
