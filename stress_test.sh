#!/bin/bash
set -e

echo "===================================================="
echo "         Running Robustness Stress Tests           "
echo "===================================================="

# Run robustness for Baseline
python -m src.scripts.run_robustness --checkpoint outputs/checkpoints/resnet50_Dataset_A_ce_best.pth --model resnet50 --dataset Dataset_A

# Run robustness for Proposed
python -m src.scripts.run_robustness --checkpoint outputs/checkpoints/resnet50_Dataset_A_ls_best.pth --model resnet50 --dataset Dataset_A --proposed

echo "Stress Tests Completed."
