#!/bin/bash
set -e

echo "===================================================="
echo "         Running Baseline Training Pipeline         "
echo "===================================================="

# 1. Index Datasets
python -m src.scripts.index_datasets

# 2. Build Splits
python -m src.scripts.build_splits

# 3. Train Baselines on Dataset A
for MODEL in resnet50 densenet121 efficientnet_b0 vit_tiny_patch16_224 swin_tiny_patch4_window7_224; do
    echo "--- Training $MODEL ---"
    python -m src.scripts.train --model $MODEL --dataset Dataset_A --epochs 5 --batch_size 32 --loss ce --output_dir outputs/checkpoints
    
    echo "--- Evaluating $MODEL (In-Dataset) ---"
    python -m src.scripts.evaluate --checkpoint outputs/checkpoints/${MODEL}_Dataset_A_ce_best.pth --model $MODEL --dataset Dataset_A --output_name ${MODEL}_A_in_dataset
    
    echo "--- Evaluating $MODEL (Cross-Dataset) ---"
    python -m src.scripts.evaluate --checkpoint outputs/checkpoints/${MODEL}_Dataset_A_ce_best.pth --model $MODEL --dataset Dataset_B_Raw --output_name ${MODEL}_A_to_B_cross
done

# 4. Generate Summary Table
python -m src.scripts.make_tables --mode baseline

echo "Baseline Pipeline Completed."
