#!/bin/bash
set -e

echo "===================================================="
echo "         Running Proposed Research Pipeline        "
echo "===================================================="

# 1. Train Proposed Model (with Adapter) on Dataset A
python -m src.scripts.train --model resnet50 --dataset Dataset_A --epochs 20 --batch_size 32 --loss ls --proposed --output_dir outputs/checkpoints

# 2. Evaluate Proposed Model on Dataset A
python -m src.scripts.evaluate --checkpoint outputs/checkpoints/resnet50_Dataset_A_ls_best.pth --model resnet50 --dataset Dataset_A --proposed --output_name proposed_A_in_dataset

# 3. Evaluate Proposed Cross-Dataset (A to B_Raw)
python -m src.scripts.evaluate --checkpoint outputs/checkpoints/resnet50_Dataset_A_ls_best.pth --model resnet50 --dataset Dataset_B_Raw --proposed --output_name proposed_A_to_B_cross

# 4. Extract Features and Generate UMAP (to be implemented)
# python -m src.scripts.extract_embeddings --checkpoint outputs/checkpoints/resnet50_Dataset_A_ls_best.pth --model resnet50 --proposed

echo "Proposed Pipeline Completed."
