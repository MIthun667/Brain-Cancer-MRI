import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from src.utils.logging_utils import setup_logger, print_banner
from src.data.dataset import MRIDataset
from src.data.transforms import get_transforms
from src.models.backbones import get_model, ProposedModel
from src.analysis.metrics import calculate_metrics, calculate_ece
import json

def main():
    parser = argparse.ArgumentParser(description="Evaluate MRI Classifier")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--model", type=str, default="resnet50", help="Model name")
    parser.add_argument("--dataset", type=str, default="Dataset_A", help="Test dataset name")
    parser.add_argument("--split", type=str, default="test", help="Split to evaluate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--output_name", type=str, default="eval_results", help="Output file name")
    parser.add_argument("--proposed", action="store_true", help="Use proposed model structure")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logger("EvalScript")
    
    print_banner(f"Evaluation Started: {args.model} on {args.dataset} ({args.split})")
    
    # Load data
    transform = get_transforms(mode="val")
    dataset = MRIDataset("data/splits/main_splits.csv", split=args.split, dataset_name=args.dataset, transform=transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Load model
    num_classes = len(dataset.label_map)
    if args.proposed:
        model = ProposedModel(model_name=args.model, num_classes=num_classes).to(device)
    else:
        model = get_model(model_name=args.model, num_classes=num_classes).to(device)
        
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels, _ in tqdm(dataloader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    metrics = calculate_metrics(all_labels, all_preds, all_probs)
    ece = calculate_ece(all_probs, all_labels)
    metrics["ece"] = float(ece)
    
    logger.info(f"Evaluation Metrics: {json.dumps(metrics, indent=2)}")
    
    # Save results
    os.makedirs("outputs/metrics", exist_ok=True)
    with open(f"outputs/metrics/{args.output_name}.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    logger.info(f"Results saved to outputs/metrics/{args.output_name}.json")

if __name__ == "__main__":
    main()
