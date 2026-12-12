import argparse
import torch
from torch.utils.data import DataLoader
import numpy as np
import os
from tqdm import tqdm
from src.utils.logging_utils import setup_logger, print_banner
from src.data.dataset import MRIDataset
from src.data.transforms import get_transforms
from src.data.corruption import CorruptedDataset, CORRUPTION_MAP
from src.models.backbones import get_model, ProposedModel
from src.analysis.metrics import calculate_metrics
import json

def main():
    parser = argparse.ArgumentParser(description="Run Robustness Tests")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--model", type=str, default="resnet50", help="Model name")
    parser.add_argument("--dataset", type=str, default="Dataset_A", help="Test dataset name")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--proposed", action="store_true", help="Use proposed model structure")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logger("RobustnessScript")
    
    print_banner(f"Robustness Testing: {args.model} on {args.dataset}")
    
    results = {}
    
    # Load model
    transform = get_transforms(mode="val")
    temp_ds = MRIDataset("data/splits/main_splits.csv", split="test", dataset_name=args.dataset, transform=transform)
    num_classes = len(temp_ds.label_map)
    
    if args.proposed:
        model = ProposedModel(model_name=args.model, num_classes=num_classes).to(device)
    else:
        model = get_model(model_name=args.model, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    for corruption in CORRUPTION_MAP.keys():
        results[corruption] = {}
        for severity in [1, 2, 3]:
            logger.info(f"Testing {corruption} severity {severity}")
            
            # Apply corruption
            corr_transform = get_transforms(mode="val")
            corr_ds = MRIDataset("data/splits/main_splits.csv", split="test", dataset_name=args.dataset, transform=None)
            
            # Use a custom transform that applies corruption before norm
            base_transform = get_transforms(mode="val")
            
            def full_corr_transform(img):
                img = CORRUPTION_MAP[corruption](img, severity)
                return base_transform(img)
            
            corr_ds.transform = full_corr_transform
            loader = DataLoader(corr_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
            
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for images, labels, _ in tqdm(loader, desc=f"{corruption}_{severity}"):
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    _, preds = outputs.max(1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            metrics = calculate_metrics(np.array(all_labels), np.array(all_preds))
            results[corruption][severity] = metrics["accuracy"]
            logger.info(f"Accuracy: {metrics['accuracy']:.4f}")

    # Save results
    os.makedirs("outputs/metrics", exist_ok=True)
    out_path = f"outputs/metrics/robustness_{args.model}_{args.dataset}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
    logger.info(f"Robustness results saved to {out_path}")

if __name__ == "__main__":
    main()
