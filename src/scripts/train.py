import argparse
import yaml
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.utils.logging_utils import setup_logger, print_banner, print_config_summary
from src.utils.seed import set_seed
from src.data.dataset import MRIDataset
from src.data.transforms import get_transforms
from src.models.backbones import get_model, ProposedModel
from src.engine.trainer import train_model
from src.losses.classification import LabelSmoothingLoss, FocalLoss

def main():
    parser = argparse.ArgumentParser(description="Train MRI Classifier")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--model", type=str, default="resnet50", help="Model name")
    parser.add_argument("--dataset", type=str, default="Dataset_A", help="Dataset name")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--augmentation", type=str, default="standard", help="Augmentation type")
    parser.add_argument("--loss", type=str, default="ce", help="Loss type (ce, ls, focal)")
    parser.add_argument("--output_dir", type=str, default="outputs/checkpoints", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--proposed", action="store_true", help="Use proposed model structure")
    
    args = parser.parse_args()
    set_seed(args.seed)
    
    # Load config if provided
    config = vars(args)
    if args.config:
        with open(args.config, 'r') as f:
            yaml_config = yaml.safe_load(f)
            config.update(yaml_config)
            
    print_banner(f"Training Started: {config['model']} on {config['dataset']}")
    print_config_summary(config)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logger("TrainScript")
    logger.info(f"Using device: {device}")
    
    # Data loaders
    train_transform = get_transforms(mode="train", augmentation=config['augmentation'])
    val_transform = get_transforms(mode="val")
    
    train_set = MRIDataset("data/splits/main_splits.csv", split="train", dataset_name=config['dataset'], transform=train_transform)
    val_set = MRIDataset("data/splits/main_splits.csv", split="val", dataset_name=config['dataset'], transform=val_transform)
    
    train_loader = DataLoader(train_set, batch_size=config['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=config['batch_size'], shuffle=False, num_workers=4)
    
    # Model
    num_classes = len(train_set.label_map)
    if config['proposed']:
        model = ProposedModel(model_name=config['model'], num_classes=num_classes).to(device)
    else:
        model = get_model(model_name=config['model'], num_classes=num_classes).to(device)
        
    # Optimizer and Loss
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    
    if config['loss'] == 'ce':
        criterion = nn.CrossEntropyLoss()
    elif config['loss'] == 'ls':
        criterion = LabelSmoothingLoss(classes=num_classes)
    elif config['loss'] == 'focal':
        criterion = FocalLoss()
    else:
        criterion = nn.CrossEntropyLoss()
        
    # Checkpoint Path
    os.makedirs(config['output_dir'], exist_ok=True)
    checkpoint_name = f"{config['model']}_{config['dataset']}_{config['loss']}_best.pth"
    checkpoint_path = os.path.join(config['output_dir'], checkpoint_name)
    
    # Train
    train_model(model, train_loader, val_loader, criterion, optimizer, device, config['epochs'], checkpoint_path)
    
    logger.info("Training complete.")

if __name__ == "__main__":
    main()
