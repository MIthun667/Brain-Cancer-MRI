import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os

class MRIDataset(Dataset):
    """Custom Dataset for Brain Tumor MRI classification."""
    def __init__(self, csv_path, split="train", dataset_name=None, transform=None, label_map=None):
        df = pd.read_csv(csv_path)
        
        # Filter by split if provided
        if split:
            df = df[df["split"] == split]
        
        # Filter by dataset if provided
        if dataset_name:
            if isinstance(dataset_name, str):
                df = df[df["dataset"] == dataset_name]
            elif isinstance(dataset_name, list):
                df = df[df["dataset"].isin(dataset_name)]
        
        self.df = df.reset_index(drop=True)
        self.transform = transform
        
        # Default label mapping
        if label_map is None:
            unique_labels = sorted(self.df["label"].unique().tolist())
            self.label_map = {label: i for i, label in enumerate(unique_labels)}
        else:
            self.label_map = label_map
            
        self.inv_label_map = {v: k for k, v in self.label_map.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["filepath"]
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image or handle appropriately
            image = Image.new("RGB", (224, 224), (0, 0, 0))
            
        label_name = row["label"]
        label = self.label_map[label_name]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label, img_path
