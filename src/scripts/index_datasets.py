import os
import pandas as pd
from tqdm import tqdm
from src.utils.logging_utils import setup_logger, print_banner
from rich.table import Table
from rich.console import Console

console = Console()
logger = setup_logger("IndexDatasets")

# Canonical Mapping
# Dataset A: brain_glioma, brain_menin, brain_tumor
# Dataset B: 512Glioma, 512Meningioma, 512Pituitary (512Normal is ignored)
MAPPING = {
    "brain_glioma": "glioma",
    "brain_menin": "meningioma",
    "brain_tumor": "tumor",
    "512Glioma": "glioma",
    "512Meningioma": "meningioma",
    "512Pituitary": "tumor"
}

ROOT_A = "Brain_Cancer raw MRI data/Brain_Cancer"
ROOT_B_RAW = "PMRAM Bangladeshi Brain Cancer - MRI Dataset/Raw Data/Raw"
ROOT_B_AUG = "PMRAM Bangladeshi Brain Cancer - MRI Dataset/Augmented Data/Augmented"

def scan_dataset(root, dataset_name):
    data = []
    if not os.path.exists(root):
        logger.warning(f"Root path {root} does not exist. Skipping.")
        return data

    logger.info(f"Scanning {dataset_name} at {root}...")
    categories = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    
    for cat in tqdm(categories, desc=f"Indexing {dataset_name}"):
        if cat not in MAPPING:
            logger.debug(f"Skipping category {cat} as it is not in the canonical mapping.")
            continue
        
        canonical_label = MAPPING[cat]
        cat_path = os.path.join(root, cat)
        files = [f for f in os.listdir(cat_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for f in files:
            data.append({
                "filepath": os.path.abspath(os.path.join(cat_path, f)),
                "raw_label": cat,
                "label": canonical_label,
                "dataset": dataset_name
            })
    return data

def main():
    print_banner("Indexing Datasets")
    
    all_data = []
    all_data.extend(scan_dataset(ROOT_A, "Dataset_A"))
    all_data.extend(scan_dataset(ROOT_B_RAW, "Dataset_B_Raw"))
    all_data.extend(scan_dataset(ROOT_B_AUG, "Dataset_B_Aug"))
    
    if not all_data:
        logger.error("No data found! Please check your dataset paths.")
        return

    df = pd.DataFrame(all_data)
    os.makedirs("data/metadata", exist_ok=True)
    df.to_csv("data/metadata/manifest.csv", index=False)
    
    # Summary Table
    table = Table(title="Dataset Indexing Summary")
    table.add_column("Dataset", style="cyan")
    table.add_column("Label", style="green")
    table.add_column("Count", style="magenta")
    
    summary = df.groupby(["dataset", "label"]).size().reset_index(name="count")
    for _, row in summary.iterrows():
        table.add_row(row["dataset"], row["label"], str(row["count"]))
    
    console.print(table)
    logger.info(f"Manifest saved to data/metadata/manifest.csv with {len(df)} entries.")

if __name__ == "__main__":
    main()
