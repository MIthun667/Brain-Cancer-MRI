import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.utils.logging_utils import setup_logger, print_banner
import os
from rich.table import Table
from rich.console import Console

console = Console()
logger = setup_logger("BuildSplits")

def create_splits(df, dataset_name, test_size=0.2, val_size=0.1, seed=42):
    """Creates train/val/test splits for a given dataset dataframe."""
    logger.info(f"Splitting {dataset_name} (Total: {len(df)})")
    
    # Stratified split to maintain class balance
    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    
    # From remaining, split into train and validation
    # Adjusted val_size because it's relative to the remaining part
    adj_val_size = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=adj_val_size, stratify=train_val["label"], random_state=seed)
    
    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"
    
    return pd.concat([train, val, test])

def main():
    print_banner("Building Reproducible Splits")
    
    manifest_path = "data/metadata/manifest.csv"
    if not os.path.exists(manifest_path):
        logger.error(f"Manifest not found at {manifest_path}. Please run index_datasets first.")
        return
        
    df = pd.read_csv(manifest_path)
    
    # We will split per dataset
    datasets = df["dataset"].unique()
    split_dfs = []
    
    for ds in datasets:
        ds_df = df[df["dataset"] == ds].copy()
        split_df = create_splits(ds_df, ds)
        split_dfs.append(split_df)
    
    final_df = pd.concat(split_dfs)
    os.makedirs("data/splits", exist_ok=True)
    final_df.to_csv("data/splits/main_splits.csv", index=False)
    
    # Summary Table
    table = Table(title="Dataset Splitting Summary")
    table.add_column("Dataset", style="cyan")
    table.add_column("Train", style="green")
    table.add_column("Val", style="yellow")
    table.add_column("Test", style="magenta")
    
    summary = final_df.groupby(["dataset", "split"]).size().unstack(fill_value=0)
    for ds, row in summary.iterrows():
        table.add_row(ds, str(row["train"]), str(row["val"]), str(row["test"]))
    
    console.print(table)
    logger.info("Splits saved to data/splits/main_splits.csv.")

if __name__ == "__main__":
    main()
