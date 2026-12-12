import os
import json
import pandas as pd
import argparse
from rich.table import Table
from rich.console import Console
from src.utils.logging_utils import setup_logger

console = Console()
logger = setup_logger("MakeTables")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="baseline")
    args = parser.parse_args()
    
    metrics_dir = "outputs/metrics"
    if not os.path.exists(metrics_dir):
        logger.error(f"Metrics directory {metrics_dir} not found.")
        return
        
    all_results = []
    
    # Files are named like: {model}_{source}_to_{target}.json or {model}_{source}_in_dataset.json
    files = [f for f in os.listdir(metrics_dir) if f.endswith(".json")]
    
    for f in files:
        with open(os.path.join(metrics_dir, f), "r") as jf:
            data = json.load(jf)
            # Infer details from filename
            name_parts = f.replace(".json", "").split("_")
            model = name_parts[0]
            
            # Simple heuristic for this project
            setup = "In-Dataset" if "in_dataset" in f else "Cross-Dataset"
            
            all_results.append({
                "Model": model,
                "Setup": setup,
                "Accuracy": data.get("accuracy", 0),
                "Macro-F1": data.get("macro_f1", 0),
                "ECE": data.get("ece", 0),
                "AUROC": data.get("auroc", 0)
            })
            
    if not all_results:
        logger.warning("No metrics found to summarize.")
        return
        
    df = pd.DataFrame(all_results)
    df = df.sort_values(by=["Model", "Setup"])
    
    # Terminal summary
    table = Table(title=f"Brain Tumor Classification Results Summary ({args.mode})")
    table.add_column("Model", style="cyan")
    table.add_column("Setup", style="magenta")
    table.add_column("Accuracy", style="green")
    table.add_column("Macro-F1", style="green")
    table.add_column("ECE", style="red")
    
    for _, row in df.iterrows():
        table.add_row(
            row["Model"], 
            row["Setup"], 
            f"{row['Accuracy']:.4f}", 
            f"{row['Macro-F1']:.4f}", 
            f"{row['ECE']:.4f}"
        )
        
    console.print(table)
    
    # Save to CSV
    os.makedirs("outputs/tables", exist_ok=True)
    df.to_csv(f"outputs/tables/{args.mode}_results_summary.csv", index=False)
    logger.info(f"Summary table saved to outputs/tables/{args.mode}_results_summary.csv")

if __name__ == "__main__":
    main()
