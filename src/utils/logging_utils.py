from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.logging import RichHandler
import logging
import os

console = Console()

def setup_logger(name, log_file=None, level=logging.INFO):
    """Sets up a logger with RichHandler."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if logger.hasHandlers():
        logger.handlers.clear()

    # Rich terminal logging
    rich_handler = RichHandler(console=console, rich_tracebacks=True, markup=True)
    logger.addHandler(rich_handler)

    # File logging if requested
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger

def print_banner(text):
    """Prints a styled banner using Rich."""
    console.print(Panel(f"[bold blue]{text}[/bold blue]", expand=False))

def print_config_summary(config, title="Run Configuration"):
    """Prints a table summary of the configuration."""
    table = Table(title=title)
    table.add_column("Parameter", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")
    
    for key, value in config.items():
        table.add_row(str(key), str(value))
    
    console.print(table)
