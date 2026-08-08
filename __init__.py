"""
SeqGrow: Sequential Hypothesis Testing for Constructive Neural Network
Growth with Controlled False-Discovery Rate.

See the accompanying paper (paper/main.tex) for the full method description,
theory, and experimental results this code reproduces.
"""
from .core import relu, add_one_variable_pvalue, LORD, grow
from .data import make_synthetic_dataset, load_diabetes_dataset, Dataset
from .metrics import evaluate

__all__ = [
    "relu",
    "add_one_variable_pvalue",
    "LORD",
    "grow",
    "make_synthetic_dataset",
    "load_diabetes_dataset",
    "Dataset",
    "evaluate",
]

__version__ = "0.1.0"
