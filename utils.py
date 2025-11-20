
"""Utility functions: metrics and helpers"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple

def rmse(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(((true - pred) ** 2).mean()))

def mae(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(true - pred)))

def mase(true: np.ndarray, pred: np.ndarray, naive_denom: np.ndarray) -> float:
    # naive_denom is typically the in-sample naive forecast errors (|y_t - y_{t-1}|)
    denom = np.mean(np.abs(naive_denom))
    if denom == 0:
        return float('inf')
    return float(np.mean(np.abs(true - pred)) / denom)
