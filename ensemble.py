
"""Ensemble strategy: weighted average between Prophet and baseline forecasts."""
from __future__ import annotations
import numpy as np
from typing import Tuple

def weighted_ensemble(pred_prophet: np.ndarray, pred_baseline: np.ndarray, weight_prophet: float = 0.5) -> np.ndarray:
    """Return weighted average forecast. weight_prophet in [0,1]."""
    w = float(weight_prophet)
    return w * pred_prophet + (1.0 - w) * pred_baseline
