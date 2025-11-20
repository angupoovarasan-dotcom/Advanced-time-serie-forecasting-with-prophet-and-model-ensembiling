
"""Baseline: Holt-Winters (Exponential Smoothing) implementation."""
from __future__ import annotations
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from utils import rmse

def fit_baseline(train: pd.DataFrame, seasonal_periods: int = 7, trend: str = "add") -> ExponentialSmoothing:
    model = ExponentialSmoothing(train["y"], trend=trend, seasonal="add", seasonal_periods=seasonal_periods)
    fit = model.fit(optimized=True)
    return fit

def forecast_baseline(fit, steps: int) -> np.ndarray:
    preds = fit.forecast(steps)
    return preds.values
