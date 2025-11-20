
"""Prophet training and simple hyperparameter search using TimeSeriesSplit."""
from __future__ import annotations
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.model_selection import TimeSeriesSplit
from typing import Dict, Any, Tuple, List
from utils import rmse

def cross_val_prophet(df: pd.DataFrame, param_grid: List[Dict[str, Any]], n_splits: int = 3) -> Tuple[Dict[str, Any], float]:
    """
    Run a time-series cross-validation using sklearn's TimeSeriesSplit.
    param_grid: list of dicts with Prophet init params (changepoint_prior_scale, seasonality_mode, etc.)
    Returns best params and the associated avg RMSE across folds.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_rmse = float("inf")
    best_params = None

    for params in param_grid:
        rmses = []
        for train_idx, test_idx in tscv.split(df):
            train = df.iloc[train_idx].reset_index(drop=True)
            test = df.iloc[test_idx].reset_index(drop=True)
            m = Prophet(**params)
            m.fit(train)
            future = m.make_future_dataframe(periods=len(test), freq='D')
            forecast = m.predict(future).tail(len(test))
            rmses.append(rmse(test["y"].values, forecast["yhat"].values))
        avg_rmse = float(np.mean(rmses))
        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_params = params.copy()
    return best_params, best_rmse

def fit_prophet(df: pd.DataFrame, params: Dict[str, Any]) -> Prophet:
    m = Prophet(**params)
    m.fit(df)
    return m
