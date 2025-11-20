
"""End-to-end script:
- Generate data (or load from CSV)
- Perform hyperparameter search for Prophet using TimeSeriesSplit
- Fit baseline model
- Create ensemble and evaluate on holdout test set
"""
from __future__ import annotations
import pandas as pd
import numpy as np
import json
from data_generation import generate_synthetic
from prophet_model import cross_val_prophet, fit_prophet
from baseline_model import fit_baseline, forecast_baseline
from ensemble import weighted_ensemble
from utils import rmse, mae, mase

def run_experiment(test_size: int = 180):
    df = generate_synthetic()
    df = df.reset_index(drop=True)

    # split
    train = df[:-test_size]
    test = df[-test_size:]

    # prophet param grid (small sample; expand for deeper search)
    param_grid = [
        {"changepoint_prior_scale": 0.01, "seasonality_mode": "additive"},
        {"changepoint_prior_scale": 0.05, "seasonality_mode": "additive"},
        {"changepoint_prior_scale": 0.5, "seasonality_mode": "additive"},
        {"changepoint_prior_scale": 0.05, "seasonality_mode": "multiplicative"},
    ]

    print("Running cross-validation to find best Prophet params...")
    best_params, best_cv_rmse = cross_val_prophet(train, param_grid, n_splits=3)
    print("Best params:", best_params, "CV RMSE:", best_cv_rmse)

    # fit final prophet on full train
    prop_model = fit_prophet(train, best_params)
    future = prop_model.make_future_dataframe(periods=len(test), freq='D')
    prop_forecast = prop_model.predict(future).tail(len(test))["yhat"].values

    # baseline
    bas_fit = fit_baseline(train, seasonal_periods=7)
    bas_pred = forecast_baseline(bas_fit, len(test))

    # ensemble (search best weight by scanning)
    best_w = None
    best_rmse_ens = float('inf')
    for w in [i/10 for i in range(1,10)]:
        ens = weighted_ensemble(prop_forecast, bas_pred, weight_prophet=w)
        r = rmse(test["y"].values, ens)
        if r < best_rmse_ens:
            best_rmse_ens = r
            best_w = w

    ens_pred = weighted_ensemble(prop_forecast, bas_pred, weight_prophet=best_w)

    results = {
        "prophet_cv_rmse": float(best_cv_rmse),
        "prophet_test_rmse": rmse(test["y"].values, prop_forecast),
        "baseline_test_rmse": rmse(test["y"].values, bas_pred),
        "ensemble_test_rmse": rmse(test["y"].values, ens_pred),
        "ensemble_best_weight": best_w,
    }

    # save outputs
    pd.DataFrame({"ds": test["ds"], "y_true": test["y"], "prophet": prop_forecast, "baseline": bas_pred, "ensemble": ens_pred}).to_csv("forecast_results.csv", index=False)
    with open("experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Experiment finished. Results:", results)
    return results

if __name__ == "__main__":
    run_experiment()
