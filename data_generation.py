
"""Generate synthetic time series data with multiple seasonalities and trend shifts.

The generated dataframe has columns:
- ds: datetime index (daily)
- y: observed value
- extra regressors (optional) can be added later.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Tuple

def generate_synthetic(periods: int = 1500, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic daily time series data containing:
    - long-term linear trend with occasional shift
    - weekly seasonality (7-day)
    - annual seasonality (365-day)
    - heteroskedastic noise and outliers
    """
    rng = np.random.default_rng(seed)
    time = pd.date_range(start="2018-01-01", periods=periods, freq="D")
    t = np.arange(periods)

    # base level and trend with a shift
    base = 100.0
    trend = 0.02 * t
    # introduce a trend shift halfway
    shift_point = periods // 2
    trend[shift_point:] += 0.03 * (t[shift_point:] - shift_point)

    # seasonal components
    weekly = 8.0 * np.sin(2 * np.pi * t / 7)
    yearly = 15.0 * np.sin(2 * np.pi * t / 365.25)

    # occasional level changes and outliers
    level_jumps = np.zeros_like(t, dtype=float)
    for j in [200, 600, 1100]:
        level_jumps += (t > j) * (rng.normal(5.0, 1.0))

    noise = rng.normal(0, 3.0 + 0.005 * t)  # slight heteroskedasticity
    outliers = (rng.random(periods) < 0.01) * rng.normal(30, 10, size=periods)

    y = base + trend + weekly + yearly + level_jumps + noise + outliers
    df = pd.DataFrame({"ds": time, "y": y})
    return df

if __name__ == "__main__":
    df = generate_synthetic()
    df.to_csv("synthetic_time_series.csv", index=False)
    print("Saved synthetic_time_series.csv with", len(df), "rows")
