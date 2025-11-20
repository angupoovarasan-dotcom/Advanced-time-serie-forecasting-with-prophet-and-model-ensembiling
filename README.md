
# Advanced Time Series Forecasting with Prophet and Model Ensembling

This repository contains a complete, modular Python project demonstrating:
- Synthetic time series data generation (multiple seasonalities and trend shifts)
- Hyperparameter tuning for Prophet using TimeSeriesSplit
- Baseline model (Holt-Winters / Exponential Smoothing)
- Simple weighted ensemble combining Prophet and baseline
- Evaluation and a short report with recommendations for production deployment

**Files**
- data_generation.py: generate or load dataset
- utils.py: helper functions and metrics
- prophet_model.py: training and hyperparameter search for Prophet
- baseline_model.py: Holt-Winters baseline implementation
- ensemble.py: ensemble logic and evaluation
- train_and_evaluate.py: end-to-end script that runs everything and saves results
- requirements.txt: suggested Python package list
- REPORT.txt: textual analysis and recommendations
