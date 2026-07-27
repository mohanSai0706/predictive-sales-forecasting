# Predictive Sales Forecasting System

This project forecasts Walmart weekly sales using store, department, holiday,
markdown, and economic features.

## What it demonstrates

- Pandas data loading, joins, cleaning, and feature engineering
- Time-series validation with the last 12 weeks as holdout data
- Lag and rolling-average demand features
- XGBoost regression when `xgboost` is installed
- Prophet aggregate forecasting when `prophet` is installed
- Business-friendly evaluation using WMAPE and forecast accuracy

Forecast accuracy is calculated as:

```text
forecast accuracy = 100 * (1 - WMAPE)
WMAPE = sum(abs(actual - predicted)) / sum(abs(actual))
```

This is easier to explain than classification-style accuracy because sales
forecasting predicts continuous values.

## Dataset

Expected Kaggle Walmart files:

```text
data/raw/train.csv
data/raw/features.csv
data/raw/stores.csv
test.csv.zip
```

The script defaults to:

```text
C:\Users\MOHAN SAI\OneDrive\Desktop\Predictive-Sales-Forecasting\data\raw
```

You can override it with `--data-dir`.

## Run

```powershell
py src/forecast_sales.py
```

Or with an explicit path:

```powershell
py src/forecast_sales.py --data-dir "C:\Users\MOHAN SAI\OneDrive\Desktop\Predictive-Sales-Forecasting\data\raw"
```

To point at a different Kaggle test zip:

```powershell
py src/forecast_sales.py --test-file "C:\path\to\test.csv.zip"
```

## Install exact resume libraries

The current code runs even without XGBoost or Prophet by using a Scikit-learn
gradient boosting fallback. To run the exact models named on the resume:

```powershell
py -m pip install -r requirements.txt
```

## Outputs

Generated files are written to `outputs/`:

- `metrics.json`: model scores and validation metadata
- `forecast_predictions.csv`: actual vs predicted weekly sales
- `actual_vs_predicted.png`: visual comparison over the validation period
- `top_store_errors.png`: stores with the largest total forecast error
- `business_insights.md`: talking points and insights
- `walmart_test_forecast.csv`: Kaggle-style future forecasts for `test.csv.zip`
