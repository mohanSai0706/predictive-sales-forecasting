from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DEFAULT_DATA_DIR = Path(
    r"C:\Users\MOHAN SAI\OneDrive\Desktop\Predictive-Sales-Forecasting\data\raw"
)
DEFAULT_TEST_FILE = Path(
    r"C:\Users\MOHAN SAI\OneDrive\Desktop\Documents\datasets\salesmart\test.csv.zip"
)
DEFAULT_OUTPUT_DIR = Path("outputs")

FEATURE_COLS = [
    "Store",
    "Dept",
    "Type",
    "Size",
    "Temperature",
    "Fuel_Price",
    "MarkDown1",
    "MarkDown2",
    "MarkDown3",
    "MarkDown4",
    "MarkDown5",
    "CPI",
    "Unemployment",
    "IsHoliday",
    "Year",
    "Month",
    "WeekOfYear",
    "Quarter",
    "Lag_1",
    "Lag_2",
    "Lag_4",
    "RollingMean_4",
    "RollingMean_8",
]
CATEGORICAL_COLS = ["Store", "Dept", "Type"]


@dataclass
class ModelResult:
    name: str
    metrics: dict[str, float]
    predictions: pd.DataFrame
    used_fallback: bool = False
    notes: str = ""


def wmape(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    denominator = np.abs(y_true).sum()
    if denominator == 0:
        return np.nan
    return float(np.abs(y_true - y_pred).sum() / denominator)


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    score = wmape(y_true.to_numpy(), y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "wmape": score,
        "forecast_accuracy_pct": float((1 - score) * 100),
    }


def load_data(data_dir: Path) -> pd.DataFrame:
    train = pd.read_csv(data_dir / "train.csv", parse_dates=["Date"])
    features = pd.read_csv(data_dir / "features.csv", parse_dates=["Date"])
    stores = pd.read_csv(data_dir / "stores.csv")

    features = features.drop(columns=["IsHoliday"])
    data = train.merge(features, on=["Store", "Date"], how="left")
    data = data.merge(stores, on="Store", how="left")
    data = data.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    return data


def load_test_data(test_file: Path, data_dir: Path) -> pd.DataFrame:
    test = pd.read_csv(test_file, compression="zip", parse_dates=["Date"])
    features = pd.read_csv(data_dir / "features.csv", parse_dates=["Date"])
    stores = pd.read_csv(data_dir / "stores.csv")

    features = features.drop(columns=["IsHoliday"])
    data = test.merge(features, on=["Store", "Date"], how="left")
    data = data.merge(stores, on="Store", how="left")
    return data.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)


def add_time_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    for col in ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]:
        df[col] = df[col].fillna(0)

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"] = df["Date"].dt.quarter
    df["IsHoliday"] = df["IsHoliday"].astype(int)

    group = df.groupby(["Store", "Dept"], sort=False)["Weekly_Sales"]
    df["Lag_1"] = group.shift(1)
    df["Lag_2"] = group.shift(2)
    df["Lag_4"] = group.shift(4)
    df["RollingMean_4"] = group.transform(lambda sales: sales.shift(1).rolling(4).mean())
    df["RollingMean_8"] = group.transform(lambda sales: sales.shift(1).rolling(8).mean())

    # New or sparse store-department histories need neutral values for lag features.
    lag_cols = ["Lag_1", "Lag_2", "Lag_4", "RollingMean_4", "RollingMean_8"]
    dept_medians = df.groupby(["Store", "Dept"])["Weekly_Sales"].transform("median")
    for col in lag_cols:
        df[col] = df[col].fillna(dept_medians)
    return df


def temporal_split(df: pd.DataFrame, test_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_dates = np.array(sorted(df["Date"].unique()))
    cutoff = unique_dates[-test_weeks]
    train_df = df[df["Date"] < cutoff].copy()
    test_df = df[df["Date"] >= cutoff].copy()
    return train_df, test_df


def build_boosting_pipeline() -> tuple[Pipeline, str, bool, str]:
    try:
        from xgboost import XGBRegressor

        regressor: Any = XGBRegressor(
            n_estimators=700,
            learning_rate=0.04,
            max_depth=8,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
        model_name = "XGBoost"
        used_fallback = False
        notes = "Used xgboost.XGBRegressor."
    except ModuleNotFoundError:
        regressor = HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.06,
            max_leaf_nodes=45,
            l2_regularization=0.05,
            random_state=42,
        )
        model_name = "Scikit-learn Gradient Boosting fallback"
        used_fallback = True
        notes = "Install xgboost to run the resume's exact XGBoost model."

    numeric_cols = [col for col in FEATURE_COLS if col not in CATEGORICAL_COLS]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )

    model = Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])
    return model, model_name, used_fallback, notes


def train_xgboost_or_fallback(train_df: pd.DataFrame, test_df: pd.DataFrame) -> ModelResult:
    target = "Weekly_Sales"
    model, model_name, used_fallback, notes = build_boosting_pipeline()
    model.fit(train_df[FEATURE_COLS], train_df[target])
    pred = np.clip(model.predict(test_df[FEATURE_COLS]), a_min=0, a_max=None)

    predictions = test_df[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
    predictions["Predicted_Weekly_Sales"] = pred
    predictions["Absolute_Error"] = (
        predictions["Weekly_Sales"] - predictions["Predicted_Weekly_Sales"]
    ).abs()

    return ModelResult(
        name=model_name,
        metrics=regression_metrics(test_df[target], pred),
        predictions=predictions,
        used_fallback=used_fallback,
        notes=notes,
    )


def generate_test_forecast(
    train_raw: pd.DataFrame, test_raw: pd.DataFrame, output_dir: Path
) -> dict[str, Any]:
    train_tagged = train_raw.copy()
    train_tagged["Source"] = "train"

    test_tagged = test_raw.copy()
    test_tagged["Weekly_Sales"] = np.nan
    test_tagged["Source"] = "test"

    combined = pd.concat([train_tagged, test_tagged], ignore_index=True, sort=False)
    combined = combined.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    combined_features = add_time_features(combined)
    train_features = combined_features[combined_features["Source"] == "train"].copy()
    test_features = combined_features[combined_features["Source"] == "test"].copy()

    model, model_name, used_fallback, notes = build_boosting_pipeline()
    model.fit(train_features[FEATURE_COLS], train_features["Weekly_Sales"])
    pred = np.clip(model.predict(test_features[FEATURE_COLS]), a_min=0, a_max=None)

    submission = test_features[["Store", "Dept", "Date"]].copy()
    submission["Id"] = (
        submission["Store"].astype(str)
        + "_"
        + submission["Dept"].astype(str)
        + "_"
        + submission["Date"].dt.strftime("%Y-%m-%d")
    )
    submission["Weekly_Sales"] = pred
    submission = submission[["Id", "Weekly_Sales"]]
    submission.to_csv(output_dir / "walmart_test_forecast.csv", index=False)

    return {
        "model": model_name,
        "used_fallback": used_fallback,
        "notes": notes,
        "test_rows_forecasted": int(len(submission)),
        "forecast_file": "walmart_test_forecast.csv",
    }


def train_prophet_or_skip(raw_df: pd.DataFrame, test_weeks: int) -> ModelResult | None:
    try:
        from prophet import Prophet
    except ModuleNotFoundError:
        return None

    weekly = (
        raw_df.groupby("Date", as_index=False)
        .agg(
            Weekly_Sales=("Weekly_Sales", "sum"),
            IsHoliday=("IsHoliday", "max"),
            Temperature=("Temperature", "mean"),
            Fuel_Price=("Fuel_Price", "mean"),
            CPI=("CPI", "mean"),
            Unemployment=("Unemployment", "mean"),
        )
        .rename(columns={"Date": "ds", "Weekly_Sales": "y"})
    )
    weekly["IsHoliday"] = weekly["IsHoliday"].astype(int)

    train_df = weekly.iloc[:-test_weeks].copy()
    test_df = weekly.iloc[-test_weeks:].copy()

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.15,
    )
    for regressor in ["IsHoliday", "Temperature", "Fuel_Price", "CPI", "Unemployment"]:
        model.add_regressor(regressor)
    model.fit(train_df)

    future = test_df[
        ["ds", "IsHoliday", "Temperature", "Fuel_Price", "CPI", "Unemployment"]
    ].copy()
    forecast = model.predict(future)
    pred = np.clip(forecast["yhat"].to_numpy(), a_min=0, a_max=None)

    predictions = test_df[["ds", "y"]].rename(
        columns={"ds": "Date", "y": "Weekly_Sales"}
    )
    predictions["Predicted_Weekly_Sales"] = pred
    predictions["Absolute_Error"] = (
        predictions["Weekly_Sales"] - predictions["Predicted_Weekly_Sales"]
    ).abs()

    return ModelResult(
        name="Prophet aggregate weekly forecast",
        metrics=regression_metrics(test_df["y"], pred),
        predictions=predictions,
        notes="Forecasts total weekly chain sales using external regressors.",
    )


def save_plots(result: ModelResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    weekly = (
        result.predictions.groupby("Date", as_index=False)
        .agg(
            Actual=("Weekly_Sales", "sum"),
            Predicted=("Predicted_Weekly_Sales", "sum"),
        )
        .sort_values("Date")
    )

    plt.figure(figsize=(12, 6))
    plt.plot(weekly["Date"], weekly["Actual"], label="Actual", linewidth=2)
    plt.plot(weekly["Date"], weekly["Predicted"], label="Predicted", linewidth=2)
    plt.title(f"{result.name}: Actual vs Predicted Sales")
    plt.xlabel("Date")
    plt.ylabel("Weekly sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted.png", dpi=160)
    plt.close()

    if "Store" in result.predictions.columns:
        top_errors = (
            result.predictions.groupby("Store", as_index=False)["Absolute_Error"]
            .sum()
            .sort_values("Absolute_Error", ascending=False)
            .head(10)
        )
        plt.figure(figsize=(10, 5))
        plt.bar(top_errors["Store"].astype(str), top_errors["Absolute_Error"])
        plt.title("Top 10 Stores by Forecast Error")
        plt.xlabel("Store")
        plt.ylabel("Total absolute error")
        plt.tight_layout()
        plt.savefig(output_dir / "top_store_errors.png", dpi=160)
        plt.close()


def save_business_insights(data: pd.DataFrame, result: ModelResult, output_dir: Path) -> None:
    holiday_sales = (
        data.groupby("IsHoliday")["Weekly_Sales"].mean().rename(index={0: "No", 1: "Yes"})
    )
    store_type_sales = (
        data.groupby("Type")["Weekly_Sales"].mean().sort_values(ascending=False)
    )
    markdown_cols = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]
    markdown_corr = data[markdown_cols + ["Weekly_Sales"]].corr(numeric_only=True)[
        "Weekly_Sales"
    ].drop("Weekly_Sales")

    lines = [
        "# Business Insights",
        "",
        f"Model used: {result.name}",
        f"Forecast accuracy: {result.metrics['forecast_accuracy_pct']:.2f}%",
        f"WMAPE: {result.metrics['wmape']:.4f}",
        "",
        "## Sales patterns",
        f"- Average non-holiday weekly sales per row: {holiday_sales.get('No', np.nan):,.2f}",
        f"- Average holiday weekly sales per row: {holiday_sales.get('Yes', np.nan):,.2f}",
        f"- Best performing store type by average weekly sales: {store_type_sales.index[0]}",
        "",
        "## Markdown signal",
    ]
    for name, value in markdown_corr.sort_values(ascending=False).items():
        lines.append(f"- {name} correlation with weekly sales: {value:.3f}")

    lines.extend(
        [
            "",
            "## How to explain this project",
            "- Joined sales, store metadata, and economic/holiday features into one modeling table.",
            "- Created lag and rolling-window features so the model can learn recent demand momentum.",
            "- Used a time-based validation split, because random splitting leaks future information in forecasting.",
            "- Evaluated with WMAPE and translated it into forecast accuracy as `100 * (1 - WMAPE)`.",
            "- Compared an interpretable time-series approach, Prophet, with a feature-rich boosting approach, XGBoost.",
        ]
    )
    (output_dir / "business_insights.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Walmart sales forecasting pipeline")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-weeks", type=int, default=12)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_data(args.data_dir)
    data = add_time_features(raw)
    train_df, test_df = temporal_split(data, args.test_weeks)

    boosting_result = train_xgboost_or_fallback(train_df, test_df)
    prophet_result = train_prophet_or_skip(raw, args.test_weeks)

    results = [boosting_result]
    if prophet_result is not None:
        results.append(prophet_result)

    best = max(results, key=lambda item: item.metrics["forecast_accuracy_pct"])
    best.predictions.to_csv(args.output_dir / "forecast_predictions.csv", index=False)
    save_plots(best, args.output_dir)
    save_business_insights(data, best, args.output_dir)

    test_forecast_payload = None
    if args.test_file.exists():
        test_raw = load_test_data(args.test_file, args.data_dir)
        test_forecast_payload = generate_test_forecast(raw, test_raw, args.output_dir)

    metrics_payload = {
        "best_model": best.name,
        "models": {
            result.name: {
                **result.metrics,
                "used_fallback": result.used_fallback,
                "notes": result.notes,
            }
            for result in results
        },
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_weeks": int(args.test_weeks),
        "date_range": {
            "start": str(data["Date"].min().date()),
            "end": str(data["Date"].max().date()),
        },
        "test_forecast": test_forecast_payload,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    main()
