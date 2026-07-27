# How to Explain This Project in an Interview

## One-minute summary

I built a predictive sales forecasting system using the Walmart sales dataset.
The pipeline joins sales data with store metadata and external features like
holidays, markdowns, fuel price, CPI, unemployment, and temperature. I used a
time-based train-test split, engineered lag and rolling-average features, and
trained a boosting regression model. The project also supports Prophet for
aggregate time-series forecasting. I evaluated the model using WMAPE and
converted it into forecast accuracy, which is more suitable for continuous sales
predictions than classification accuracy.

## Why these models

Prophet is useful for trend, seasonality, and holiday-driven forecasting. It is
simple to explain and works well for aggregate business forecasting.

XGBoost is useful when we have many structured features, like store type,
department, markdowns, fuel price, CPI, unemployment, and lagged sales. It can
learn nonlinear relationships and interactions between these variables.

## Important choices

- Used a time-based split instead of random split to avoid future leakage.
- Filled missing markdown values with zero because missing markdown usually
  means no markdown promotion was active.
- Added lag features because recent sales are often the strongest signal for
  next-period sales.
- Used WMAPE because sales error should be weighted by business volume.

## Resume line you can defend

Built a predictive sales forecasting system in Python using Pandas,
Scikit-learn, Prophet, and XGBoost-style gradient boosting; engineered time,
holiday, markdown, lag, and rolling-window features; evaluated forecasts with
WMAPE and achieved business-friendly forecast accuracy on a time-based holdout
set.

## Questions you may be asked

What is WMAPE?

WMAPE is weighted mean absolute percentage error. It is calculated as total
absolute forecast error divided by total actual sales. If WMAPE is 8%, we can
say the forecast accuracy is about 92%.

Why not random train-test split?

A random split mixes past and future dates, which can make the score look better
than it really is. In forecasting, the model should train on past data and
predict future dates.

Why use lag features?

Lag features tell the model what sales looked like in previous weeks. Retail
sales usually have momentum and repeated seasonal behavior, so lagged sales help
capture that pattern.

How would you improve it?

I would tune hyperparameters, model each store-department group separately for
high-volume segments, add calendar events, compare against simple baselines, and
deploy the forecast outputs into Tableau dashboards for decision makers.
