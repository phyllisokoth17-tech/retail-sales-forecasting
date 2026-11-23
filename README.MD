# Retail Sales Forecasting & Inventory Intelligence System

Forecasts 28 days of item-level demand for one Walmart store (CA_1, M5 dataset)
and converts the forecasts into safety stock and reorder points. The
inventory rules are backtested on data the model never saw.

## Data
M5 Forecasting - Accuracy (Walmart). Store CA_1 only: 3,049 items, daily sales
from 2011-01-29 to 2016-05-22 (about 5.9 million rows), joined with the calendar
(events, SNAP days) and weekly sell prices. Memory-saving types keep the loaded
data to about 0.3 GB, so the project runs on a laptop with 8 GB of RAM.

## Pipeline
| Step | Script | What it does |
|---|---|---|
| 1 | src/load_data.py | Loads, reshapes wide to long, merges calendar and prices |
| 2 | src/eda.py | Trend, seasonality, SNAP effect, intermittent demand |
| 3 | src/features.py | Lags, rolling means, price and calendar features, split |
| 4 | src/models.py | Naive baselines vs LightGBM (Tweedie objective) |
| 5 | src/inventory.py | Safety stock and reorder points, backtested |
| 6 | src/report.py | Result charts |

## Validation (no leakage)
All lags and rolling features start at least 28 days back, so they exist at
forecast time. The split is strictly chronological, with an assertion in the code:

| Set | Days | Rows |
|---|---|---|
| Train | up to 1885 | 4,446,791 |
| Validation | 1886 - 1913 | 85,360 |
| Test (last 28 days) | 1914 - 1941 | 85,372 |

The validation set is used for early stopping and for estimating forecast
error. The test set is touched only for the final scores.

## Findings from exploration
- Demand is intermittent: 55% of item-days have zero sales even while the item
  is on sale, so error metrics are dominated by many small numbers.
- About 19% of rows have no price because the item had not launched yet. These
  rows are dropped before modelling.
- SNAP days average 4,293 units per day versus 3,909 on other days (about +10%).
  This is a raw comparison, not a causal estimate.
- [Add what you saw in the charts: weekly pattern, yearly pattern, and the
  drop around 25 December.]

## Forecast results (test period, item-level daily error)
| Model | RMSE | MAE |
|---|---|---|
| Naive (sales 28 days ago) | 2.9357 | 1.4102 |
| 28-day average | 2.4221 | 1.2048 |
| LightGBM | 2.2636 | 1.1582 |

LightGBM improves on the best baseline by about 6.5% in RMSE and 4% in MAE, and
on the naive forecast by about 23% and 18%. The gain over a simple average is
modest, which is typical for intermittent retail demand.

Top features by gain: rmean_28 (52%), rmean_14 (19%), item_id (11%),
rmean_7 (9%), rstd_28 (2.5%). Recent average demand does most of the work.

## Inventory backtest
Safety stock = z x forecast-error SD x sqrt(lead time), with a 7-day lead time
and a 95% service target. The error SD is measured on the validation period;
the backtest uses rolling 7-day windows on the test period.

| Policy | Windows covered | Avg excess units | Avg shortage units |
|---|---|---|---|
| Forecast only | 51.4% | 1.91 | 2.41 |
| Forecast + safety stock | 85.4% | 6.16 | 0.80 |

Safety stock lifts coverage from 51% to 85%, but it falls short of the 95%
target. The formula assumes normal, independent daily errors, while intermittent
demand has skewed errors that are correlated across days. Next step: size the
buffer from empirical error quantiles instead of a normal approximation.

## Limitations
- One store only; the pipeline scales to more stores by editing STORES in load_data.py.
- Item-level RMSE and MAE are reported, not the official M5 WRMSSE metric.
- Lead time and service target are assumed, not taken from real supplier data.
- Prices and events are used as given; no promotions beyond the calendar events.

## How to run
```
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm statsmodels scipy
python src/load_data.py
python src/eda.py
python src/features.py
python src/models.py
python src/inventory.py
python src/report.py
```
Download the M5 files (calendar.csv, sell_prices.csv, sales_train_evaluation.csv)
from Kaggle into a data/ folder first.