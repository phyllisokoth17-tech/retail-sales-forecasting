# Retail Sales Forecasting & Inventory Intelligence System

Forecasts 28 days of item-level demand for Walmart stores in California
(M5 dataset), turns the forecasts into stock recommendations, and backtests
the stock policy on data the model never saw. Forecast accuracy is reported
for all four California stores. The error analysis and the inventory policy
are built on store CA_1.

## Data
M5 Forecasting - Accuracy (Walmart). Store CA_1: 3,049 items, daily sales from
2011-01-29 to 2016-05-22 (5,918,109 rows), joined with the calendar (events,
SNAP days) and weekly sell prices. Memory-saving types keep the loaded data to
0.31 GB, and stores are processed one at a time, so the whole project runs on a
laptop with 8 GB of RAM.

Days before an item had a price (19.1% of rows) and the first rows without lag
history are dropped. The CA_1 modelling table has 4,617,523 rows and 31 columns.

## Pipeline
| Script | What it does |
|---|---|
| src/load_data.py | Loads, reshapes wide to long, merges calendar and prices |
| src/eda.py | Trend, seasonality, SNAP effect, intermittent demand |
| src/features.py | Lags, rolling means, price and calendar features, split |
| src/models.py | Naive baselines vs LightGBM (Tweedie objective), CA_1 |
| src/multi_store.py | Same pipeline for CA_2 to CA_4, one store at a time |
| src/wrmsse.py | Item-level WRMSSE |
| src/error_breakdown.py | Error by weekday, category, volume, zero-sale days |
| src/inventory.py, inventory_v2.py | Normal vs empirical safety stock, backtested |
| src/report.py, store_charts.py | Result charts |
| tests/test_pipeline.py | 4 pytest checks (all passing) |

## Validation (no leakage)
All lags and rolling features start at least 28 days back, so they exist at
forecast time. The split is strictly chronological, with an assertion in the code:

| Set | Days | Rows |
|---|---|---|
| Train | 57 - 1885 | 4,446,791 |
| Validation | 1886 - 1913 | 85,360 |
| Test (2016-04-25 to 2016-05-22) | 1914 - 1941 | 85,372 |

Validation is used for early stopping (best iteration 277) and for estimating
forecast error. The test set is used only for final scores. Tests check that the
split is chronological, that lag_28 matches sales 28 days earlier, that
predictions are non-negative, and that reorder points are never below forecasts.

## Findings from exploration (CA_1)
- Demand is intermittent: 55.2% of item-days have zero sales while the item is
  on sale (50.9% in the test period).
- Strong weekly pattern: Saturday and Sunday average 5,078 and 5,144 units per
  day, against 3,330 on Wednesday. Weekends run about 52% above Tuesday to Thursday.
- Growth is slowing: average daily units rose from 3,843 (2012) to 4,402
  (2015), with yearly growth falling from +9.7% (2013) to +1.8% (2015).
  2011 and 2016 are partial years.
- The store sells nothing on 25 December: 0 units in every year 2011 to 2015.
- SNAP days average 4,293 units against 3,909 on other days (about +10%, a raw
  comparison and not a causal estimate).
- Top sellers: FOODS_3_090 (128,855 units), FOODS_3_586 (88,846), FOODS_3_252 (76,055).

## Forecast results
Test period, item-level daily error. Lower is better.

| Store | RMSE naive | RMSE 28-day avg | RMSE LightGBM | RMSE gain | MAE 28-day avg | MAE LightGBM | MAE gain |
|---|---|---|---|---|---|---|---|
| CA_1 | 2.9357 | 2.4221 | 2.2636 | 6.5% | 1.2048 | 1.1582 | 3.9% |
| CA_2 | 2.6854 | 2.2073 | 2.0932 | 5.2% | 1.1843 | 1.1401 | 3.7% |
| CA_3 | 3.5845 | 2.9540 | 2.6715 | 9.6% | 1.4490 | 1.3934 | 3.8% |
| CA_4 | 1.9206 | 1.4850 | 1.4426 | 2.9% | 0.8105 | 0.8054 | 0.6% |

Gain is measured against the 28-day average, the stronger of the two baselines.
LightGBM wins in all four stores, but the gain is modest and varies by store.

Item-level WRMSSE for CA_1 (level 12 only, not the full 12-level M5 metric;
2,863 items with non-zero scale and sales):

| Model | WRMSSE |
|---|---|
| Naive (28 days ago) | 1.1119 |
| 28-day average | 0.8579 |
| LightGBM | 0.8091 |

LightGBM improves on the 28-day average by 5.7% and on the naive forecast by
27.2%. Top features by share of gain: rmean_28 (52.0%), rmean_14 (18.8%),
item_id (11.2%), rmean_7 (9.3%), rstd_28 (2.5%).

## Where the model is wrong (CA_1 test period)
- *Volume:* MAE rises from 0.42 in the lowest-volume quartile to 2.48 in the
  highest, which carries 66% of forecast units.
- *Weekdays:* error peaks on weekends (MAE 1.29 to 1.44 on Saturday and Sunday,
  against 0.98 to 0.99 on Tuesday to Thursday).
- *Horizon:* error does not grow over the four weeks. Every feature is at least
  28 days old, so all 28 days are forecast the same way.
- *Categories:* FOODS is hardest (MAE 1.505; FOODS_3 reaches 1.738), HOUSEHOLD
  easiest (0.802; HOUSEHOLD_2 has 0.520).
- *Zero-sale days:* MAE is 0.718 on days with zero sales and 1.614 on days with
  sales.
- *Bias:* the model under-forecasts FOODS by 6.5% and HOBBIES by 4.2%, and
  over-forecasts HOUSEHOLD by 2.2% (overall -4.4%).

## Inventory backtest (CA_1)
Rolling 7-day windows on the 28-day test period, 7-day lead time, 95% service
target. Safety stock is estimated on the validation period.

| Policy | Windows covered | Avg excess units | Avg shortage units |
|---|---|---|---|
| Forecast only | 51.4% | 1.91 | 2.41 |
| Forecast + normal safety stock (95%) | 85.4% | 6.16 | 0.80 |
| Forecast + empirical safety stock (90%) | 87.2% | 6.35 | 0.83 |
| Forecast + empirical safety stock (95%) | 93.2% | 8.95 | 0.58 |
| Forecast + empirical safety stock (99%) | 98.3% | 17.88 | 0.28 |

The normal-curve buffer (z x error SD x sqrt(lead time)) reached only 85.4%.
Sizing the buffer from actual 7-day forecast shortfalls, per volume decile,
raised coverage to 93.2% at a 95% target, at the cost of 45% more excess stock
and 28% less shortage. Every empirical setting still lands 1 to 3 points under
its target, because buffers come from the validation period while the test
period is under-forecast (-4.4%).

Example reorder points, first 7-day window of the test period (days 1914-1920):

| Item | 7-day forecast | Reorder point (normal) | Reorder point (empirical 95%) |
|---|---|---|---|
| FOODS_3_090 | 350.22 | 417.86 | 380.38 |
| FOODS_3_120 | 314.35 | 430.22 | 344.50 |
| FOODS_3_586 | 289.39 | 323.43 | 319.55 |
| FOODS_3_252 | 269.50 | 308.81 | 299.66 |
| FOODS_3_587 | 219.88 | 258.82 | 250.03 |

## Limitations
- The test set is 28 days long, so gains of 3 to 10% may not be stable. There
  is no rolling-origin cross-validation yet.
- Error analysis and inventory policy cover CA_1 only.
- WRMSSE is level 12 only, not the official 12-level M5 score.
- Empirical buffers are shared within a volume decile (the top items all get
  30.16 units), because each item has only 28 validation days.
- Forecasts are point forecasts, with no prediction intervals.
- Lead time and service target are assumed, not taken from supplier data.

## Round 2 results (CA_1)

### Rolling-origin cross-validation
Three 28-day test windows (ending at days 1885, 1913, 1941), retrained for
each window on earlier data only (every second day, 277 rounds).

| Fold end | RMSE 28-day avg | RMSE LightGBM | RMSE gain | MAE gain |
|---|---|---|---|---|
| 1885 | 2.3044 | 2.2148 | 3.9% | 1.8% |
| 1913 | 2.3053 | 2.1272 | 7.7% | 3.5% |
| 1941 | 2.4221 | 2.2457 | 7.3% | 4.5% |

LightGBM beats the 28-day average in 3 of 3 folds. RMSE gain: mean 6.3%,
std 2.1%, minimum 3.9%. MAE gain: mean 3.3%, std 1.3%, minimum 1.8%. The gain
is real but modest, and its size depends on the window.

### Quantile reorder points
A LightGBM model with a quantile objective (alpha 0.95) predicts 7-day demand
directly, with no normal-curve assumption. Backtest on 67,078 rolling 7-day
windows:

| Policy | Coverage | Avg excess | Avg shortage |
|---|---|---|---|
| Empirical safety stock (95%) | 93.2% | 8.95 | 0.58 |
| Quantile model (95%) | 94.8% | 10.09 | 0.36 |

| Item volume | Coverage | Avg excess |
|---|---|---|
| Low | 98.6% | 6.64 |
| Mid-low | 96.7% | 6.42 |
| Mid-high | 94.4% | 8.39 |
| High | 89.5% | 18.90 |

The quantile model reaches the 95% target overall, but coverage falls to 89.5%
for the highest-volume quartile, which carries most units, and over-covers
low-volume items (98.6%). Next step: calibrate the quantile per volume band.

### Hyperparameter tuning
Optuna (12 trials, tuned on the validation period only) changed three things
most: Tweedie variance power 1.26 (from 1.10), 162 leaves (from 63) and
min_data_in_leaf 36 (from 100). On the test period, with the same training
rows for both runs, test RMSE improved from 2.3079 to 2.2616 (+2.0%) and MAE
from 1.1923 to 1.1514.

## Next steps
1. Per-volume-band calibration of the quantile model.
2. Full 12-level WRMSSE across aggregation levels.
3. Refactor into a package with a config file and logging.

## How to run

pip install -r requirements.txt
python src/load_data.py
python src/features.py
python src/models.py
python src/inventory_v2.py
python -m pytest tests -q

Download calendar.csv, sell_prices.csv and sales_train_evaluation.csv from the
Kaggle M5 competition into a data/ folder first.

Dashboard: 'pip install streamlit' then 'streamlit run src/app.py'