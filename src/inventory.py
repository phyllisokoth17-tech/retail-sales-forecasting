import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import norm
from features import time_split

LEAD_TIME = 7       # days between placing an order and receiving it
SERVICE = 0.95      # target: demand covered in 95% of cycles
Z = norm.ppf(SERVICE)

df = pd.read_pickle("data/features_CA_1.pkl")
train, valid, test = time_split(df)

DROP = ["id", "sales", "date", "d", "store_id", "year", "wm_yr_wk"]
FEATURES = [c for c in df.columns if c not in DROP]

model = lgb.Booster(model_file="data/lgbm_CA_1.txt")

valid = valid.copy()
test= test.copy()
valid["pred"] = model.predict(valid[FEATURES])
test["pred"] = model.predict(test[FEATURES])
for part in (valid, test):
    part["id"].astype(str)

# Forecast error spread per item, measured on VALIDATION only
valid["err"] = valid["sales"] - valid["pred"]
sigma = valid.groupby("id")["err"].std().fillna(0)

#  Safety stock = z * sigma_daily * sqrt(lead time)
safety = Z * sigma * np.sqrt(LEAD_TIME)

# Backtest on TEST: rolling 7-day windows
pred_w = test.pivot(index="d", columns="id", values="pred")
true_w = test.pivot(index="d", columns="id", values="sales")
pred_sum = pred_w.rolling(LEAD_TIME).sum().iloc[LEAD_TIME - 1:]
true_sum = true_w.rolling(LEAD_TIME).sum().iloc[LEAD_TIME - 1:]

safety = safety.reindex(pred_sum.columns).fillna(0)
with_ss = pred_sum + safety         # forecast + safety stock
no_ss = pred_sum                    # forecast only

print(f"Target service level: {SERVICE:.0%}  (z = {Z:.3f}, lead time = {LEAD_TIME} days)")
print("\nBacktest on the last 28 days (rolling 7-day windows):")
for name, stock in [("Forecast only", no_ss), ("Forecast + safety stock", with_ss)]:
    hit = (true_sum <= stock).values.mean()
    excess = (stock - true_sum).clip(lower=0).values.mean()
    short = (true_sum - stock).clip(lower=0).values.mean()
    print(f"  {name:26s} service achieved: {hit:6.1%} | "
          f"avg excess units: {excess:5.2f} | avg shortage units: {short:5.2f}")
    
# Recommendations for the first window
first = pred_sum.index[0]
rec = pd.DataFrame({
    "forecast_7d": pred_sum.loc[first].values,
    "daily_error_sd": sigma.reindex(pred_sum.columns).values,
    "safety_stock": safety.values,
}, index=pred_sum.columns)
rec["reorder_point"] = rec["forecast_7d"] + rec["safety_stock"]
assert (rec["reorder_point"] >= rec["forecast_7d"]).all()
rec = rec.round(2).sort_values("forecast_7d", ascending=False)
rec.to_csv("reports/inventory_recommendations.csv")
print("\nTop 10 items by 7-day forecast:")
print(rec.head(10))
print("\nSaved reports/inventory_recommendations.csv")