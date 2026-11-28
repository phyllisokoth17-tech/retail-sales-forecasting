import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import norm
from features import time_split

LEAD = 7
DROP = ["id", "sales", "date", "d", "store_id", "year", "wm_yr-wk"]

df = pd.read_pickle("data/features_CA_1.pkl")
train, valid, test = time_split(df)
model = lgb.Booster(model_file="data/lgbm_CA_1.txt")
FEATURES = model.feature_name()

def prep(part):
    part = part.copy()
    part["id"] = part["id"].astype(str)
    part["pred"] = model.predict(part[FEATURES])
    return part

valid, test = prep(valid), prep(test)

def windows(part):
    pw = part.pivot(index="d", columns="id", values="pred")
    tw = part.pivot(index="d", columns="id", values="sales")
    return (pw.rolling(LEAD).sum().iloc[LEAD - 1:],
            tw.rolling(LEAD).sum().iloc[LEAD - 1:])

pv, tv = windows(valid)
pt, tt = windows(test)
cols = pv.columns.intersection(pt.columns)
pv, tv, pt, tt = pv[cols], tv[cols], pt[cols], tt[cols]

# Normal-approximation safety stock (the original method)
sigma = (valid["sales"] - valid["pred"]).groupby(valid["id"]).std()
sigma = sigma.reindex(cols).fillna(0)
normal_ss = norm.ppf(0.95) * sigma * np.sqrt(LEAD)

# Empirical safety stock: quantile of 7-day shortfalls, per volume decile
res = tv - pv
grp = pd.qcut(pv.mean().rank(method="first"), 10, labels=False)

def empirical_ss(service):
    s = pd.Series(0.0, index=cols)
    for g in range(10):
        members = grp[grp == g].index
        q = np.nanquantile(res[members].values, service)
        s[members] = max(float(q), 0.0)
    return s

def score(stock):
    ok = (tt.notna() & stock.notna()).values
    hit = ((tt <= stock).values & ok).sum() / ok.sum()
    exc = np.nanmean((stock - tt).clip(lower=0).values[ok])
    sho = np.nanmean((tt - stock).clip(lower=0).values[ok])
    return hit, exc, sho

rows = [("Forecast only", score(pt))]
rows.append(("Forecast + normal safety stock (95%)", score(pt + normal_ss)))
for svc in (0.90, 0.95, 0.99):
    rows.append((f"Forecast + empirical safety stock ({svc:.0%})",
                 score(pt + empirical_ss(svc))))
    
lines = ["Backtest on the last 28 days(rolling 7-day windows)", ""]
for name, (hit, exc, sho) in rows:
    lines.append(f"{name:45s} coverage {hit:6.1%} | excess {exc:6.2f} | shortage {sho:5.2f}")
text = "\n".join(lines)
print(text)
open("reports/inventory_v2.txt", "w", encoding="utf-8").write(text)

s95 = empirical_ss(0.95)
rec = pd.DataFrame({"forecast_7d": pt.iloc[0], "safety_stock": s95})
rec["reorder_point"] = rec["forecast_7d"] + rec["safety_stock"]
rec = rec.round(2).sort_values("forecast_7d", ascending=False)
rec.to_csv("reports/inventory_recommendations_v2.csv")
print("\nTop 10 (ampirical 95%):")
print(rec.head(10).to_string())