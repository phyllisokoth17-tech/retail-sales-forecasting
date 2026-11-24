import numpy as np
import pandas as pd
from features import time_split

df = pd.read_pickle("data/features_CA_1.pkl")
df["id"] = df["id"].astype(str)
train, valid, test = time_split(df)
p = pd.read_pickle("data/preds_CA_1.pkl")

test = test.copy()
test["lgbm"] = p["pred"]
assert test["lgbm"].notna().all()
test["naive"] = test["lag_28"]
test["avg28"] = test["rmean_28"]

# Scale: average squared day-to-day change in training sales, per item
tr = train[["id", "d", "sales"]].sort_values(["id", "d"]).copy()
tr["sales"] = tr["sales"].astype("float32")
tr["diff2"] = tr.groupby("id")["sales"].diff() ** 2
scale = tr.groupby("id")["diff2"].mean()

# Weights: dollar sales in the 28 days before the test period
v = valid.copy()
v["usd"] = v["sales"].astype("float32") * v["sell_price"]
w = v.groupby("id")["usd"].sum()

def wrmsse(col):
    e = (test["sales"].astype("float32") - test[col]) ** 2
    mse = e.groupby(test["id"]).mean()
    d = pd.concat([mse.rename("mse"), scale.rename("scale"),
                   w.rename("w")], axis=1).dropna()
    d = d[(d["scale"] > 0) & (d["w"] > 0)]
    rmsse = np.sqrt(d["mse"] / d["scale"])
    return float((rmsse * d["w"] / d["w"].sum()).sum()), len(d)

print("Item-level WRMSSE on the test period (lower is better):")
for name, col in [("Naive (28 days ago)", "naive"),
                  ("28-day average", "avg28"), ("LightGBM", "lgbm")]:
    score, n = wrmsse(col)
    print(f"  {name:22s} {score:.4f}  ({n} items)")