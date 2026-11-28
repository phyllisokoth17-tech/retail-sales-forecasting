import numpy as np
import pandas as pd
import lightgbm as lgb
from features import TRAIN_END, VALID_END

ALPHA, H = 0.95, 7

df = pd.read_pickle("data/features_CA_1.pkl")
base = lgb.Booster(model_file="data/lgbm_CA_1.txt")
FEATURES = base.feature_name()
CAT = [c for c in ["item_id", "dept_id", "cat_id",
                   "event_name_1", "event_type_1"] if c in FEATURES]

df = df.sort_values(["id", "d"]).reset_index(drop=True)
g = df.groupby("id", observed=True)
df["y7"] = g["sales"].transform(
    lambda s: s.astype("float32")[::-1].rolling(H).sum()[::-1])
df["d_end"] = g["d"].shift(-(H - 1))
ok = df["y7"].notna() & ((df["d_end"] - df["d"]) == H -1)
df = df[ok].reset_index(drop=True)

tr = df[df["d"] + H - 1 <= TRAIN_END]
tr = tr[tr["d"] % 3 == 0]
va = df[(df["d"] > TRAIN_END) & (df["d"] + H - 1 <= VALID_END)]
te = df[df["d"] > VALID_END].copy()

params = dict(objective="quantile", alpha=ALPHA, learning_rate=0.05,
              num_leaves=63, min_data_in_leaf=100, feature_fraction=0.08,
              bagging_fraction=0.8, bagging_freq=1, metric="quantile",
              verbosity=-1, seed=42)
dtr = lgb.Dataset(tr[FEATURES], tr["y7"], categorical_feature=CAT)
dva = lgb.Dataset(va[FEATURES], va["y7"], categorical_feature=CAT, reference=dtr)
model = lgb.train(params, dtr, num_boost_round=600, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])

te["q"] = np.clip(model.predict(te[FEATURES],
                                num_iteration=model.best_iteration), 0, None)
y, q = te["y7"].values, te["q"].values
vol = te.groupby("id", observed=True)["y7"].transform("mean")
te["band"] = pd.qcut(vol.rank(method="first"), 4,
                     labels=["1 low", "2 mid-low", "3 mid-high", "4 high"])

lines = [f"Quantile model (alpha {ALPHA}), {len(te)} test windows of {H} days",
         f"coverage {(y <= q).mean():.1%} | excess {np.clip(q - y, 0, None).mean():.2f}"
         f" | shortage {np.clip(y - q, 0, None).mean():.2f}",
         "Previous best (empirical safety stock 95%): coverage 93.2% | excess 8.95 | shortage 0.58",
         "", "Coverage by item-volume quartile:"]
for b, part in te.groupby("band", observed=True):
    lines.append(f"  {b:11s} coverage {(part['y7'] <= part['q']).mean():.1%}"
                 f" | excess {np.clip(part['q'] - part['y7'], 0, None).mean():.2f}")

first = te[te["d"] == te["d"].min()][["id", "y7", "q"]].copy()
first["id"] = first["id"].astype(str)
first = first.rename(columns={"y7": "actual_7d", "q": "reorder_point_q95"})
first = first.round(2).sort_values("reorder_point_q95", ascending=False)
first.to_csv("reports/inventory_recommendations_quantile.csv", index=False)
lines += ["", "Top 10 reorder points (first test window):",
          first.head(10).to_string(index=False)]
text = "\n".join(lines)
print(text)
open("reports/quantile_results.txt", "w", encoding="utf-8").write(text)