import numpy as np
import pandas as pd
import lightgbm as lgb
from features import time_split

df = pd.read_pickle("data/features_CA_1.pkl")
train, valid, test = time_split(df)

DROP = ["id", "sales", "date", "d", "store_id", "year", "wm_yr_wk"]
FEATURES = [c for c in df.columns if c not in DROP]
CAT = [c for c in ["item_id", "dept_id", "cat_id",
                   "event_name_1", "event_type_1"] if c in FEATURES]

def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))

def mae(y, p):
    return float(np.mean(np.abs(y - p)))

# ---- Baselines (no learning) ----
rows = []
for name, part in [("valid", valid), ("test", test)]:
    y = part["sales"].values
    for bname, col in [("naive (sales 28 days ago)", "lag_28"),
                       ("28-day average", "rmean_28")]:
        p = part[col].values
        rows.append((bname, name, rmse(y, p), mae(y, p)))

# ---- LightGBM ----
dtrain = lgb.Dataset(train[FEATURES], train["sales"], categorical_feature=CAT)
dvalid = lgb.Dataset(valid[FEATURES], valid["sales"],
                     categorical_feature=CAT, reference=dtrain)

params = dict(
    objective="tweedie", tweedie_variance_power=1.1,
    learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    metric="rmse", verbosity=-1, seed=42,
)

model = lgb.train(
    params, dtrain, num_boost_round=500, valid_sets=[dvalid],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
)

for name, part in [("valid", valid), ("test", test)]:
    p = model.predict(part[FEATURES], num_iteration=model.best_iteration)
    y = part["sales"].values
    rows.append(("LightGBM", name, rmse(y, p), mae(y, p)))
    if name == "test":
        out = part[["id", "item_id", "d", "sales"]].copy()
        out["pred"] = p
        out.to_pickle("data/preds_CA_1.kl")

res = pd.DataFrame(rows, columns=["model", "split", "RMSE", "MAE"]).round(4)
print("\n", res.to_string(index=False))

imp = pd.Series(model.feature_importance("gain"), index=FEATURES)
print("\nTop 10 features by gain:")
print((imp / imp.sum()).nlargest(10).round(3))

model.save_model("data/lgbm_CA_1.txt")
print("\nSaved data/preds_CA_1.pkl and data/lgbm_CA-1.txt")