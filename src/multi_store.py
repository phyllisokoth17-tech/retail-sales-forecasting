import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
import load_data as ld
from features import add_features, time_split

STORES = ["CA_2", "CA_3", "CA_4"]
DROP = ["id", "sales", "date", "d", "store_id", "state_id", "year", "wm_yr_wk"]
PARAMS = dict(
    objectives="tweedie", tweedie_variance_power=1.1,
    learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    metric="rmse", verbosity=-1, seed=42,
)

def build(store):
    sales = ld.load_sales([store])
    cal = ld.load_calendar()
    df = sales.merge(cal, on="d", how="left")
    df = df.merge(ld.load_prices(sales),
                  on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df["d"] = df["d"].str[2:].astype("int16")
    df["event_name_1"] = df["event_name_1"].astype("category")
    df["event_type_1"] = df["event_type_1"].astype("category")
    return df

def rmse(y,p):
    return float(np.sqrt(np.mean((y - p) ** 2)))

def mae(y, p):
    return float(np.mean(np.abs(y - p)))

rows =[]
for store in STORES:
    print(f"\n=== {store} ===", flush=True)
    df = add_features(build(store))
    train, valid, test = time_split(df)
    feats = [c for c in df.columns if c not in DROP]
    cat = [c for c in ["item_id", "dept_in", "cat_id",
                       "event_name_1", "event_type_1"] if c in feats]
    dtrain = lgb.Dataset(train[feats], train["sales"], categorical_feature=cat)
    dvalid = lgb.Dataset(valid[feats], valid["sales"],
                         categorical_feature=cat, reference=dtrain)
    model = lgb.train(PARAMS, dtrain, num_boost_round=500,
                      valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(50),
                                 lgb.log_evaluation(100)])
    y = test["sales"].values
    pred = model.predict(test[feats], num_iteration=model.best_iteration)
    for name, p in [("naive (28 days ago)", test["lag_28"].values),
                    ("28-day average", test["rmean_28"].values),
                    ("LightGBM", pred)]:
        rows.append((store, name, rmse(y, p), mae(y, p)))
    out = test[["id", "item_id", "d", "sales"]].copy()
    out["pred"] = pred
    out.to_pickle(f"data/preds_{store}.pkl")
    model.save_model(f"data/lgm_{store}.txt")
    pd.DataFrame(rows, columns=["store", "model", "RMSE", "MAE"]).round(4) \
        .to_csv("reports/store_results.csv", index=False)
    print(f"Finished {store}", flush=True)
    del df, train, valid, test, dtrain, dvalid, model
    gc.collect()

print(pd.read_csv("reports/store_results.csv").to_string(index=False))
    