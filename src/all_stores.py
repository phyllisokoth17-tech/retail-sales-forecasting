import gc
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

import load_data as ld
from features import add_features, time_split

DATA = Path("data")
STORES = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3",
          "WI_1", "WI_2", "WI_3"]
DROP = ["id", "sales", "date", "d", "store_id", "state_id", "year", "wm_yr_wk"]
OUT = Path("reports/all_stores_results.csv")
PARAMS = dict(objective="tweedie", tweedie_variance_power=1.1,
              learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              metric="rmse", verbosity=-1, seed=42)


def load_calendar(state):
    cal = pd.read_csv(DATA / "calendar.csv", parse_dates=["date"])
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int16")
    cal["snap"] = cal[f"snap_{state}"].astype("int8")
    return cal[["d", "date", "wm_yr_wk", "wday", "month", "year",
                "event_name_1", "event_type_1", "snap"]]


def build(store):
    state = store.split("_")[0]
    sales = ld.load_sales([store])
    df = sales.merge(load_calendar(state), on="d", how="left")
    df = df.merge(ld.load_prices(sales),
                  on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df["d"] = df["d"].str[2:].astype("int16")
    df["event_name_1"] = df["event_name_1"].astype("category")
    df["event_type_1"] = df["event_type_1"].astype("category")
    return df


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


rows, done = [], set()
if OUT.exists():
    old = pd.read_csv(OUT)
    rows = old.values.tolist()
    done = set(old["store"])

for store in STORES:
    if store in done:
        print("skip", store, flush=True)
        continue
    print(f"\n=== {store} ===", flush=True)
    df = add_features(build(store))
    train, valid, test = time_split(df)
    feats = [c for c in df.columns if c not in DROP]
    cat = [c for c in ["item_id", "dept_id", "cat_id",
                       "event_name_1", "event_type_1"] if c in feats]
    tr = train[train["d"] % 2 == 0]
    dtr = lgb.Dataset(tr[feats], tr["sales"], categorical_feature=cat)
    dva = lgb.Dataset(valid[feats], valid["sales"],
                      categorical_feature=cat, reference=dtr)
    model = lgb.train(PARAMS, dtr, num_boost_round=600, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50),
                                 lgb.log_evaluation(100)])
    y = test["sales"].astype("float32").values
    pred = model.predict(test[feats], num_iteration=model.best_iteration)
    for name, p in [("naive (28 days ago)", test["lag_28"].values),
                    ("28-day average", test["rmean_28"].values),
                    ("LightGBM", pred)]:
        rows.append([store, name, round(rmse(y, p), 4), round(mae(y, p), 4)])
    out = test[["id", "item_id", "d", "sales"]].copy()
    out["pred"] = pred
    out.to_pickle(DATA / f"all_preds_{store}.pkl")
    model.save_model(str(DATA / f"all_lgbm_{store}.txt"))
    pd.DataFrame(rows, columns=["store", "model", "RMSE", "MAE"]).to_csv(
        OUT, index=False)
    print(f"Finished {store}", flush=True)
    del df, train, valid, test, tr, dtr, dva, model, out
    gc.collect()

res = pd.read_csv(OUT)
rm = res.pivot(index="store", columns="model", values="RMSE")
rm["gain_%"] = (1 - rm["LightGBM"] / rm["28-day average"]) * 100
print("\nRMSE by store and gain of LightGBM over the 28-day average:")
print(rm.round(4).to_string())
print(f"\nMean gain {rm['gain_%'].mean():.1f}% | min {rm['gain_%'].min():.1f}% "
      f"| max {rm['gain_%'].max():.1f}% | wins in "
      f"{int((rm['gain_%'] > 0).sum())} of {len(rm)} stores")