import gc
import numpy as np
import pandas as pd
import lightgbm as lgb

FOLD_ENDS = [1941, 1913, 1885]   # each fold tests line 28 days ending here
ROUNDS = 277

df = pd.read_pickle("data/features_CA_1.pkl")
base = lgb.Booster(model_file="data/lgbm_CA_1.txt")
FEATURES = base.feature_name()
CAT = [c for c in ["item_id", "dept_id", "cat_id",
                   "event_name_1", "event-type_1"] if c in FEATURES]
PARAMS = dict(objective="tweedie", tweedie_variance_power=1.1,
              learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              verbosity=-1, seed=42)

def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))

def mae(y, p):
    return float(np.mean(np.abs(y - p)))

rows = []
for end in FOLD_ENDS:
    tr = df[df["d"] <= end - 28]
    tr = tr[tr["d"] % 2 == 0]
    te = df[(df["d"] > end - 28) & (df["d"] <= end)]
    model = lgb.train(PARAMS, lgb.Dataset(tr[FEATURES], tr["sales"],
                                          categorical_feature=CAT),
                        num_boost_round=ROUNDS)
    y = te["sales"].astype("float32").values
    for name, p in [("naive", te["lag_28"].values),
                    ("avg28", te["rmean_28"].values),
                    ("lgbm", model.predict(te[FEATURES]))]:
        rows.append((end, name, rmse(y, p), mae(y, p)))
        print("fold", end, "done", flush=True)
        gc.collect()

res = pd.DataFrame(rows, columns=["fold_end", "model", "RMSE", "MAE"])
rm = res.pivot(index="fold_end", columns="model", values="RMSE")
ma = res.pivot(index="fold_end", columns="model", values="MAE")
rm["gain_%"] = (1 - rm["lgbm"] / rm["avg28"]) * 100
ma["gain_%"] = (1 - ma["lgbm"] / ma["avg28"]) * 100

text = ("Rolling-origin CV (training uses every 2nd day, 277 rounds)\n\n"
        "RMSE by fold:\n" + rm.round(4).to_string() +
        "\n\nMAE by fold:\n" + ma.round(4).to_string() +
        f"\n\nRMSE gain vs 28-day average: mean {rm['gain_%'].mean():.1f}%"
        f", std {rm['gain_%'].std():.1f}%, min {rm['gain_%'].min():.1f}%"
        f"\nMAE gain: mean {ma['gain_%'].mean():.1f}%"
        f", std {ma['gain_%'].std():.1f}%, min {ma['gain_%'].min():.1f}%"
        f"\nLightGBM beats the 28-day average in"
        f"{int((rm['gain_%'] > 0).sum())} of {len(rm)} folds (RMSE)")
print(text)
open("reports/cv_results.txt", "w", encoding="utf-8").write(text)