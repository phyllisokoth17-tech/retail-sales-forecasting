import json

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna

from features import TRAIN_END, VALID_END

N_TRIALS = 60
TIMEOUT = 4 * 3600

df = pd.read_pickle("data/features_CA_1.pkl")
base = lgb.Booster(model_file="data/lgbm_CA_1.txt")
FEATURES = base.feature_name()
CAT = [c for c in ["item_id", "dept_id", "cat_id",
                   "event_name_1", "event_type_1"] if c in FEATURES]

tr = df[df["d"] <= TRAIN_END]
va = df[(df["d"] > TRAIN_END) & (df["d"] <= VALID_END)]
te = df[df["d"] > VALID_END]
tr_fast = tr[tr["d"] % 3 == 0]


def objective(trial):
    params = dict(
        objective="tweedie",
        tweedie_variance_power=trial.suggest_float("tweedie_variance_power", 1.05, 1.5),
        learning_rate=0.05,
        num_leaves=trial.suggest_int("num_leaves", 31, 511, log=True),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 600, log=True),
        feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
        bagging_freq=1,
        lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 100, log=True),
        lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
        metric="rmse", verbosity=-1, seed=42)
    dtr = lgb.Dataset(tr_fast[FEATURES], tr_fast["sales"], categorical_feature=CAT)
    dva = lgb.Dataset(va[FEATURES], va["sales"], categorical_feature=CAT,
                      reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=800, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
    return m.best_score["valid_0"]["rmse"]


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(
    direction="minimize", study_name="lgbm_ca1",
    storage="sqlite:///reports/optuna.db", load_if_exists=True,
    sampler=optuna.samplers.TPESampler(seed=42))
done = len(study.trials)
if done < N_TRIALS:
    study.optimize(objective, n_trials=N_TRIALS - done, timeout=TIMEOUT)

best = dict(study.best_params)
best.update(objective="tweedie", learning_rate=0.05, bagging_freq=1,
            verbosity=-1, seed=42)
default = dict(objective="tweedie", tweedie_variance_power=1.1,
               learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
               verbosity=-1, seed=42)

tr_final = tr[tr["d"] % 2 == 0]
y = te["sales"].astype("float32").values
out = {}
for name, params in [("default", default), ("tuned", best)]:
    dtr = lgb.Dataset(tr_final[FEATURES], tr_final["sales"], categorical_feature=CAT)
    dva = lgb.Dataset(va[FEATURES], va["sales"], categorical_feature=CAT,
                      reference=dtr)
    m = lgb.train({**params, "metric": "rmse"}, dtr, num_boost_round=800,
                  valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    p = m.predict(te[FEATURES], num_iteration=m.best_iteration)
    out[name] = (float(np.sqrt(np.mean((y - p) ** 2))),
                 float(np.mean(np.abs(y - p))), m.best_iteration)

text = (f"Optuna: {len(study.trials)} trials, best valid RMSE {study.best_value:.4f}\n"
        f"Best params: {json.dumps(best)}\n\n"
        "Test period (same training rows, early stopping on validation for both):\n"
        f"  default  RMSE {out['default'][0]:.4f}  MAE {out['default'][1]:.4f}  "
        f"rounds {out['default'][2]}\n"
        f"  tuned    RMSE {out['tuned'][0]:.4f}  MAE {out['tuned'][1]:.4f}  "
        f"rounds {out['tuned'][2]}\n"
        f"  RMSE change: {(1 - out['tuned'][0] / out['default'][0]) * 100:+.2f}%")
print(text)
open("reports/tuning_long_results.txt", "w", encoding="utf-8").write(text)
json.dump(best, open("reports/best_params_long.json", "w"), indent=2)