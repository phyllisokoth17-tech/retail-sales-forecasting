import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from features import TRAIN_END, VALID_END

N_TRIALS = 12
df = pd.read_pickle("data/features_CA_1.pkl")
base = lgb.Booster(model_file="data/lgbm_CA_1.txt")
FEATURES = base.feature_name()
CAT = [c for c in ["item_id", "dept_id", "cat_id",
                   "event_name_1", "event_type_1"] if c in FEATURES]

tr = df[df["d"] <= TRAIN_END]
va = df[(df["d"] > TRAIN_END) & (df["d"] <= VALID_END)]
te = df[df["d"] > VALID_END]
tr_fast = tr[tr["d"] % 4 == 0]

def objective(trial):
    params = dict(
        objective="tweedie",
        tweedie_variance_power=trial.suggest_float("tvp", 1.05, 1.5),
        learning_rate=0.05,
        num_leaves=trial.suggest_int("num_leaves", 31, 255, log=True),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 400, log=True),
        feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
        bagging_freq=1,
        lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 50, log=True),
        metric="rmse", verbosity=-1, seed=42)
    dtr = lgb.Dataset(tr_fast[FEATURES], tr_fast["sales"], categorical_feature=CAT)
    dva = lgb.Dataset(va[FEATURES], va["sales"], categorical_feature=CAT,
                      reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=600, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
    trial.set_user_attr("rounds", m.best_iteration)
    return m.best_score["valid_0"]["rmse"]

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=N_TRIALS)
for t in study.trials:
    print(f"trial {t.number}: valid RMSE {t.value:.4f}", flush=True)

best = dict(study.best_params)
best["tweedie_variance_power"] = best.pop("tvp")
best.update(objective="tweedie", learning_rate=0.05, bagging_freq=1,
            verbosity=-1, seed=42)
rounds = study.best_trial.user_attrs["rounds"]
default = dict(objective="tweedie", tweedie_variance_power=1.1,
               learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
               feature_fraction=0.08, bagging_fraction=0.08, bagging_freq=1,
               verbosity=-1, seed=42)
tr_final = tr[tr["d"] % 2 == 0]
y = te["sales"].astype("float32").values
out = {}
for name, params, n in [("default", default, 277), ("tuned", best, rounds)]:
    m = lgb.train(params, lgb.Dataset(tr_final[FEATURES], tr_final["sales"],
                                      categorical_feature=CAT),
                   num_boost_round=n)
    p = m.predict(te[FEATURES])
    out[name] = (float(np.sqrt(np.mean((y - p) ** 2))),
                 float(np.mean(np.abs(y - p))))
text = (f"Optuna: {N_TRIALS} trials, best valid RMSE {study.best_value:.4f}\n"
        f"Best params: {json.dumps(best)}\nBest rounds: {rounds}\n\n"
        "Test period (same training rows for both):\n"
        f" default RMSE {out['default'][0]:.4f} MAE {out['default'][1]:.4f}\n"
        f" tuned   RMSE {out['tuned'][0]:.4f} MAE {out['tuned'][1]:.4f}\n"
        f" RMSE change: {(1 - out['tuned'][0] / out['default'][0]) * 100:+.2f}%")
print(text)
open("reports/tuning_results.txt", "w", encoding="utf-8").write(text)
json.dump(best, open("reports/best_params.json", "w"), indent=2)