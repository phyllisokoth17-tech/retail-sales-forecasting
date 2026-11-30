import logging

import lightgbm as lgb
import pandas as pd

from .config import Config
from .metrics import mae, rmse

logger = logging.getLogger(__name__)

DROP = ["id", "sales", "date", "d", "store_id", "year", "wm_yr_wk"]
CATEGORICAL = ["item_id", "dept_id", "cat_id", "event_name_1", "event_type_1"]

def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model inputs: every column that is not an indentifier or the target."""
    return [c for c in df.columns if c not in DROP]

def train_lgbm(train: pd.DataFrame, valid: pd.DataFrame, cfg: Config) -> lgb.Booster:
    """Train LightGBM with early stopping on the validation set."""
    params = dict(cfg.lgbm)
    rounds = params.pop("num_boost_round", 600)
    stop = params.pop("early_stopping_rounds", 50)
    params.update(metric="rmse", verbosity=-1)
    feats = feature_columns(train)
    cat = [c for c in CATEGORICAL if c in  feats]
    dtr = lgb.Dataset(train[feats], train["sales"], categorical_feature=cat)
    dva = lgb.Dataset(valid[feats], valid["sales"], categorical_feature=cat,
                      reference=dtr)
    return lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(stop),
                                lgb.log_evaluation(100)])

def predict(model: lgb.Booster, df: pd.DataFrame):
    """Predict daily sales for the rows of `df`."""
    return model.predict(df[model.feature_name()],
                         num_iteration=model.best_iteration)

def score(test: pd.DataFrame, pred, cfg: Config) -> dict:
    """RMSE and MAE of the model and of the two baselines."""
    y = test["sales"].astype("float32").to_numpy()
    wmax = max(cfg.rolling_windows)
    candidates = {
        f"naive ({cfg.horizon} days ago)": test[f"lag_{cfg.horizon}"].to_numpy(),
        f"{wmax}-day average": test[f"rmean_{wmax}"].to_numpy(),
        "LightGBM": pred,
    }
    return {name: {"RMSE": round(rmse(y, p), 4), "MAE": round(mae(y, p), 4)}
            for name, p in candidates.items()}