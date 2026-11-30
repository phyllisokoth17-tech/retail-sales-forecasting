import logging

import numpy as np
import pandas as pd

from .config import Config

logger = logging.getLogger(__name__)

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

def state_of(store: str) -> str:
    """'CA_1' -> 'CA'."""
    return store.split("_")[0]

def load_sales(cfg: Config, store: str) -> pd.DataFrame:
    """Daily sales of one store in long format, using small interger types."""
    path = cfg.data_dir / "sales_train_evaluation.csv"
    header = pd.read_csv(path, nrows=0).columns
    d_cols = [c for c in header if c.startswith("d_")]
    dtypes = {c: "category" for c in ID_COLS}
    dtypes.update({c: np.int16 for c in d_cols})
    df = pd.read_csv(path, dtype=dtypes)
    df = df[df["store_id"] == store].reset_index(drop=True)
    for c in ID_COLS:
        df[c] = df[c].cat.remove_unused_categories()
    return df.melt(id_vars=ID_COLS, value_vars=d_cols,
                   var_name="d", value_name="sales")

def load_calendar(cfg: Config, store: str) -> pd.DataFrame:
    """Calendar with the SNAP flag of the store's own state in column 'snap'."""
    cal = pd.read_csv(cfg.data_dir / "calendar.csv", parse_dates=["date"])
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int16")
    cal["snap"] = cal[f"snap_{state_of(store)}"].astype("int8")
    cols = ["d", "date", "wm_yr_wk", "wday", "month", "year",
            "event_name_1", "event_type_1", "snap"]
    return cal[cols]

def load_prices(cfg: Config, sales: pd.DataFrame) -> pd.DataFrame:
    """Weekly sell prices for the stores present in 'sales'."""
    prices = pd.read_csv(cfg.data_dir / "sell_prices.csv",
                         dtype={"wm_yr_wk": np.int16, "sell_price": np.float32})
    prices = prices[prices["store_id"].isin(sales["store_id"].cat.categories)].copy()
    for c in ["store_id", "item_id"]:
        prices[c] = pd.Categorical(prices[c], categories=sales[c].cat.categories)
    return prices

def build_dataset(cfg: Config, store: str) -> pd.DataFrame:
    """Sales + calendar + prices for one store, ready for add_features."""
    sales = load_sales(cfg, store)
    df = sales.merge(load_calendar(cfg, store), on="d", how="left")
    df = df.merge(load_prices(cfg, sales),
                  on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df["d"] = df["d"].str[2:].astype("int16")
    for c in ["event_name_1", "event_type_1"]:
        df[c] = df[c].astype("category")
    logger.info("%s: %d rows, %.2f GB", store, len(df),
                df.memory_usage(deep=True).sum() / 1e9)
    return df 