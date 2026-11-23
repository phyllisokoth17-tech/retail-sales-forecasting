import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")
STORES = ["CA_1"]   # add "CA_2", "CA_3", "CA_4" later to scale up
ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def load_sales(stores=STORES):
    header = pd.read_csv(DATA / "sales_train_evaluation.csv", nrows=0).columns
    d_cols = [c for c in header if c.startswith("d_")]

    dtypes = {c: "category" for c in ID_COLS}
    dtypes.update({c: np.int16 for c in d_cols})

    df = pd.read_csv(DATA / "sales_train_evaluation.csv", dtype=dtypes)
    df = df[df["store_id"].isin(stores)].reset_index(drop=True)
    for c in ID_COLS:
        df[c] = df[c].cat.remove_unused_categories()

    long = df.melt(id_vars=ID_COLS, value_vars=d_cols,
                   var_name="d", value_name="sales")
    return long


def load_calendar():
    cal = pd.read_csv(DATA / "calendar.csv", parse_dates=["date"])
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int16")
    cal["snap_CA"] = cal["snap_CA"].astype("int8")
    cols = ["d", "date", "wm_yr_wk", "wday", "month", "year",
            "event_name_1", "event_type_1", "snap_CA"]
    return cal[cols]


def load_prices(sales):
    prices = pd.read_csv(DATA / "sell_prices.csv",
                         dtype={"wm_yr_wk": np.int16, "sell_price": np.float32})
    prices = prices[prices["store_id"].isin(sales["store_id"].cat.categories)]
    for c in ["store_id", "item_id"]:
        prices[c] = pd.Categorical(prices[c],
                                   categories=sales[c].cat.categories)
    return prices


def build_dataset():
    sales = load_sales()
    cal = load_calendar()
    df = sales.merge(cal, on="d", how="left")
    df = df.merge(load_prices(sales),
                  on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df["d"] = df["d"].str[2:].astype("int16")
    df["event_name_1"] = df["event_name_1"].astype("category")
    df["event_type_1"] = df["event_type_1"].astype("category")
    return df


if __name__ == "__main__":
    df = build_dataset()
    print(df.shape)
    print(df.head())
    print(f"Memory: {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")
    df.to_pickle(DATA / "sales_CA_1.pkl")
    print("Saved data/sales_CA_1.pkl")