import numpy as np
import pandas as pd

def add_features(df, cfg):
    """Add leakage-safe lag, rolling, price and calender features."""
    for lag in cfg.lags:
        if lag < cfg.horizon:
            raise ValueError(f"lag {lag} is shorter than the horizon {cfg.horizon}")
    df = df[df["sell_price"].notna()].copy()
    df = df.sort_values(["id", "d"]).reset_index(drop=True)

    g = df.groupby("id", observed=True)
    for lag in cfg.lags:
        df[f"lag_{lag}"] = g["sales"].shift(lag).astype("float32")

    base = f"lag_{cfg.horizon}"
    g = df.groupby("id", observed=True)
    for w in cfg.rolling_windows:
        df[f"rmean_{w}"] = g[base].transform(lambda s: s.rolling(w).mean()).astype("float32")
    wmax = max(cfg.rolling_windows)
    df[f"rstd_{wmax}"] = g[base].transform(lambda s: s.rolling(wmax).std()).astype("float32")

    df["price_ratio"] = (df["sell_price"] / g["sell_price"].transform("max")).astype("float32")
    df["price_vs_mean"] = (df["sell_price"] / g["sell_price"].transform("max")).astype("float32")
    df["age"] = (df["d"] - g["d"].transform("min")).astype("int16")
    df["is_event"] = df["event_name_1"].notna().astype("int8")
    df["dayofmonth"] = df["date"].dt.day.astype("int8")
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype("int8")

    df = df.dropna(subset=[f"lag_{max(cfg.lags)}", f"rmean_{wmax}"]).reset_index(drop=True)
    return df

def time_split(df, cfg):
    """Chronological train / validation / test split."""
    train = df[df["d"] <= cfg.train_end]
    valid = df[(df["d"] > cfg.train_end) & (df["d"] <= cfg.valid_end)]
    test = df[df["d"] > cfg.valid_end]
    return train, valid, test