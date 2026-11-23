import numpy as np
import pandas as pd

HORIZON = 28
TRAIN_END = 1885    # train: d <= 1885
VALID_END = 1913    # valid: 1886-1913, test: 1914-1941 (last 28 days)

def add_features(df):
    # Keep only rows where the itemhad a price (i.e. was on sale)
    df = df[df["sell_price"].notna()].copy()
    df = df.sort_values(["id", "d"]).reset_index(drop=True)
    g = df.groupby("id", observed=True)

    # Lags: all >= 28 days back, so they exist at forecast time
    for lag in (28, 35, 42, 56):
        df[f"lag_{lag}"] = g["sales"].shift(lag).astype("float32")

    # Rolling means over lag_28 (so they only use data >= 28 days old)
    g = df.groupby("id", observed=True)
    for w in (7, 14, 28):
        df[f"rmean_{w}"] = (
            g["lag_28"].transform(lambda s: s.rolling(w).mean()).astype("float32")
        )
    df["rstd_28"] = (
        g["lag_28"].transform(lambda s: s.rolling(28).std()).astype("float32")
    )

    # Price features
    df["price_ratio"] = (
        df["sell_price"] / g["sell_price"].transform("max")
    ).astype("float32")
    df["price_vs_mean"] = (
        df["sell_price"] / g["sell_price"].transform("mean")
    ).astype("float32")

    # Item age: days since the item first had a price
    first_d = g["d"].transform("min")
    df["age"] = (df["d"] - first_d).astype("int16")

    # Calender extras
    df["is_event"] = df["event_name_1"].notna().astype("int8")
    df["dayofmonth"] = df["date"].dt.day.astype("int8")
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype("int8")
    
    # Drop the warm-up rows that have no rolling history yet
    df = df.dropna(subset=["rmean_28", "lag_56"]).reset_index(drop=True)
    return df

def time_split(df):
    train = df[df["d"] <= TRAIN_END]
    valid = df[(df["d"] > TRAIN_END) & (df["d"] <= VALID_END)]
    test = df[df["d"] > VALID_END]
    return train, valid, test

if __name__ == "__main__":
    df = pd.read_pickle("data/sales_CA_1.pkl")
    feats = add_features(df)
    print("Shape:", feats.shape)
    print("Missing values per column:")
    print(feats.isna().sum()[lambda s: s > 0])

    train, valid, test = time_split(feats)
    print("\nTrain:", len(train), "| days", train["d"].min(), "-", train["d"].max())
    print("Valid:", len(valid), "| days", valid["d"].min(), "-", valid["d"].max())
    print("Test: ", len(test), "| days", test["d"].min(), "-", test["d"].max())
    assert train["d"].max() < valid["d"].min() < test["d"].min()
    print("\nSplit is trictly chronological: no overlap, no leakage.")

    feats.to_pickle("data/features_CA_1.pkl")
    print("Saved data/features_CA_1.pkl")