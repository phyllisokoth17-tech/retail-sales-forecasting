from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retail_forecast.config import Config
from retail_forecast.features import add_features, time_split
from retail_forecast.inventory import safety_stock
from retail_forecast.metrics import coverage, mae, rmse

def make_cfg():
    return Config(data_dir=Path("data"), reports_dir=Path("reports"),
                  stores=["CA_1"], horizon=28, train_end=100, valid_end=110,
                  lags=[28, 35, 42, 56], rolling_windows=[7, 14, 28],
                  lead_time=7, service_level=0.95, lgbm={})

def make_df(n_items=3, n_days=140, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(f"item{i}", d, int(rng.poisson(3)), 2.0 + 0.1 * i)
            for i in range(n_items) for d in range(1, n_days + 1)]
    df = pd.DataFrame(rows, columns=["id", "d", "sales", "sell_price"])
    df["date"] = pd.Timestamp("2011-01-29") + pd.to_timedelta(df["d"] - 1, unit="D")
    df["event_name_1"] = np.nan
    return df

def test_lag_28_matches_sales_28_days_earlier():
    df = make_df()
    out = add_features(df, make_cfg())
    lookup = df.set_index(["id", "d"])["sales"]
    idx = pd.MultiIndex.from_arrays([out["id"], out["d"] - 28])
    np.testing.assert_allclose(out["lag_28"].to_numpy(), lookup.reindex(idx).to_numpy())

def test_features_never_see_the_future():
    cfg, df, cut = make_cfg(), make_df(), 100
    changed = df.copy()
    changed.loc[changed["d"] >= cut, "sales"] += 50
    a, b = add_features(df, cfg), add_features(changed, cfg)
    cols = [c for c in a.columns if c.startswith(("lag_", "rmean_", "rstd_"))]
    safe = a["d"] < cut + cfg.horizon
    assert safe.sum() > 0
    np.testing.assert_allclose(a.loc[safe, cols].to_numpy(),
                               b.loc[safe, cols].to_numpy(), equal_nan=True)
    assert not np.allclose(a.loc[~safe, cols].to_numpy(),
                           b.loc[~safe, cols].to_numpy(), equal_nan=True)
    
def test_time_split_is_chronological():
    cfg = make_cfg()
    out = add_features(make_df(), cfg)
    tr, va, te = time_split(out, cfg)
    assert tr["d"].max() < va["d"].min() <= va["d"].max() < te["d"].min()
    assert len(tr) + len(va) + len(te) == len(out)

def test_rmse_and_mae_known_values():
    y, p = np.array([1, 2, 3]), np.array([1, 2, 5])
    assert mae(y,p) == pytest.approx(2 / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt(4 / 3))

def test_coverage():
    assert coverage(np.array([1, 2, 3]), np.array([1, 2, 2])) == pytest.approx(2 / 3)

def test_safety_stock_known_values():
    assert safety_stock(1.0, 4, 0.975) == pytest.approx(1.959964 * 2, rel=1e-4)

def test_safety_stock_grows_with_service_level():
    assert safety_stock(2.0, 7, 0.99) > safety_stock(2.0, 7, 0.90) > 0

def test_zero_error_spread_needs_no_buffer():
    assert safety_stock(0.0, 7, 0.95) == 0