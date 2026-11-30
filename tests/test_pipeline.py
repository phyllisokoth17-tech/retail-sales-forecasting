import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import time_split  # noqa: E402

DATA = ROOT / "data" / "features_CA_1.pkl"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="no data in CI")


@pytest.fixture(scope="module")
def feats():
    return pd.read_pickle(ROOT / "data" / "features_CA_1.pkl")


def test_split_is_chronological(feats):
    tr, va, te = time_split(feats)
    assert tr["d"].max() < va["d"].min()
    assert va["d"].max() < te["d"].min()
    assert te["d"].nunique() == 28
    assert len(tr) + len(va) + len(te) == len(feats)


def test_lag_28_only_looks_backwards(feats):
    ids = feats["id"].astype(str).drop_duplicates().sample(25, random_state=0)
    sub = feats[feats["id"].astype(str).isin(ids)].copy()
    sub["id"] = sub["id"].astype(str)
    sales = sub.set_index(["id", "d"])["sales"]
    past = pd.MultiIndex.from_arrays([sub["id"], sub["d"].astype(int) - 28])
    actual = sales.reindex(past).values
    mask = ~np.isnan(actual)
    assert mask.sum() > 1000
    match = np.isclose(sub["lag_28"].values[mask], actual[mask])
    assert match.mean() > 0.99, f"lag_28 matches the past in only {match.mean():.1%}"


def test_predictions_are_sane():
    p = pd.read_pickle(ROOT / "data" / "preds_CA_1.pkl")
    assert p["pred"].notna().all()
    assert (p["pred"] >= 0).all()
    assert p["d"].nunique() == 28


def test_reorder_point_not_below_forecast():
    rec = pd.read_csv(ROOT / "reports" / "inventory_recommendations.csv", index_col=0)
    assert (rec["reorder_point"] >= rec["forecast_7d"]).all()
    assert (rec["safety_stock"] >= 0).all()