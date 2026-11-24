import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title="Retail Forecasting: CA_1", layout="wide")

@st.cache_data
def load():
    p = pd.read_pickle("data/preds_CA_1.pkl")
    p["id"] = p["id"].astype(str)
    p["date"] = pd.Timestamp("2011-01-29") + pd.to_timedelta(
        p["d"].astype(int) - 1, unit="D")
    p["category"] = p["id"].str.split("_").str[0]
    rec = pd.read_csv("reports/inventory_recommendations.csv", index_col=0)
    return p, rec

p, rec = load()

st.title("Retail Sales Forecasting & Inventory Intelligence: stores CA_1")
st.caption("Test period: the last 28 days of the M5 data. Forecast come from"
           "a LightGBM model trained only on the earlier days.")

tab1, tab2, tab3 = st.tabs(["Store overview", "Item view", "Stock table"])

with tab1:
    err = p["sales"] - p["pred"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Item-level RMSE", f"{np.sqrt((err ** 2).mean()):.3f}")
    c2.metric("Item-level MAE", f"{err.abs().mean():.3f}")
    c3.metric("Total bias (forecast vs actual)",
              f"{(p['pred'].sum() / p['sales'].sum() - 1) * 100:+.1f}%")
    tot = p.groupby("date")[["sales", "pred"]].sum()
    tot.columns = ["actual", "forecast"]
    st.subheader("All items: actual vs forecast")
    st.line_chart(tot)
    st.subheader("Bias by category")
    cat = p.groupby("category")[["sales", "pred"]].sum()
    cat["bias_%"] = (cat["pred"] / cat["sales"] -1) * 100
    st.dataframe(cat.round(1))

with tab2:
    cats = ["All"] + sorted(p["category"].unique())
    pick_cat = st.selectbox("Category", cats)
    pool = p if pick_cat == "All" else p[p["category"] == pick_cat]
    order = pool.groupby("id")["sales"].sum().sort_values(ascending=False).index
    item = st.selectbox("Item (best sellers first)", list(order))
    d = p[p["id"] == item].sort_values("date").set_index("date")
    e = d["sales"] - d["pred"]
    c1, c2, c3 = st.columns(3)
    c1.metric("28-day actual units", f"{d['sales'].sum():.0f}")
    c2.metric("28-day forecast units", f"{d['pred'].sum():.0f}")
    c3.metric("MAE", f"{e.abs().mean():.2f}")
    st.line_chart(d[["sales", "pred"]].rename(
        columns={"sales": "actual", "pred": "forecast"}))
    if item in rec.index:
        st.write("Stock numbers (first 7-day window of the test period):")
        st.dataframe(rec.loc[[item]])

with tab3:
    st.write("Reorder recommendations (from reports/inventory_recommendations.csv)")
    st.dataframe(rec)