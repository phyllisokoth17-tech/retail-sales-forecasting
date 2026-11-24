import numpy as np
import pandas as pd

p = pd.read_pickle("data/preds_CA_1.pkl")
p["id"] = p["id"].astype(str)
rec = pd.read_csv("reports/inventory_recommendations.csv", index_col=0)
sales = pd.read_pickle("data/sales_CA_1.pkl")

def md(df, idx_name):
    cols = [idx_name] + list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        vals = [f"{v:,.2f}" if isinstance(v, (int, float, np.floating)) else str(v)
                for v in row]
        out.append("| " + " |".join([str(idx)] + vals) + " |")
    return "\n".join(out)

print("## SANITY CHECK")
assert (rec["reorder_point"] >= rec["forecast_7d"]).all(), "reorder < forecast!"
print(rec.loc[["FOODS_3_090_CA_1_evaluation"]].to_string())

print("\n## STOCK RECOMMENDATIONS (first 7-day window of the test period)")
print(md(rec.head(10), "item"))

p["category"] = p["id"].str.split("_").str[0]
cat = p.groupby("category")[["sales", "pred"]].sum()
cat["bias_%"] = (cat["pred"] / cat["sales"] -1) * 100
print("\n## FORECAST BIAS BY CATEGORY (test period)")
print(md(cat.round(1), "category"))

daily = sales.groupby("date", observed=True)["sales"].sum()
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
         "Saturday", "Sunday"]
wk = daily.groupby(daily.index.day_name()).mean().reindex(order).round(0)
print("\n## AVERAGE DAILY UNITS BY WEEKDAY")
print(md(wk.to_frame("avg_units"), "weekday"))

yr = daily.groupby(daily.index.year).mean().round(0)
print("\n## AVERAGE DAILY UNITS BY YEAR (2011 and 2016 are partial)")
print(md(yr.to_frame("avg_units"), "year"))

xmas = daily[(daily.index.month == 12) & (daily.index.day == 25)]
print("\n## UNITS ON 25 DECEMBER")
print(xmas.to_string())