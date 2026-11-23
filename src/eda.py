import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_pickle("data/sales_CA_1.pkl")
out = Path("reports")
out.mkdir(exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(out / name, dpi=120)
    plt.close()

print("Rows:", len(df), "| Items:", df["item_id"].nunique())
print("Date range:", df["date"].min().date(), "to", df["date"].max().date())

# 1. Total daily sales
daily = df.groupby("date", observed=True)["sales"].sum()
daily.plot(figsize=(12, 4), title="CA_1 total units sold per day")
save("01_daily_total.png")

# 2. Smoothed trend (28-day average)
daily.rolling(28).mean().plot(figsize=(12, 4), title="28-day average of daily sales")
save("02_trend.png")

# 3. Day-of-week and month patterns
daily.groupby(daily.index.dayofweek).mean().plot(
    kind="bar", figsize=(8, 4), title="Average sales by weekday (0 = Monday)")
save("03_weekday.png")
daily.groupby(daily.index.month).mean().plot(
    kind="bar", figsize=(8, 4), title="Avarage daily sales by month")
save("04_month.png")

# 4. Sales by category
df.groupby("cat_id", observed=True)["sales"].sum().plot(
    kind="bar", figsize=(6, 4), title="Total units by category")
save("05_category.png")

# 5. SNAP days (food-benefit days) vs normal days
snap = df.groupby("date", observed=True)["snap_CA"].first()
print("\nAverage daily sales on SNAP vs non-SNAP days:")
print(daily.groupby(snap).mean().round(1))

# 6. Intermittent demand: share of zero-sale rows, only after the item has a price
priced = df[df["sell_price"].notna()]
print("\nShare of zero-sale days whileitem was on sale:",
      round((priced["sales"] == 0).mean(), 3))
zero_share = priced.groupby("item_id", observed=True)["sales"].apply(lambda s: (s == 0).mean())
zero_share.plot(kind="hist", bins=30, figsize=(8, 4),
                title="Share of zero-sale days per item")
save("06_zero_share.png")

# 7. Missing prices (item not yet launched)
print("Rows with no price:", round(df["sell_price"].isna().mean(),3))

# 8. Top 10 items
print("\nTop 10 items by unit:")
print(df.groupby("item_id", observed=True)["sales"].sum().nlargest(10))
