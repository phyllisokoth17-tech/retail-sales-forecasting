import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from pathlib import Path

out = Path("reports")
out.mkdir(exist_ok=True)
p = pd.read_pickle("data/preds_CA_1.pkl")
p["item_id"] = p["item_id"].astype(str)

def save(name):
    plt.tight_layout()
    plt.savefig(out / name, dpi=130)
    plt.close()

# 1. Total actual vs predicted over the 28 test days
tot = p.groupby("d")[["sales", "pred"]].sum()
ax = tot.plot(figsize=(10, 4), marker="o",
              title="CA_1: actual vs forecast, last 28 days (all items)")
ax.set_xlabel("day number")
ax.set_ylabel("units")
save("07_actual_vs_forecast.png")

# 2. Four best-selling items
top = p.groupby("item_id")["sales"].sum().nlargest(4).index
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for ax, item in zip(axes.flat, top):
    s = p[p["item_id"] == item].groupby("d")[["sales", "pred"]].sum()
    s.plot(ax=ax, title=item, legend=False)
axes[0, 0].legend(["actual", "forecast"])
save("08_top_items.png")

# 3. Forecast bias by category
p["cat"] = p["item_id"].str.split("_").str[0]
bias = p.groupby("cat")[["sales", "pred"]].sum()
bias["bias_%"] = (bias["pred"] / bias["sales"] - 1) * 100
print("Forecast bias by category (% over/under):")
print(bias["bias_%"].round(1))
bias["bias_%"].plot(kind="bar", figsize=(6, 4),
                    title="Forecast bias by category (%)")
save("09_bias_by_category.png")

# 4. Feature importance
model = lgb.Booster(model_file="data/lgbm_CA_1.txt")
imp = pd.Series(model.feature_importance("gain"),
                index=model.feature_name())
(imp / imp.sum()).nlargest(12).sort_values().plot(
    kind="barh", figsize=(8, 5), title="Top features (share of gain)")
save("10_feature_importance.png")

print("\nSaved charts 07-10 in reports/")