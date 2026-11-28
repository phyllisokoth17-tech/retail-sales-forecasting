import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = pd.read_pickle("data/preds_CA_1.pkl")
p["id"] = p["id"].astype(str)
p["item_id"] = p["item_id"].astype(str)
p["err"] = p["sales"].astype(float) - p["pred"]
p["abs_err"] = p["err"].abs()
p["sq_err"] = p["err"] ** 2
p["h"] = p["d"].astype(int) - int(p["d"].min())
p["cat"] = p["item_id"].str.split("_").str[0]
p["dept"] = p["item_id"].str.rsplit("_", n=1).str[0]
tot = p.groupby("id")["sales"].transform("sum")
p["band"] = pd.qcut(tot.rank(method="first"), 4,
                    labels=["1 low", "2 mid-low", "3 mid-high", "4 high"])
p["zero_day"] = np.where(p["sales"] == 0, "zero sales", "sales > 0")

def summ(df, key):
    g = df.groupby(key, observed=True)
    out = pd.DataFrame({
        "rows": g.size(),
        "MAE": g["abs_err"].mean(),
        "RMSE": np.sqrt(g["sq_err"].mean()),
        "actual": g["sales"].sum(),
        "forecast": g["pred"].sum(),
    })
    out["bias_%"] = (out["forecast"] / out["actual"] -1) * 100
    return out.round(3)

lines = []
for title, key in [("BY FORECAST DAY (1 = first test day)", "h"),
                   ("BY CATEGORY", "cat"), ("BY DEPARTMENT", "dept"),
                   ("BY ITEM VOLUME QUARTILE", "band"),
                   ("ZERO-SALES DAYS vs OTHER DAYS", "zero_day")]:
    lines += [f"## {title}", summ(p, key).to_string(), ""]

worst = p.groupby("id")["abs_err"].sum().nlargest(10).round(1)
lines += ["## 10 ITEMS WITH THE LARGEST TOTAL ABSOLUTE ERROR", worst.to_string()]

text = "\n".join(lines)
print(text)
open("reports/error_breakdown.txt", "w", encoding="utf-8").write(text)

by_h = summ(p, "h")["MAE"]
by_h.plot(figsize=(9, 4), marker="o", title="MAE by forecast day (CA_1 test period)")
plt.xlabel("forecast day")
plt.ylabel("MAE")
plt.tight_layout()
plt.savefig("reports/11_mae_by_horizon.png", dpi=130)