import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from features import time_split

res = pd.read_csv("reports/store_results.csv")

df = pd.read_pickle("data/features_CA_1.pkl")
_, _, test = time_split(df)
p = pd.read_pickle("data/preds_CA_1.pkl")
y = test["sales"].astype(float).values
rows = []
for name, pred in [("naive (28 days ago)", test["lag_28"].values),
                   ("28-day average", test["rmean_28"].values),
                   ("LightGBM", p["pred"].values)]:
    rows.append(("CA_1", name, float(np.sqrt(np.mean((y - pred) ** 2))),
                 float(np.mean(np.abs(y - pred)))))
res = pd.concat([pd.DataFrame(rows, columns=res.columns), res]).reset_index(drop=True)

rmse = res.pivot(index="store", columns="model", values="RMSE")
mae = res.pivot(index="store", columns="model", values="MAE")
gain = ((1 - rmse["LightGBM"] / rmse["28-day average"]) * 100).round(1)

def md(df, name):
    cols = [name] + list(df.columns)
    out = ["| " + " | ".join(cols) + " | ", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        out.append("| " + " | ".join([str(idx)] + [f"{v:.4f}" for v in row]) + " |")
    return "\n".join(out)

text = ("## TEST RMSE BY STORE\n" + md(rmse, "store") + "\n\n## TEST MAE BY STORE\n"
        + md(mae, "store") + "\n\n## LightGBM RMSE gain vs 28-day average (%)\n"
        + gain.to_string())
print(text)
open("reports/store_comparison.md", "w", encoding="utf-8").write(text)

rmse.plot(kind="bar", figsize=(9, 4.5), title="Test RMSE by store and model")
plt.ylabel("RMSE")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/12_store_comparison.png", dpi=130)