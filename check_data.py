from retail_forecast.config import load_config
from retail_forecast.data import build_dataset

df = build_dataset(load_config(), "CA_1")
print(df.shape)
print(df.dtypes)