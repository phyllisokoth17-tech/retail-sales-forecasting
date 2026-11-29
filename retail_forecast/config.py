from dataclasses import dataclass
from pathlib import Path

import yaml

@dataclass
class Config:
    data_dir: Path
    reports_dir: Path
    stores: list
    horizon: int
    train_end: int
    valid_end: int
    lags: list
    rolling_windows: list
    lead_time: int
    service_level: float
    lgbm: dict

def load_config(path="config.yaml"):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw["data_dir"] = Path(raw["data_dir"])
    raw["reports_dir"] = Path(raw["reports_dir"])
    return Config(**raw)