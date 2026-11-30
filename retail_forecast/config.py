from dataclasses import dataclass, field
from pathlib import Path

import yaml

@dataclass
class Config:
    """All settings of a run, loaded from config.yaml."""

    data_dir: Path
    reports_dir: Path
    stores: list[str]
    horizon: int
    train_end: int
    valid_end: int
    lags: list[int]
    rolling_windows: list[int]
    lead_time: int
    service_level: float
    lgbm: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1")
        if self.train_end >= self.valid_end:
            raise ValueError("train_end must be smaller than valid_end")
        if not 0 < self.service_level < 1:
            raise ValueError("service_level must be between 0 and 1")
        self.data_dir = Path(self.data_dir)
        self.reports_dir = Path(self.reports_dir)

def load_config(path: str | Path = "config.yaml") -> Config:
    """Read a YAML file into a Config."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config(**raw)