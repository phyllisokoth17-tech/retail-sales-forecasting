import argparse
import json
import logging

from . import __version__
from .config import Config, load_config
from .data import build_dataset
from .features import add_features, time_split
from .models import predict, score, train_lgbm

logger = logging.getLogger(__name__)

def run(cfg: Config, store: str) -> dict:
    """Build the data, train on the train split, score on the test split."""
    df = add_features(build_dataset(cfg, store), cfg)
    train, valid, test = time_split(df, cfg)
    logger.info("train %d | valid %d | test %d", len(train), len(valid), len(test))
    model = train_lgbm(train, valid, cfg)
    pred = predict(model, test)
    return {
        "store": store,
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "best_iteration": int(model.best_iteration),
        "scores": score(test, pred, cfg),
    }

def main(argv=None) -> int:
    """Command line entry point: python -m retail_forecast run --store CA_1"""
    parser = argparse.ArgumentParser(
        prog="retail_forecast",
        description="Retail demand forecasting on the M5 dataset")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="train and score one store")
    p_run.add_argument("--config", default="config.yaml")
    p_run.add_argument("--store", default=None,
                       help="store id, for example CA_1 (default: first in config)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    store = args.store or cfg.stores[0]
    result = run(cfg, store)

    cfg.reports_dir.mkdir(exist_ok=True)
    out = cfg.reports_dir / f"run_{store}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("saved %s", out)
    print(json.dumps(result["scores"], indent=2))
    return 0