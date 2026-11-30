import numpy as np

def rmse(y, p) -> float:
    """Root mean squared error."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.sqrt(np.mean((y - p) ** 2)))

def mae(y, p) -> float:
    """Mean absolute error."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.mean(np.abs(y - p)))

def coverage(actual, stock) -> float:
    """Share of cases where actual demand is at most the stock held."""
    actual, stock = np.asarray(actual, dtype=float), np.asarray(stock, dtype=float)
    return float(np.mean(actual <= stock))