import numpy as np
from scipy.stats import norm

def safety_stock(sigma, lead_time: int, service_level: float):
    """Normal-approximation safety stock: z * sigma * sqrt(lead_time).
    Works on a number or a pandas Series of daily forecast-error SDs.
    """
    return norm.ppf(service_level) * sigma * np.sqrt(lead_time)

def reorder_point(forecast, sigma, lead_time: int, service_level: float):
    """Forecast demand over the lead time plust safety stock."""
    return forecast + safety_stock(sigma, lead_time, service_level)