"""Online prediction using NumPy."""

from ._kalman import KalmanFilter
from ._linear import OnlineRegression, SpectralFiltering
from ._preconditioned import Preconditioned

__all__ = ["KalmanFilter", "OnlineRegression", "Preconditioned", "SpectralFiltering"]
