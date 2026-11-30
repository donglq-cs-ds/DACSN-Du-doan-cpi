"""Hồi quy xu hướng, ước lượng OLS bằng phương trình chuẩn (X'X)b = X'y."""
import numpy as np

from .base import Forecaster


class TrendOLSForecaster(Forecaster):
    """y_t = b0 + b1 * t trên `window` quan sát gần nhất (window=None: dùng toàn bộ)."""

    def __init__(self, window: int | None = None):
        self.window = window

    def fit(self, y: np.ndarray) -> "TrendOLSForecaster":
        y = self._check(y, 2)[-self.window:] if self.window else self._check(y, 2)
        self.n_ = len(y)
        X = np.column_stack([np.ones(self.n_), np.arange(self.n_)])
        self.coef_ = np.linalg.solve(X.T @ X, X.T @ y)
        return self

    def predict(self, h: int) -> np.ndarray:
        t = np.arange(self.n_, self.n_ + h)
        return self.coef_[0] + self.coef_[1] * t
