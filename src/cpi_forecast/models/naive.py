"""Naive: dự báo bằng giá trị quan sát cuối cùng."""
import numpy as np

from .base import Forecaster


class NaiveForecaster(Forecaster):
    def fit(self, y: np.ndarray) -> "NaiveForecaster":
        self.last_ = self._check(y)[-1]
        return self

    def predict(self, h: int) -> np.ndarray:
        return np.full(h, self.last_)
