"""Trung bình trượt: dự báo bằng trung bình `window` quan sát gần nhất."""
import numpy as np

from .base import Forecaster


class MovingAverageForecaster(Forecaster):
    def __init__(self, window: int = 12):
        self.window = window

    def fit(self, y: np.ndarray) -> "MovingAverageForecaster":
        self.mean_ = self._check(y)[-self.window:].mean()  # ít hơn window quan sát thì dùng tất cả
        return self

    def predict(self, h: int) -> np.ndarray:
        return np.full(h, self.mean_)
