"""Seasonal Naive: lặp lại giá trị cùng kỳ năm trước."""
import numpy as np

from .base import Forecaster


class SeasonalNaiveForecaster(Forecaster):
    def __init__(self, period: int = 12):
        self.period = period

    def fit(self, y: np.ndarray) -> "SeasonalNaiveForecaster":
        self.cycle_ = self._check(y, self.period)[-self.period:]
        return self

    def predict(self, h: int) -> np.ndarray:
        return np.resize(self.cycle_, h)  # lặp tuần hoàn chu kỳ cuối
