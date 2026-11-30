"""Lớp cơ sở chung cho mọi mô hình dự báo."""
import numpy as np


class Forecaster:
    """Giao diện thống nhất: fit() rồi predict(h). Mô hình chỉ được nhìn thấy dữ liệu truyền vào fit()."""

    def fit(self, y: np.ndarray) -> "Forecaster":
        raise NotImplementedError

    def predict(self, h: int) -> np.ndarray:
        """Dự báo h bước tiếp theo, trả về mảng độ dài h."""
        raise NotImplementedError

    @staticmethod
    def _check(y, min_len: int = 1) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) < min_len:
            raise ValueError(f"Cần chuỗi 1 chiều có ít nhất {min_len} quan sát")
        return y
