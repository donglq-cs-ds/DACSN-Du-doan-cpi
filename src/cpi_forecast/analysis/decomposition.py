"""Bóc tách chuỗi thời gian thành xu hướng, mùa vụ và phần dư (chỉ dùng numpy).

Giả định: quan sát đầu tiên là tháng đầu của chu kỳ (01), chuỗi không thiếu tháng.
Đây là phép bóc tách MÔ TẢ: trung bình trượt căn giữa dùng cả dữ liệu tương lai
nên không được dùng để dự báo hay để chuẩn bị dữ liệu huấn luyện.
"""
from typing import NamedTuple

import numpy as np

MODELS = ("additive", "multiplicative")


class Decomposition(NamedTuple):
    trend: np.ndarray
    seasonal: np.ndarray
    resid: np.ndarray


def moving_average_trend(y: np.ndarray, window: int = 12) -> np.ndarray:
    """Xu hướng bằng trung bình trượt căn giữa; window chẵn dùng 2×window-MA.

    2×12-MA có trọng số 1/24 ở hai đầu và 1/12 ở 11 điểm giữa. Mỗi đầu mất window/2 điểm (NaN).
    """
    y = np.asarray(y, dtype=float)
    w = np.ones(window) if window % 2 else np.r_[0.5, np.ones(window - 1), 0.5]
    core = np.convolve(y, w / w.sum(), mode="valid")
    pad = (len(y) - len(core)) // 2
    return np.r_[np.full(pad, np.nan), core, np.full(pad, np.nan)]


def seasonal_component(y: np.ndarray, period: int = 12, model: str = "additive",
                       trend: np.ndarray | None = None) -> np.ndarray:
    """Thành phần mùa vụ: trung bình theo vị trí trong chu kỳ của chuỗi đã bỏ xu hướng.

    Cộng: chỉ số mùa vụ có tổng 0. Nhân: chỉ số mùa vụ có trung bình 1.
    """
    if model not in MODELS:
        raise ValueError(f"model phải là một trong {MODELS}")
    y = np.asarray(y, dtype=float)
    trend = moving_average_trend(y, period) if trend is None else trend
    detrended = y - trend if model == "additive" else y / trend
    index = np.array([np.nanmean(detrended[k::period]) for k in range(period)])
    index = index - index.mean() if model == "additive" else index / index.mean()
    return np.resize(index, len(y))


def decompose(y: np.ndarray, period: int = 12, model: str = "additive") -> Decomposition:
    """Bóc tách y = T + S + R (cộng) hoặc y = T × S × R (nhân)."""
    y = np.asarray(y, dtype=float)
    trend = moving_average_trend(y, period)
    seasonal = seasonal_component(y, period, model, trend)
    resid = y - trend - seasonal if model == "additive" else y / (trend * seasonal)
    return Decomposition(trend, seasonal, resid)


def strength(part: np.ndarray, resid: np.ndarray) -> float:
    """Độ mạnh của một thành phần: max(0, 1 - Var(R) / Var(part + R)), trong khoảng [0, 1].

    Với mô hình nhân, truyền logarit của thành phần và phần dư.
    """
    ok = ~np.isnan(resid) & ~np.isnan(part)
    return float(max(0.0, 1 - np.var(resid[ok]) / np.var((part + resid)[ok])))
