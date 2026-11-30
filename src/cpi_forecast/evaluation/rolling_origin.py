"""Đánh giá cuốn chiếu (rolling-origin, cửa sổ mở rộng) cho các tầm dự báo 1, 3, 6 tháng."""
import numpy as np
import pandas as pd

from .metrics import mae, mape

HORIZONS = (1, 3, 6)


def rolling_origin_forecasts(y: np.ndarray, model_factory, start: int, end: int | None = None,
                             horizons=HORIZONS) -> pd.DataFrame:
    """Dự báo cuốn chiếu cho các mục tiêu nằm trong y[start:end].

    Tại mốc gốc t (đã biết y[:t]): fit trên y[:t], dự báo h bước, mục tiêu là y[t+h-1].
    Chỉ dùng dữ liệu trước mốc gốc nên không rò rỉ tương lai. Trả về bảng
    origin, horizon, target (chỉ số), y_true, y_pred.
    """
    y = np.asarray(y, dtype=float)
    end = len(y) if end is None else end
    rows = []
    for t in range(start, end - min(horizons) + 1):
        pred = model_factory().fit(y[:t]).predict(max(horizons))
        rows += [(t, h, t + h - 1, y[t + h - 1], pred[h - 1]) for h in horizons if t + h <= end]
    return pd.DataFrame(rows, columns=["origin", "horizon", "target", "y_true", "y_pred"])


def rolling_origin_eval(y: np.ndarray, model_factory, start: int, end: int | None = None,
                        horizons=HORIZONS, mape_offset: float = 100.0) -> pd.DataFrame:
    """MAE, MAPE, số mốc n theo từng tầm h.

    MAPE tính trên (giá trị + mape_offset): với y là mom_pct, offset 100 đưa về cpi_mom.
    """
    fc = rolling_origin_forecasts(y, model_factory, start, end, horizons)
    rows = {
        h: {"mae": mae(g.y_true, g.y_pred),
            "mape": mape(g.y_true, g.y_pred, offset=mape_offset),
            "n": len(g)}
        for h, g in fc.groupby("horizon")
    }
    return pd.DataFrame(rows).T.astype({"n": int}).rename_axis("horizon")


def evaluate_models(y: np.ndarray, factories: dict, start: int, end: int | None = None,
                    horizons=HORIZONS, mape_offset: float = 100.0) -> pd.DataFrame:
    """So sánh nhiều mô hình trên cùng đoạn đánh giá; chỉ mục (model, horizon)."""
    return pd.concat(
        {name: rolling_origin_eval(y, f, start, end, horizons, mape_offset) for name, f in factories.items()},
        names=["model"],
    )
