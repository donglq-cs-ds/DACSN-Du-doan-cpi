"""Các thước đo sai số dự báo."""
import numpy as np


def _as_pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Ép về mảng float và kiểm tra hai mảng cùng độ dài, không rỗng."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true và y_pred khác kích thước: {y_true.shape} và {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("Không có quan sát nào để tính sai số")
    return y_true, y_pred


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sai số tuyệt đối trung bình, cùng đơn vị với dữ liệu (với mom_pct là điểm phần trăm)."""
    y_true, y_pred = _as_pair(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, offset: float = 0.0) -> float:
    """Sai số phần trăm tuyệt đối trung bình (%), tính trên (giá trị + offset).

    mom_pct gần 0 hoặc âm nên không dùng trực tiếp được; truyền offset=100 để tính trên
    cpi_mom = mom_pct + 100. Báo lỗi nếu có giá trị thực bằng 0 sau khi cộng offset.
    """
    y_true, y_pred = _as_pair(y_true, y_pred)
    y_true, y_pred = y_true + offset, y_pred + offset
    if np.any(y_true == 0):
        raise ValueError("MAPE không xác định khi giá trị thực bằng 0 (hãy dùng offset)")
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
