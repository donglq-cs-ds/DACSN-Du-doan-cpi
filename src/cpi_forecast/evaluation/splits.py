"""Chia dữ liệu theo thứ tự thời gian (không xáo trộn)."""
import numpy as np
import pandas as pd

# 250 tháng -> train 180 (01-2006..12-2020) | valid 36 (2021..2023) | test 34 (01-2024..10-2026)
VALID_SIZE, TEST_SIZE = 36, 34


def time_train_test_split(y: np.ndarray, test_size: int):
    """Chia train/test, đảm bảo test luôn nằm SAU train."""
    y = np.asarray(y)
    if not 0 < test_size < len(y):
        raise ValueError("test_size phải nằm trong (0, len(y))")
    return y[:-test_size], y[-test_size:]


def time_train_valid_test_split(y: np.ndarray, valid_size: int, test_size: int):
    """Chia train | valid | test liên tiếp: valid sau train, test sau valid."""
    y = np.asarray(y)
    if valid_size <= 0 or test_size <= 0 or valid_size + test_size >= len(y):
        raise ValueError("valid_size, test_size phải dương và để lại tập train không rỗng")
    train_end = len(y) - valid_size - test_size
    return y[:train_end], y[train_end:train_end + valid_size], y[train_end + valid_size:]


def split_frame(df: pd.DataFrame, valid_size: int = VALID_SIZE,
                test_size: int = TEST_SIZE) -> dict[str, pd.DataFrame]:
    """Chia DataFrame theo thời gian thành {'train', 'valid', 'test'}, giữ nguyên chỉ mục ngày."""
    if not df.index.is_monotonic_increasing:
        raise ValueError("df phải được sắp xếp tăng dần theo thời gian")
    train, valid, test = time_train_valid_test_split(np.arange(len(df)), valid_size, test_size)
    return {"train": df.iloc[train], "valid": df.iloc[valid], "test": df.iloc[test]}
