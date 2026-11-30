"""Kiểm thử MAE/MAPE trên ví dụ nhỏ tính tay."""
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from cpi_forecast.evaluation.metrics import mae, mape


def test_mae_by_hand():
    assert mae([100, 200], [110, 190]) == 10  # (10 + 10) / 2


def test_mae_is_symmetric_and_zero_when_perfect():
    assert mae([1, 2, 3], [1, 2, 3]) == 0
    assert mae([1, 5], [3, 2]) == mae([3, 2], [1, 5])


def test_mape_by_hand():
    assert mape([100, 200], [110, 190]) == pytest.approx(7.5)  # (10% + 5%) / 2


def test_mape_with_offset_for_mom_pct():
    # mom_pct 1.0 và 2.0, dự báo 1.5 và 2.5 -> tính trên cpi_mom 101, 102
    expected = (0.5 / 101 + 0.5 / 102) / 2 * 100
    assert mape([1.0, 2.0], [1.5, 2.5], offset=100) == pytest.approx(expected)


def test_mape_rejects_zero_actual():
    with pytest.raises(ValueError):
        mape([0, 1], [1, 1])
    assert mape([0, 1], [1, 1], offset=100) == pytest.approx(0.5)  # offset tránh được chia 0


@pytest.mark.parametrize("func", [mae, mape])
def test_rejects_shape_mismatch_and_empty(func):
    with pytest.raises(ValueError):
        func([1, 2], [1])
    with pytest.raises(ValueError):
        func([], [])
