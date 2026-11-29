"""Làm sạch và chuẩn hóa chuỗi CPI (đầu vào là bảng dài từ loader.load_raw)."""
import numpy as np
import pandas as pd

from .loader import DATE_FMT, load_raw


def standardize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Ghép (nam, thang) thành cột date = ngày đầu tháng; bỏ dòng sai định dạng."""
    out = df.copy()
    out["nam"] = pd.to_numeric(out["nam"], errors="coerce")
    out["thang"] = pd.to_numeric(out["thang"], errors="coerce")
    valid = out["nam"].notna() & out["thang"].between(1, 12)
    out = out[valid].astype({"nam": int, "thang": int})
    out["date"] = pd.to_datetime({"year": out["nam"], "month": out["thang"], "day": 1})
    return out.drop(columns=["nam", "thang"]).sort_values("date", ignore_index=True)


def handle_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Ép số (chấp nhận dấu phẩy thập phân), bỏ dòng thiếu, giữ bản mới nhất khi trùng tháng.

    Số liệu bổ sung (file đến sau) ghi đè số liệu cũ vì được cập nhật gần hơn.
    Chuỗi phải liên tục theo tháng; nếu hở sẽ báo lỗi thay vì tự nội suy.
    """
    out = df.copy()
    out["cpi_mom"] = pd.to_numeric(out["cpi_mom"].astype(str).str.replace(",", "."), errors="coerce")
    out = out.dropna(subset=["cpi_mom"]).drop_duplicates("date", keep="last")
    out = out.sort_values("date", ignore_index=True)

    expected = pd.date_range(out["date"].min(), out["date"].max(), freq="MS")
    missing = expected.difference(out["date"])
    if len(missing):
        raise ValueError(f"Thiếu tháng: {[d.strftime(DATE_FMT) for d in missing]}")
    return out


def rebase_to_common_base(df: pd.DataFrame, base_period: str = "12-2005") -> pd.DataFrame:
    """Nhân dồn tỷ lệ so với tháng trước thành chỉ số mức, kỳ gốc base_period (mm-yyyy) = 100."""
    out = df.copy()
    base = pd.to_datetime(base_period, format=DATE_FMT)
    chained = 100 * np.cumprod(out["cpi_mom"].to_numpy() / 100)  # gốc = tháng ngay trước chuỗi

    first = out["date"].iloc[0]
    if base == first - pd.DateOffset(months=1):
        out["cpi_level"] = chained
    elif base in set(out["date"]):
        out["cpi_level"] = chained / chained[out["date"].eq(base).to_numpy()][0] * 100
    else:
        raise ValueError(f"Kỳ gốc {base_period} nằm ngoài chuỗi")
    return out


def build_clean_dataset(paths: list[str], base_period: str = "12-2005") -> pd.DataFrame:
    """Toàn bộ quy trình: đọc -> gộp -> chuẩn hóa ngày -> thiếu/trùng -> năm gốc."""
    raw = pd.concat([load_raw(p) for p in paths], ignore_index=True)
    df = handle_missing_and_duplicates(standardize_dates(raw))
    df = rebase_to_common_base(df, base_period)
    df["mom_pct"] = df["cpi_mom"] - 100  # tỷ lệ thay đổi so với tháng trước (%)
    return df[["date", "cpi_mom", "mom_pct", "cpi_level", "nguon"]]


def save_clean(df: pd.DataFrame, path: str) -> None:
    """Ghi file đã làm sạch; date theo định dạng mm-yyyy."""
    df.assign(date=df["date"].dt.strftime(DATE_FMT)).round({"cpi_level": 4, "mom_pct": 2}).to_csv(
        path, index=False
    )
