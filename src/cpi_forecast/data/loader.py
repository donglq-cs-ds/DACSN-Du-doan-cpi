"""Đọc dữ liệu CPI thô (tháng trước = 100) thành bảng dạng dài: nam, thang, cpi_mom, nguon."""
from pathlib import Path

import pandas as pd

DATE_FMT = "%m-%Y"  # định dạng ngày thống nhất toàn dự án: mm-yyyy


def _read_wide_xlsx(path: Path) -> pd.DataFrame:
    """Bảng Excel dạng rộng (hàng = 'Tháng k', cột = năm) -> dạng dài."""
    raw = pd.read_excel(path, header=None)
    # Hàng tiêu đề là hàng đầu tiên chứa các số năm (ở cột 1 trở đi).
    header_row = pd.to_numeric(raw.iloc[:, 1], errors="coerce").first_valid_index()
    wide = raw.iloc[header_row + 1:].set_axis(raw.iloc[header_row], axis=1)
    wide = wide.set_index(wide.columns[0])
    wide.columns = pd.to_numeric(wide.columns).astype(int)

    long = wide.stack().rename("cpi_mom").reset_index()
    long.columns = ["thang", "nam", "cpi_mom"]
    long["thang"] = long["thang"].astype(str).str.extract(r"(\d+)", expand=False)
    return long.assign(nguon=path.name)[["nam", "thang", "cpi_mom", "nguon"]]


def _read_supplement_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    return df.rename(columns={"cpi_so_voi_thang_truoc": "cpi_mom"}).assign(nguon=path.name)[
        ["nam", "thang", "cpi_mom", "nguon"]
    ]


def load_raw(path: str) -> pd.DataFrame:
    """Đọc một file dữ liệu gốc (xlsx dạng rộng hoặc csv bổ sung); chưa làm sạch."""
    path = Path(path)
    readers = {".xlsx": _read_wide_xlsx, ".csv": _read_supplement_csv}
    if path.suffix.lower() not in readers:
        raise ValueError(f"Định dạng không hỗ trợ: {path.suffix}")
    return readers[path.suffix.lower()](path)


def load_processed(path: str) -> pd.DataFrame:
    """Đọc lại file đã làm sạch; cột date (mm-yyyy) thành chỉ mục thời gian."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format=DATE_FMT)
    return df.set_index("date")
