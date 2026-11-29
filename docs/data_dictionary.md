# Từ điển dữ liệu

File: `data/processed/cpi_monthly_clean.csv` (250 dòng, 01-2006 đến 10-2026)

| Cột | Kiểu | Ý nghĩa | Ghi chú |
|---|---|---|---|
| date | chuỗi `mm-yyyy` | Tháng quan sát | Đọc lại bằng `loader.load_processed` (thành ngày đầu tháng) |
| cpi_mom | float | CPI so với tháng trước (tháng trước = 100) | Số liệu gốc; 2006–2007 chỉ có 1 chữ số thập phân |
| mom_pct | float | Tỷ lệ thay đổi so với tháng trước (%) | `cpi_mom - 100` |
| cpi_level | float | Chỉ số CPI nhân dồn | Kỳ gốc **12-2005 = 100**, dựng lại từ `cpi_mom` |
| nguon | chuỗi | File gốc của dòng dữ liệu | `CPI_2006-2025.xlsx` hoặc `cpi_2026_bo_sung.csv` |

- Nguồn: cơ quan thống kê nhà nước (NSO); bảng V11.01 cho 2006–2025, các bài công bố hàng tháng cho 2026 (link trong `data/raw/cpi_2026_bo_sung.csv`, ngày tải 19/11/2026).
- Giai đoạn: 01-2006 đến 10-2026.
- Xử lý thiếu/trùng: bỏ dòng sai định dạng hoặc thiếu giá trị; khi trùng tháng giữ bản mới nhất; chuỗi hở tháng thì báo lỗi, không nội suy. Dữ liệu hiện tại không có tháng thiếu hay trùng.
