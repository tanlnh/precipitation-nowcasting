# Số liệu kết quả

Mọi file là CSV, mã hóa UTF-8, dấu thập phân là dấu chấm. Giờ là UTC.

| File | Mỗi dòng là |
|---|---|
| [`scores_overall.csv`](scores_overall.csv) | một chỉ số của một mô hình trên cả một tập |
| [`scores_monthly.csv`](scores_monthly.csv) | như trên, tách theo tháng |
| [`paired_differences.csv`](paired_differences.csv) | chênh lệch giữa hai mô hình và khoảng tin cậy 95 % |
| [`reliability.csv`](reliability.csv) | một khoảng xác suất trong biểu đồ độ tin cậy |
| [`case_studies.csv`](case_studies.csv) | điểm của ba thời điểm ví dụ |
| [`era5_branch_scores.csv`](era5_branch_scores.csv) | điểm của nhánh ERA5 trên nhãn ERA5 |
| [`model_configs.csv`](model_configs.csv) | cấu hình của một phiên bản, kèm tên trong mã |
| [`training_history.csv`](training_history.csv) | mất mát trung bình của 400 bước huấn luyện |
| [`radar_inventory.csv`](radar_inventory.csv) | số volume radar của một tháng |

## Các cột hay gặp

| Cột | Nghĩa |
|---|---|
| `nhom` | nhóm thí nghiệm: "Đặc trưng cột", "Bốn và tám tháng", "Bảy tháng". Một mô hình có thể có mặt ở nhiều nhóm |
| `tap` | tập dữ liệu được chấm |
| `mo_hinh`, `mo_hinh_a`, `mo_hinh_b` | tên phiên bản |
| `thanh_vien` | `trung bình tổ hợp` = trung bình hai seed; `seed 17`, `seed 29`; `tham chiếu` = dự báo không học |
| `cua_so` | giờ 1, 2, 3 sau thời điểm phát, hoặc trung bình của các giờ |
| `chi_so` | tên chỉ số, định nghĩa ở mục 4.7 của báo cáo |
| `chenh_lech_a_tru_b` | điểm của A trừ điểm của B |
| `ktc95_duoi`, `ktc95_tren` | hai đầu khoảng tin cậy 95 % |
| `khoi_ngay`, `so_khoi` | độ dài khối bootstrap (ngày) và số khối |

## Ví dụ

```python
import pandas as pd

d = pd.read_csv("results/scores_overall.csv")
q = d[
    (d.nhom == "Bốn và tám tháng")
    & (d.tap == "Test mùa mưa 10–11/2024")
    & (d.thanh_vien == "trung bình tổ hợp")
    & (d.chi_so == "BSS 1 mm")
]
print(q.pivot(index="mo_hinh", columns="cua_so", values="gia_tri").round(3))
```

**Lưu ý.** Khi cùng một mô hình có ở hai nhóm, điểm có thể lệch nhau dưới 0,0001, do hai lần chạy trên GPU không trùng từng bit.
