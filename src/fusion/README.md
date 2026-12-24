# Mã nguồn

Mỗi bước là một module, chạy bằng `python -m src.fusion.<module>` từ gốc kho.

```mermaid
flowchart LR
  S[File Sigmet thô] --> INV[inventory: chỉ mục]
  INV --> RAD[radar: QPE và đặc trưng cột]
  RAD --> CA[cache: mảng theo tháng]
  E[ERA5 theo giờ] --> ER[era5: nhánh ERA5]
  ER --> EF[era5feat: kênh môi trường]
  CA --> M[months: huấn luyện, chấm điểm, bootstrap]
  EF --> M
  MO[model, fusion20, train, evaluate] --> M
```

| Module | Việc làm |
|---|---|
| [`contract.py`](contract.py) | Hình học ba lưới (1 km, nút thắt 32 km, ERA5 0,25°), miền đánh giá, ma trận chiếu |
| [`inventory.py`](inventory.py) | Tìm file radar, đọc header, dựng chỉ mục |
| [`radar.py`](radar.py) | Đọc volume, đưa về lưới, trạng thái ô, quan hệ Z–R, năm đặc trưng cột |
| [`cache.py`](cache.py) | Mỗi tháng một bộ mảng zarr, bảng thời điểm phát và nhãn |
| [`model.py`](model.py) | U-Net, đầu ra xác suất, hàm mất mát |
| [`fusion20.py`](fusion20.py) | Khung chung 14 kênh môi trường cho nhóm bảy tháng |
| [`era5.py`](era5.py) | Nhánh ERA5: kiến trúc, suy luận, chấm WMSE |
| [`era5feat.py`](era5feat.py) | Trường ERA5 đúng khung giờ, trung bình khí hậu ERA5 |
| [`evaluate.py`](evaluate.py) | Các chỉ số, trung bình khí hậu, ngoại suy chuyển động |
| [`months.py`](months.py) | Huấn luyện theo tháng, chấm nhiều mô hình, bootstrap khối ngày |

## Tên phiên bản trong mã

| Trong mã | Trong báo cáo |
|---|---|
| `N-low` | Radar tầng thấp 4 tháng |
| `N-col` | Radar cột 4 tháng |
| **`N-col-long`** | **Radar cột 4 tháng (dài), mô hình chính** |
| `N-col+dry-long` | Radar cột 8 tháng |
| `N-col+H` | Radar cột 4 tháng + ERA5 |
| `N-col+Hmean` | Radar cột 4 tháng + ERA5 trung bình giờ |
| `F-col` | Radar cột 7 tháng |
| `F-col+D` | Radar cột 7 tháng + lịch |
| `F-col+D+C` | Radar cột 7 tháng + lịch + khí hậu ERA5 |
| `F-col+H3` | Radar cột 7 tháng + ERA5 một thời điểm |
| `F-col+H3L` | Radar cột 7 tháng + ERA5 ba thời điểm |

## Cần có trước khi chạy

Python 3.10 và các gói trong [`requirements.txt`](../../requirements.txt). Dữ liệu radar và trọng số không nằm trong kho. Thư mục mong đợi:

```text
data/raw/nrd/<năm>/<tháng>/<ngày>/NHB…RAW…      volume Sigmet của radar
data/raw/era5/<năm>/era5_YYYYMM.nc              ERA5 mặt đất, đã gộp
data/raw/era5/temp/era5_static.nc               mặt nạ đất–biển
data/raw/era5/arco_pl/era5_arco_pl_YYYYMM.nc    q, t, u, v ở 700, 850, 925 hPa
data/raw/era5/arco_w/era5_arco_w_YYYYMM.nc      vận tốc thẳng đứng
models/checkpoints/era5/*.pt                    checkpoint của nhánh ERA5
external/ClimaX/                                mã nguồn ClimaX, đã áp patches/climax.patch
```

Đổi vị trí bằng ba biến môi trường `FUSION_ROOT`, `FUSION_ARTIFACTS`, `FUSION_WORK` (xem [`paths.py`](paths.py)).

```bash
git clone https://github.com/microsoft/ClimaX external/ClimaX
cd external/ClimaX
git checkout 6d5d354ffb4b91bb684f430b98e8f6f8af7c7f7c
git apply ../../patches/climax.patch
```

## Chạy mô hình chính

```bash
# 1. Chỉ mục và cache, mỗi tháng một lần
python -m src.fusion.inventory --months 202405-202411
python -m src.fusion.cache --year 2024 --month 5 --days 1 31 --tag 202405

# 2. Trung bình khí hậu từ 05–08/2024
python -m src.fusion.months clim

# 3. Huấn luyện hai seed
python -m src.fusion.months fit --arm N-col-long --seed 17
python -m src.fusion.months fit --arm N-col-long --seed 29

# 4. Chấm một tháng
python -m src.fusion.months eval --month 202410 --models N-col-long --tag test
```

Trên GPU laptop RTX 4060 8 GB, huấn luyện 14 400 bước mất khoảng một giờ cho mỗi seed. Dự báo một thời điểm mất khoảng 0,1 giây.

## Phần chưa có trong kho

- **Mã huấn luyện nhánh ERA5.** `era5.py` có đủ kiến trúc và bước suy luận, nhưng các script huấn luyện còn gắn với môi trường chạy riêng nên chưa đưa vào. Cấu hình huấn luyện nằm ở mục 4.3 và phụ lục A.3 của báo cáo.
- **Trọng số** của các mô hình.
