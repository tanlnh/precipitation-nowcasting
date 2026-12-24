# Dự báo xác suất mưa 0–3 giờ từ radar Nhà Bè

Từ sáu lần quét radar trong một giờ vừa qua, mô hình trả lời cho từng ô 1 km quanh TP.HCM: **khả năng có mưa từ 1 mm trong mỗi giờ của ba giờ tới là bao nhiêu?** Nghiên cứu cũng kiểm tra hai câu hỏi: cấu trúc thẳng đứng của mưa có giúp dự báo không, và thêm dữ liệu khí tượng quy mô lớn ERA5 có giúp không.

![Dự báo trong đợt mưa ngày 20/10/2024](figures/forecast_2024-10-20.gif)

*Đợt mưa 20/10/2024, mỗi khung cách nhau 10 phút. Hàng trên: xác suất dự báo, đường đen là vùng thực tế có mưa từ 1 mm. Hàng dưới: mưa quan trắc.*

## Kết quả chính

Mô hình chính học trên 05–08/2024, được chọn theo điểm validation 09/2024, rồi chấm trên các tháng sau đó.

| | Giờ 1 | Giờ 2 | Giờ 3 |
|---|---|---|---|
| **Mùa mưa 10–11/2024:** BSS, mưa từ 1 mm | **0,529** | **0,298** | **0,194** |
| Ngoại suy chuyển động, cùng chỉ số | 0,201 | −0,251 | −0,482 |
| **Mùa khô 12/2024–03/2025:** kỹ năng so với dự báo không mưa | **0,547** | **0,340** | **0,217** |

*BSS (Brier skill score, điểm số kỹ năng Brier) là phần sai số giảm được so với trung bình khí hậu: 0 là ngang, 1 là hoàn hảo. Ví dụ 0,53 nghĩa là sai số xác suất giảm 53 %.*

1. **Chỉ dùng radar đã có kỹ năng dự báo ở cả ba giờ**, trong cả hai mùa. (Báo cáo, mục 5.1)
2. **Cấu trúc thẳng đứng của mưa có ích.** BSS trung bình ba giờ tăng 0,021 [0,017; 0,025]. (Báo cáo, mục 5.3)
3. **Cách huấn luyện quan trọng không kém đầu vào.** Nhân đôi số bước tăng BSS 0,019 [0,015; 0,023]. Thêm bốn tháng mùa khô mà giữ nguyên số bước làm BSS giảm 0,020 [0,015; 0,025]. (Báo cáo, mục 5.2)
4. **Chưa ghi nhận lợi ích rõ ràng của ERA5** ở mùa mưa: +0,000 [−0,003; +0,003] với bốn tháng dữ liệu, +0,002 [−0,001; +0,005] với bảy tháng. (Báo cáo, mục 5.4)

Số trong ngoặc vuông là khoảng tin cậy 95 %, tính bằng cách lấy lại mẫu theo ngày.

![Kỹ năng dự báo theo từng giờ](figures/skill-by-lead-hour.png)

## Cách làm

![Sơ đồ hệ thống](figures/system-overview.png)

Đầu vào gồm mưa tầng thấp và năm đặc trưng cột (độ phản hồi cực đại, độ phản hồi ở 6,5 km và 8 km, độ cao đỉnh phản hồi, lượng nước lỏng tích phân). Một U-Net khoảng 719 nghìn tham số xuất lượng mưa và hai xác suất, từ 1 mm và từ 5 mm, cho mỗi giờ. Dự báo cuối là trung bình của hai mạng khởi tạo khác nhau. ERA5, khi dùng, được đưa vào ở tầng giữa của mạng.

## Nội dung kho

| Thư mục | Có gì |
|---|---|
| [`report/`](report/report-final-LeNhatTan-Fusion-10.pdf) | Báo cáo đầy đủ (PDF, 44 trang) |
| [`results/`](results/) | Bảng số liệu CSV và mô tả từng cột |
| [`video/`](video/) | Dự báo chạy theo thời gian trong ba đợt mưa |
| [`src/fusion/`](src/fusion/) | Mã nguồn: xử lý radar, mô hình, huấn luyện, chấm điểm |
| [`patches/`](patches/) | Bản vá để nhánh ERA5 dùng được ClimaX |

Cơ sở lý thuyết, thiết kế thí nghiệm và tài liệu tham khảo nằm trong [báo cáo](report/report-final-LeNhatTan-Fusion-10.pdf). Cách chạy mã: [hướng dẫn mã nguồn](src/fusion/README.md).

## Giới hạn

- Một radar, 16 tháng dữ liệu. Test mùa mưa chỉ có hai tháng cuối mùa năm 2024.
- Nhãn là mưa ước lượng từ radar, chưa đối chiếu với trạm đo mưa.
- Hai seed cho mỗi phiên bản: còn ít để ước lượng dao động do huấn luyện.
- Chưa so với phương pháp ngoại suy dạng xác suất.
- ERA5 là dữ liệu hồi cứu, không có sẵn theo thời gian thực. Đây là nghiên cứu, chưa phải hệ thống cảnh báo.

## Dữ liệu

Dữ liệu radar dùng nội bộ. ERA5 tải được từ [Copernicus CDS](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) hoặc [ARCO-ERA5](https://github.com/google-research/arco-era5). Trọng số mô hình không nằm trong kho.

---

Lê Nhật Tân. Giảng viên hướng dẫn: GS.TS Phan Thành An, PGS.TS Lê Hồng Trang. Trường Đại học Bách khoa, ĐHQG-HCM.
