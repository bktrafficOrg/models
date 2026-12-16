# BKTraffic LSTM V1

V1 dự báo 12 bước, mỗi bước 5 phút, cho agent quản lý một node. Thư mục này có mã nguồn, Dockerfile và Compose riêng cho Edge Agent và FL Server. V2 GCN + LSTM tiếp tục được build từ `edge_agent/` và `fl_server/` ở gốc repo.

| Thành phần | Build context V1 | Tag V1 | Tag V2 |
| --- | --- | --- | --- |
| Edge | `lstm_v1/edge_agent` | `ghcr.io/bktrafficorg/bktraffic-agent:v1` | `ghcr.io/bktrafficorg/bktraffic-agent:v2` |
| FL Server | `lstm_v1/fl_server` | `ghcr.io/bktrafficorg/bktraffic-server:v1` | `ghcr.io/bktrafficorg/bktraffic-server:v2` |

GitHub Actions đóng gói theo các nhánh `releases/*`. Ví dụ, `releases/v1.2.0` phát hành tag `v1-v1.2.0` và `v2-v1.2.0`. Tag `latest` trỏ đến V2 để các cấu hình đã triển khai tiếp tục dùng đúng kiến trúc.

Chọn `lstm-v1` khi tạo agent trên bkservice. Với chế độ Public, đăng ký FL Server riêng cho V1. Image FL V1 công bố schema `lstm-v1` và tạo checkpoint trong `/app/checkpoints/lstm-v1-speed-zscore/`. Edge Agent lưu checkpoint riêng trong SQLite. Xem [cấu hình Edge](./edge_agent/README.md).

FL Server lấy mean/std theo đơn vị km/h từ checkpoint seed hoặc từ `FL_SCALER_MEAN_KMH` và `FL_SCALER_STD_KMH` khi khởi tạo một registry mới. Giá trị khởi tạo là 50 và 20. Dùng thống kê tính trước từ tập huấn luyện của thí nghiệm khi cần đối chiếu kết quả khoa học. Các vòng sau giữ nguyên scaler trong checkpoint gốc.
