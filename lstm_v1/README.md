# BKTraffic LSTM V1

V1 dự báo 12 bước, mỗi bước 5 phút, cho agent quản lý một node. Thư mục này có mã nguồn, Dockerfile và Compose riêng cho Edge Agent và FL Server. V2 GCN + LSTM được build từ [`gcn_lstm_v2/edge_agent`](../gcn_lstm_v2/edge_agent) và [`gcn_lstm_v2/fl_server`](../gcn_lstm_v2/fl_server).

| Thành phần | Build context V1 | Tag V1 | Tag V2 |
| --- | --- | --- | --- |
| Edge | `lstm_v1/edge_agent` | `ghcr.io/bktrafficorg/bktraffic-agent:v1` | `ghcr.io/bktrafficorg/bktraffic-agent:v2` |
| FL Server | `lstm_v1/fl_server` | `ghcr.io/bktrafficorg/bktraffic-server:v1` | `ghcr.io/bktrafficorg/bktraffic-server:v2` |

GitHub Actions đóng gói theo các nhánh `releases/*`. Ví dụ, `releases/v1.2.0` phát hành tag `v1-v1.2.0` và `v2-v1.2.0`. Tag `latest` trỏ đến V2 để các cấu hình đã triển khai tiếp tục dùng đúng kiến trúc.

Chọn `lstm-v1` khi tạo agent trên bkservice. Với chế độ Public, đăng ký FL Server riêng cho V1. Image FL V1 công bố schema `lstm-v1` và tạo checkpoint trong `/app/checkpoints/lstm-v1-speed-zscore/`. Edge Agent lưu checkpoint riêng trong SQLite. Xem [cấu hình Edge](./edge_agent/README.md).

Khi tạo registry mới, FL Server nạp [checkpoint đóng gói sẵn](./fl_server/assets/initial_model.pt) làm Round 0. Seed gồm trọng số FedProx từ 7 node trong `InitModel/speed.csv` và bộ chuẩn hóa tốc độ đã tính trên tập huấn luyện. Khi khởi động với registry đã có, server khôi phục vòng đã lưu.

Đặt `FL_INITIAL_WEIGHTS_PATH` thành đường dẫn đến một checkpoint V1 để dùng seed khác. Đặt biến này thành chuỗi rỗng để khởi tạo mô hình chưa huấn luyện với `FL_SCALER_MEAN_KMH` và `FL_SCALER_STD_KMH` (mặc định 50 và 20). Các vòng sau dùng scaler của checkpoint Round 0.
