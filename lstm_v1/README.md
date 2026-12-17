# BKTraffic LSTM V1

V1 dự báo 12 bước, mỗi bước 5 phút, cho agent quản lý một node. Thư mục này có mã nguồn, Dockerfile và Compose riêng cho Edge Agent và FL Server. V2 GCN + LSTM được build từ [`gcn_lstm_v2/edge_agent`](../gcn_lstm_v2/edge_agent) và [`gcn_lstm_v2/fl_server`](../gcn_lstm_v2/fl_server).

| Thành phần | Build context V1 | Tag V1 | Tag V2 |
| --- | --- | --- | --- |
| Edge | `lstm_v1/edge_agent` | `ghcr.io/bktrafficorg/bktraffic-agent:v1` | `ghcr.io/bktrafficorg/bktraffic-agent:v2` |
| FL Server | `lstm_v1/fl_server` | `ghcr.io/bktrafficorg/bktraffic-server:v1` | `ghcr.io/bktrafficorg/bktraffic-server:v2` |

GitHub Actions đóng gói theo các nhánh `releases/*` hoặc khi chạy thủ công. Đặt tên nhánh theo dạng `releases/<minor>.<patch>`. Ví dụ, `releases/0.0` phát hành tag `v1.0.0` và `v2.0.0`. Mỗi lượt phát hành cũng cập nhật tag `v1`, `v2` và sinh tag chứa SHA tương ứng. Tag `latest` trỏ đến V2. Lượt chạy thủ công trên ref ngoài `releases/*` vẫn phát hành các tag này, còn tag phiên bản theo nhánh chỉ được sinh khi ref có tiền tố `releases/`.

Chọn `lstm-v1` khi tạo agent trên bkservice. Với chế độ Public, đăng ký FL Server riêng cho V1. Image FL V1 công bố schema `lstm-v1` và tạo checkpoint trong `/app/checkpoints/lstm-v1-speed-zscore/`. Edge Agent lưu checkpoint riêng trong SQLite. Xem [cấu hình Edge](./edge_agent/README.md).

Khi tạo registry mới, FL Server nạp [checkpoint đóng gói sẵn](./fl_server/assets/initial_model.pt) làm Round 0. Seed gồm trọng số FedProx từ 7 node trong `InitModel/speed.csv` và bộ chuẩn hóa tốc độ đã tính trên tập huấn luyện. Khi khởi động với registry đã có, server khôi phục vòng đã lưu.

Đặt `FL_INITIAL_WEIGHTS_PATH` thành đường dẫn đến một checkpoint V1 để dùng seed khác. Đặt biến này thành chuỗi rỗng để khởi tạo mô hình chưa huấn luyện với `FL_SCALER_MEAN_KMH` và `FL_SCALER_STD_KMH` (mặc định 50 và 20). Các vòng sau dùng scaler của checkpoint Round 0.

## Chọn Edge Agent xoay tua

Khi mở vòng, FL Server chỉ mời Agent vừa gọi gRPC qua xác thực trong thời hạn TTL và đã hết thời gian cooldown. Nếu số Agent đủ điều kiện vượt `max_clients`, server ưu tiên Agent đủ điều kiện nhưng nhiều vòng chưa được mời, rồi lấy ngẫu nhiên các suất còn lại. Với nhóm nhỏ, server mời toàn bộ Agent đủ điều kiện. Agent mới kết nối sau khi mở vòng có thể được xét ở vòng tiếp theo. Agent ngoài nhóm vẫn có thể tải checkpoint đã công bố.

Agent liên tiếp được mời mà chưa nộp bản cập nhật hợp lệ sẽ vào cooldown. Mặc định các lần cách ly kéo dài 5, 10 rồi tối đa 20 vòng. Một lần nộp hợp lệ đặt lại bậc phạt. Lịch sử và bộ đếm dùng cho cooldown được ghi vào `cohort_history.json` cạnh checkpoint, kể cả khi vòng bị hủy. Bộ đếm này độc lập với mã vòng trong gRPC, vốn dựa trên mô hình đã công bố. Nếu tắt `ENABLE_COHORT_SELECTION`, vòng mở theo cơ chế cũ cho mọi Agent qua xác thực.

| Biến môi trường | Mặc định | Tác dụng |
| --- | --- | --- |
| `ENABLE_COHORT_SELECTION` | `true` | Bật chọn xoay tua và deadline thích ứng. |
| `COHORT_OVERSUBSCRIPTION_FACTOR` | `1.2` | Số Agent mời tối đa bằng `max_clients` nhân hệ số rồi làm tròn lên. |
| `COHORT_PRIORITY_RATIO` | `0.7` | Tỷ lệ suất mời ưu tiên theo số vòng đã bỏ lỡ. |
| `SLOW_AGENT_DEADLINE_MULTIPLIER` | `1.4` | Nới thời hạn thu trọng số khi hơn nửa nhóm được mời có thời gian nộp trung bình vượt 70% thời hạn gốc. |
| `MAX_ROUND_DEADLINE_SEC` | `3600` | Giới hạn thời hạn sau khi nới. Thời hạn gốc đã bằng hoặc vượt mức này được giữ nguyên. |
| `AGENT_ACTIVE_TTL_SEC` | `300` | Thời gian tối đa tính từ lần xác thực gRPC gần nhất để Agent được xét mời. |
| `MAX_CONSECUTIVE_FAILURES` | `3` | Số lần được mời liên tiếp mà chưa nộp hợp lệ trước khi vào cooldown. |
| `BASE_COOLDOWN_ROUNDS` | `5` | Số vòng cooldown ở bậc đầu tiên. |
| `MAX_COOLDOWN_ROUNDS` | `20` | Giới hạn số vòng cooldown. |
