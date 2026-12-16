# BKTraffic Edge Agent · LSTM V1

Chọn **V1 · LSTM** khi tạo agent trong Console hoặc gửi `modelId: "lstm-v1"` khi tạo agent qua API. Agent V1 vận hành với đúng một node có tốc độ free-flow.

V1 chốt bucket mỗi 5 phút từ dữ liệu camera và dùng 12 bucket quá khứ để dự báo 12 bucket tương lai. Bucket mới nhất phải có phép đo thực để tạo dự báo. Khi chưa có checkpoint, Edge khởi tạo đầu ra bằng persistence. Agent Private có thể huấn luyện từ dữ liệu địa phương hoặc nạp checkpoint V1 qua `local_model_path`. Agent Public dùng FL Server image tag `v1` và một ID đăng ký riêng. Giao thức FL dùng schema `lstm-v1`. Checkpoint speed-only dùng `lstm-v1-speed-zscore`, chứa mean/std cùng trọng số.

Edge dùng các phép đo thật trong 24 giờ gần nhất để tính MAE theo từng horizon. Hai lượt đánh giá cách nhau ít nhất một giờ vượt ngưỡng tại một horizon sẽ kích hoạt huấn luyện cục bộ, với thời gian chờ sáu giờ giữa các lần thử trên cùng một phiên bản. Đặt `drift_mae_kmh` và `drift_min_samples` trong settings để đổi ngưỡng mặc định 5 km/h và 36 cặp đo mỗi horizon. Cơ chế này chạy trên cả Public và Private. Mọi lần thay checkpoint kiểm định đủ 12 horizon và ghi MAE chi tiết tại 5, 15, 30 và 60 phút. Tại mỗi horizon, ứng viên phải đạt MAE bằng hoặc tốt hơn Persistence và nằm trong dung sai `validation_tolerance_kmh` mặc định 0,25 km/h so với checkpoint hiện tại.

Khi mở vòng FL, server cố định 24 bucket đã chốt gần nhất làm khoảng kiểm định cho mọi agent. Các agent chỉ huấn luyện trên bucket trước khoảng này và bỏ qua vòng nếu thiếu cửa sổ train hoặc validation hợp lệ. Triển khai Edge V1 và FL Server V1 cùng phiên bản để hai bên dùng chung giao thức cửa sổ kiểm định.

Cấu hình camera gửi mẫu đến `POST /internal/traffic-data`. Dùng `config/settings.example.yaml` làm mẫu cho cấu hình Edge hoặc truyền `AGENT_ID`, `AGENT_API_KEY` và `NESTJS_BASE_URL` qua môi trường.

SQLite V1 mặc định nằm tại `/app/data/local_traffic_lstm_v1.db`. Khi nâng cấp bản V1 đã dùng tên cũ, đặt `DB_PATH=/app/data/local_traffic.db` để tiếp tục dùng file V1 hiện có. Agent xác minh schema cũ trước khi ghi metadata và từ chối file của V2.

Edge fit scaler local trên tốc độ đo thật của phần train khi tạo model mới. Một checkpoint đã có scaler tiếp tục dùng bộ thống kê đó khi tinh chỉnh. Forward-fill dùng tối đa ba bucket từ lần đo thật cuối.

Với lịch huấn luyện cục bộ, ngưỡng mặc định là 240 bucket 5 phút mới có quan sát thực trong tập train, tương đương 20 giờ dữ liệu.
