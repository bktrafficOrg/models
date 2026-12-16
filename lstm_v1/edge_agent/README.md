# BKTraffic Edge Agent · LSTM V1

Chọn **V1 · LSTM** khi tạo agent trong Console hoặc gửi `modelId: "lstm-v1"` khi tạo agent qua API. Agent V1 vận hành với đúng một node có tốc độ free-flow.

V1 chốt bucket mỗi 5 phút từ dữ liệu camera và dùng 12 bucket quá khứ để dự báo 12 bucket tương lai. Bucket mới nhất phải có phép đo thực để tạo dự báo. Khi chưa có checkpoint, Edge khởi tạo đầu ra bằng persistence. Agent Private có thể huấn luyện từ dữ liệu địa phương hoặc nạp checkpoint V1 qua `local_model_path`. Agent Public dùng FL Server image tag `v1` và một ID đăng ký riêng. Checkpoint V1 dùng schema `lstm-v1`.

Edge dùng các phép đo thật trong 24 giờ gần nhất để tính MAE theo từng horizon. Hai lượt đánh giá cách nhau ít nhất một giờ vượt ngưỡng tại một horizon sẽ kích hoạt huấn luyện cục bộ, với thời gian chờ sáu giờ giữa các lần thử trên cùng một phiên bản. Đặt `drift_mae_kmh` và `drift_min_samples` trong settings để đổi ngưỡng mặc định 12 km/h và 36 cặp đo mỗi horizon. Cơ chế này chạy trên cả Public và Private. Model mới phải thắng checkpoint hiện tại và persistence trên dữ liệu kiểm định theo thời gian mới được đưa vào phục vụ.

Cấu hình camera gửi mẫu đến `POST /internal/traffic-data`. Dùng `config/settings.example.yaml` làm mẫu cho cấu hình Edge hoặc truyền `AGENT_ID`, `AGENT_API_KEY` và `NESTJS_BASE_URL` qua môi trường.
