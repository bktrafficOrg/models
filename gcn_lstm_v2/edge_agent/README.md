# BKTraffic Edge Agent

Edge Agent nhận quan sát từ camera qua loopback, lưu SQLite, chuẩn hóa theo lưới 15 phút, dự báo sáu mốc và tham gia vòng FedProx qua gRPC.

## Chạy

Đặt `AGENT_ID`, `AGENT_API_KEY` và `NESTJS_BASE_URL` (hoặc `BACKEND_URL`) trong môi trường hoặc cung cấp các giá trị tương ứng trong tệp tùy chọn `config/settings.yaml`. Nếu server dùng chế độ `MANUAL`, admin cần cấp quyền cho agent trên server đó. HTTP và gRPC dùng cùng ID và khóa API. Agent bỏ qua `grpc_agent_id`, `grpc_token` và các biến môi trường tương ứng trong cấu hình cũ.

Agent tải topology v1 khi khởi động qua `GET /api/agents/me/topology` với khóa API. Agent lưu `topology_cache.json` bên cạnh `local_traffic.db` và dùng bản lưu khi Control Plane tạm thời gián đoạn. Lần chạy đầu cần kết nối được Control Plane để tạo cache. Sau đó Agent kiểm tra ETag mỗi 5 phút và đồng bộ lại SQLite khi dữ liệu thay đổi. Dữ liệu đã ghi giữ liên kết với UUID của node khi chỉ số thay đổi.

Từ thư mục `gcn_lstm_v2`, chạy trên Linux:

```bash
docker compose -f edge_agent/compose.yaml up --build -d
```

Hoặc chạy trực tiếp trong môi trường ảo Python:

```bash
python -m pip install --upgrade pip
python -m pip install -r edge_agent/requirements.txt
python -m edge_agent.src.main
```

`Dockerfile` dùng Python 3.10 slim. Cả Docker và pip dùng wheel PyTorch `+cpu` từ index chính thức. Python 3.10 dùng PyTorch 2.13.0 CPU, còn Python 3.11 trở lên dùng 2.15.0 CPU khi có wheel cho nền tảng.

Các biến môi trường viết hoa ghi đè các trường YAML cùng tên. `EDGE_CONFIG_PATH` chọn đường dẫn tệp YAML tùy chọn. Quản trị viên đặt địa chỉ gRPC và chính sách truy cập trong tab **Kết nối và quyền truy cập** của từng máy chủ FL. Agent lưu danh sách `fl_servers` từ topology để dùng khi mất kết nối và tiếp tục tiếp nhận dữ liệu khi danh sách trống. SQLite mặc định dùng `/app/data/local_traffic.db`.

Edge Agent gọi `GET /api/agents/me/metadata` định kỳ để đọc chế độ FL và duy trì tín hiệu kết nối. Chu kỳ `metadata_sync_seconds` mặc định là 30 giây và được giới hạn ở 30 giây để duy trì tín hiệu kết nối trong Console. Control Plane mặc định báo mất kết nối sau 5 phút kể từ lần liên lạc hợp lệ gần nhất.

Edge Agent khởi động với `x-instance-id` rỗng. Control Plane trả token trong header `x-lease-token` sau mỗi lượt đọc metadata thành công. Agent giữ token trong bộ nhớ và gửi token mới nhất qua `x-instance-id` cho HTTP và gRPC. Lease mặc định có TTL 90 giây theo `AGENT_LEASE_TTL_SECONDS`. Khi xung đột lease, Agent xóa token, tạm dừng tải dữ liệu lên và các lượt gọi FL, rồi thử lại theo `Retry-After` hoặc thời gian chờ tăng dần nếu thiếu header. Khi nhận SIGTERM hoặc SIGINT, Agent yêu cầu giải phóng lease trước khi thoát. Redis tự giải phóng lease nếu tiến trình dừng đột ngột.

## Biến môi trường huấn luyện cục bộ

| Biến môi trường | Trường YAML | Mặc định | Mô tả |
| --- | --- | --- | --- |
| `LOCAL_TRAINING_EPOCHS` | `local_training_epochs` | `5` | Số epoch mỗi lượt huấn luyện theo lịch của agent. Dùng biến môi trường hoặc YAML khi Control Plane chưa cung cấp số epoch. Giá trị dự phòng `0` tắt huấn luyện cục bộ. |
| `LOCAL_TRAINING_CRON` | `local_training_cron` | `0 3 * * *` | Cron 5 trường cho huấn luyện trên thiết bị. Mặc định chạy lúc 03:00 mỗi ngày theo `TIMEZONE`. Ngưỡng mặc định là 80 bucket 15 phút mới có quan sát thực kể từ lần huấn luyện cục bộ thành công gần nhất, tương đương 20 giờ dữ liệu. |

Cron và số epoch có thể được cấu hình cạnh nhau trong phần **Local Training Settings** của từng Agent. Agent ưu tiên giá trị đồng bộ từ Control Plane, sau đó đến biến môi trường, YAML và giá trị mặc định. Agent tự đổi lịch khi nhận cấu hình mới.

Tham khảo [`.env.example`](.env.example) cho Docker Compose hoặc [`config/settings.example.yaml`](config/settings.example.yaml) cho tệp cấu hình YAML.

## Camera API

`GET http://127.0.0.1:8080/health` trả trạng thái tiến trình. Camera gửi timestamp ISO 8601 có múi giờ và tốc độ km/h:

```bash
curl http://127.0.0.1:8080/internal/traffic-data \
  -H 'Content-Type: application/json' \
  -d '{"node_idx":0,"timestamp":"2026-12-06T10:02:00+07:00","raw_speed":27.5}'
```

Có thể gửi `node_id` thay cho `node_idx`. API trả 422 cho nút chưa có tốc độ thông thoáng hợp lệ. Dữ liệu thô và bucket được giữ mặc định 3 và 14 ngày.

## Tích hợp

- NestJS nhận dự báo tại `POST /nodes/submissions` với JSON `{"submissions": [...]}` theo backend trong workspace. Đổi `predictions_path` thành `/edge-nodes/predictions` khi dịch vụ đích triển khai đường dẫn đó. `nestjs_auth` hỗ trợ `x-api-key` hoặc `bearer`.
- Mô hình Edge dùng ba đặc trưng của schema v1. Mô hình chỉ phát dự báo sau khi nạp được checkpoint và có dữ liệu camera hợp lệ trong cửa sổ đang xét.
- Agent lưu loss đối chứng vào SQLite và gửi trường protobuf `baseline_loss`. FL Server dùng trường này khi Quality Gate chạy ở chế độ `RATIO` hoặc `BOTH`. Với kết nối từ xa qua proxy gRPC có TLS, đặt `grpc_tls: true`.
- Cron gom dữ liệu tại phút 01, 16, 31 và 46. Các bucket được lưu theo UTC và đặc trưng giờ dùng múi giờ cấu hình.
- Khi chốt bucket, Agent PUBLIC gửi trung bình tốc độ đo của từng node qua `POST /nodes/observations`. Payload ghi khoảng quan sát thật theo UTC, từ `bucketStart` đến `validUntil = bucketStart + 900s`. Bucket chỉ có dữ liệu nội suy không được gửi. Bản đồ đọc `GET /map/now` và đánh dấu khi dùng bucket liền trước.

## Sinh bindings và kiểm thử

Từ thư mục `gcn_lstm_v2`:

```bash
python -m grpc_tools.protoc -I. --python_out=. --pyi_out=. --grpc_python_out=. edge_agent/src/network/proto/fl_service.proto
python -m pytest -v edge_agent/tests
docker compose -f edge_agent/compose.yaml config --quiet
```


## Chế độ tham gia FL

Control plane trả `flMode` và `shareNodeData` cùng metadata node. Edge Agent ở chế độ `PUBLIC` đồng bộ mô hình khi FL Server cho phép. Ở chế độ `PRIVATE`, Agent bỏ qua các lượt FL. Khi bật `shareNodeData`, Agent gửi tốc độ quan sát và dự báo lên BKTraffic ở cả hai chế độ. Agent vẫn đọc metadata từ NestJS để chuẩn hóa tốc độ, tạo bucket và chạy dự báo cục bộ. Có thể đọc dự báo mới nhất qua `GET /internal/predictions` trên địa chỉ loopback.

Edge Agent chạy huấn luyện cục bộ theo cron độc lập với gRPC ở cả hai chế độ `PUBLIC` và `PRIVATE`. SQLite giữ checkpoint và mốc huấn luyện qua các lần khởi động. Agent chỉ thay mô hình cục bộ khi nhận được bản global mới hơn bản gốc. Có thể dùng `local_model_path` để nạp PyTorch state dict ban đầu trước khi có checkpoint.
