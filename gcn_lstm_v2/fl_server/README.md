# GCN–LSTM V2 FL Server

FL Server V2 chọn cohort khi mở vòng từ các Edge Agent vừa qua xác thực gRPC và đã hết cooldown. Nếu số Agent đủ điều kiện vượt `max_clients`, server dành một phần suất mời cho Agent nhiều vòng chưa được mời và lấy ngẫu nhiên các suất còn lại. Agent ngoài nhóm chờ lượt polling tiếp theo và vẫn có thể tải checkpoint đã công bố. Đặt `ENABLE_COHORT_SELECTION=false` để mở vòng cho mọi Agent qua xác thực.

V2 tổng hợp ngay khi đủ `max_clients`. Khi hết hạn, server tổng hợp nếu đủ `min_clients` hoặc hủy vòng nếu thiếu. Sau khi tổng hợp thành công, V2 commit checkpoint ngay. Bản cập nhật bị lọc trả `accepted=false` kèm lý do. Agent có thể nộp lại nếu vòng còn mở.

Server ghi lịch sử cohort và bộ đếm lượt vào `cohort_history.json` trong thư mục checkpoint sau mỗi vòng, kể cả vòng bị hủy. Với Docker Compose mặc định, tệp nằm tại `/app/checkpoints/cohort_history.json` trong container và `./checkpoints/cohort_history.json` trên host. Một bản cập nhật hợp lệ đặt lại số lần lỗi liên tiếp và bậc cooldown.

| Biến môi trường | Mặc định | Tác dụng |
| --- | --- | --- |
| `ENABLE_COHORT_SELECTION` | `true` | Bật chọn nhóm, cooldown và deadline thích ứng. |
| `COHORT_OVERSUBSCRIPTION_FACTOR` | `1.2` | Số suất mời tối đa bằng `max_clients` nhân hệ số rồi làm tròn lên. |
| `COHORT_PRIORITY_RATIO` | `0.7` | Tỷ lệ suất ưu tiên cho Agent nhiều vòng chưa được mời. |
| `AGENT_ACTIVE_TTL_SEC` | `300` | Thời gian tối đa kể từ lần xác thực gRPC gần nhất để được xét mời. |
| `MAX_CONSECUTIVE_FAILURES` | `3` | Số vòng được mời liên tiếp mà chưa nộp hợp lệ trước khi vào cooldown. |
| `BASE_COOLDOWN_ROUNDS` | `5` | Số vòng cooldown lần đầu. Thời gian tăng gấp đôi mỗi lần tái phạm. |
| `MAX_COOLDOWN_ROUNDS` | `20` | Giới hạn số vòng cooldown. |
| `SLOW_AGENT_DEADLINE_MULTIPLIER` | `1.4` | Nới deadline khi hơn nửa nhóm được mời có thời gian nộp trung bình vượt 70% deadline gốc. |
| `MAX_ROUND_DEADLINE_SEC` | `3600` | Giới hạn deadline sau khi nới. Deadline gốc đã bằng hoặc vượt mức này được giữ nguyên, như ở V1. |
