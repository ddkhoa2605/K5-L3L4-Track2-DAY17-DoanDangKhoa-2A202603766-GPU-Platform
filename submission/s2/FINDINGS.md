# S2: FINDINGS: thêm worker có nhanh hơn không?

Máy đo: laptop Windows 11, Python 3.13.5, 16 logical core (`cpu_count` trong `results/s2.json`), start method `spawn`. Dự đoán được commit ở `1d61ac4` lúc 21:35:57, matrix ở `d858e23` lúc 21:36:53, nên dự đoán có trước số đo và tôi không sửa lại. Tôi chọn `n_workers = 8` cho cả matrix. Số đo nằm trong `results/s2/matrix.json`, đã export vào `results/s2.json`.

## 1. Dự đoán so với số đo (speed-up so với `sequential`, 8 worker)

Speed-up = `sequential` / thời gian của runner. Thời gian thô: W1 2,35 s; W2 1,25 s; W3 6,77 s.

| Việc | Runner | Dự đoán | Đo | Lệch | Kết luận |
|---|---|---:|---:|---|---|
| W1 route cost (Python thuần) | threads | 0,9× | 0,98× | +0,08 | đúng |
| | processes | 3,0× | 2,30× | −0,70 | đoán cao |
| | async | 1,0× | 0,98× | −0,02 | đúng |
| W2 sha256 160 MB | threads | 3,5× | 7,61× | +4,11 | đoán thấp hơn một nửa |
| | processes | 2,8× | 2,12× | −0,68 | đoán cao |
| | async | 1,0× | 0,99× | −0,01 | đúng |
| W3 gọi server 60 ms | threads | 7,2× | 8,10× | +0,90 | gần đúng |
| | processes | 5,5× | 5,31× | −0,19 | đúng |
| | async | 7,5× | 8,32× | +0,82 | gần đúng |

### Vì sao tôi đoán sai ba ô lớn

W2 threads (đoán 3,5×, đo 7,61×). Đây là sai lầm lớn nhất. Tôi đã biết `hashlib` nhả GIL khi băm khối dữ liệu lớn, nhưng vẫn đoán thấp vì nghĩ thread có overhead tranh chấp. Số đo cho thấy thread gần như tuyến tính: 7,61/8 ≈ 95% hiệu suất. Mỗi task băm 160 khối 1 MB trong C, GIL được nhả trong toàn bộ thời gian đó, nên 8 thread chạy thật sự song song trên 8 core, không tốn pickle, không tốn khởi động process. Cái tôi đoán thiếu là *tỷ lệ* thời gian nằm trong C so với thời gian giữ GIL gần như bằng không. Cùng lúc đó processes chỉ đạt 2,12× ở chính việc này, nên thread thắng process 3,6× (0,164 s so với 0,588 s). Chênh 0,42 s này tôi cho là chi phí spawn 8 Python mới (mỗi process import lại module) và truyền task, nhưng tôi không đo riêng spawn nên đây là giả thuyết.

W1 processes (đoán 3,0×, đo 2,30×). Hướng đúng nhưng độ lớn sai, vì tôi quên rằng `spawn` trên Windows trả phí khởi động. Bằng chứng là thí nghiệm scaling bên dưới: chạy processes với `n=1` mất 3,79 s so với 2,35 s của sequential, tức tốn thêm ≈1,4 s chỉ để có process. W1 chỉ dài vài giây nên phần phí đó là một tỷ lệ lớn. Ngoài ra con số 2,30× không đáng tin hơn một chữ số: cấu hình `n=8` này đo được 1,02 s trong matrix nhưng 1,42 s trong lượt scaling chạy trước đó, tức dao động ≈ 40% giữa hai lần chạy trên laptop. Tôi chỉ có một lượt mỗi loại, nên không tách được nhiễu khỏi hiệu ứng thật.

W2 processes (đoán 2,8×, đo 2,12×). Cùng nguyên nhân với W1 processes: phí spawn/import, cộng với việc mỗi task chỉ là một lệnh băm ngắn, nên khởi động chiếm tỷ lệ lớn.

Những ô đoán đúng và vì sao. Threads và async trên W1 và W2 đều ≈1,0× vì W1 giữ GIL, còn async chỉ chuyển ngữ cảnh khi gặp `await` mà W1 và W2 không có. W3 là IO-bound, 60 ms chờ mạng cho phép 8 việc chồng lên nhau; trần lý tưởng là 8×. Threads 8,10× và async 8,32× vượt nhẹ trần đó, mà tôi không giải thích được dứt khoát (nghi ngờ nhiễu đo lường, sequential có thêm chi phí kết nối mỗi lần gọi). Processes ở W3 chỉ 5,31× vì cùng phí spawn trong khi việc thật chỉ là chờ.

## 2. Amdahl từ đường scaling W1 (processes)

`results/s2/scale_w1_processes.json`: thời gian 3,79 / 2,34 / 1,55 / 1,42 s với n = 1 / 2 / 4 / 8, speed-up so với chính n=1:

| n | S(n) = T(1)/T(n) | s suy từ riêng điểm này |
|---:|---:|---:|
| 2 | 1,62 | 0,235 |
| 4 | 2,45 | 0,211 |
| 8 | 2,67 | 0,285 |

Từ `S(n) = 1 / (s + (1−s)/n)`, mỗi điểm cho `s = (1/S − 1/n) / (1 − 1/n)`. Fit bình phương tối thiểu trên ba điểm cho s ≈ 0,27 (khoảng 0,21–0,29 theo từng điểm). Vậy trần lý thuyết `1/s` chỉ vào khoảng 3,8× (từ 3,5× đến 4,7× nếu dùng khoảng của từng điểm), dù máy có 16 core; ở n=8 tôi đã đạt 2,67/8 = 33% hiệu suất.

Cách đọc: khoảng một phần tư thời gian của lượt chạy không song song hóa được. Các task của W1 độc lập nhau nên phần này không phải code nối tiếp thật. Nó là chi phí cố định của việc dùng process: khởi động `spawn`, import lại module, pickle và gom kết quả. Phần này tôi chỉ suy ra từ 1,4 s chênh giữa `n=1` và sequential, chưa đo riêng. Hệ quả cho thiết kế: với việc CPU Python thuần, thêm process có lợi nhưng giảm dần rất nhanh (từ n=4 lên n=8 chỉ thêm 9%, 2,45 → 2,67), nên nên giữ worker sống lâu và đưa nhiều việc cho mỗi worker thay vì sinh process mới theo từng request. Ngoài ra, vì mẫu số là `n=1` (đã gồm phí spawn), `s` này nhỏ hơn nếu so với sequential (so với sequential thì S(8) chỉ 2,35/1,42 = 1,65×).

## 3. Shard (bậc 5)

`results/s2/shard.json`: 6000 kiện, 4 process, mỗi kiện xử lý đúng một lần (`processed_once = 6000`, `duplicates = 0`, `missing = 0`), `imbalance = 1,031` (worker nặng nhất 1546 kiện, nhẹ nhất 1418; mức trung bình 1500; ngưỡng 1,25). Hai lỗi của code gốc là `hash()` của chuỗi bị salt theo từng process (nên đổi sang SHA-256) và khóa theo kho làm một worker gánh ~45% số kiện (nên dùng toàn bộ mã kiện).

## 4. Hai policy autoscale (`T_cold` = 0,2775 s từ S1, seed 1315, 90 s tải)

| | policy CPU (tham chiếu) | policy queue (của tôi) |
|---|---:|---:|
| p95 chờ | 173 s | 1 s |
| Tỷ lệ vi phạm SLO 2 s | 94% | 0% |
| Worker-giây | 259 | 460 |
| Task-giây trễ quá SLO | 175.061 | 0 |
| Chi phí (worker-giây + 0,2 × trễ) | 35.271 | 460 |
| Số lần đổi số worker | 0 | 8 |
| Task phục vụ | 2050 | 2050 |

Vì sao policy CPU không bao giờ scale. Công việc là IO-bound; mô phỏng cho một worker bận 100% chỉ dùng ≈15% CPU (`CPU_PER_BUSY = 0,15`). Mục tiêu của policy CPU là 60%, nên tỷ lệ `cpu/target` tối đa 0,25 và nó luôn tính ra cần ≤ số worker hiện tại, dẫn tới `scale_changes = 0`. Hàng đợi dài cũng không làm CPU tăng. Chỉ một worker, tức 8 task/s, phải xử lý 2050 task, nên hàng đợi mất 259 s mới hết, và đó là lý do p95 là 173 s.

Policy queue tính số worker từ lượng việc đang chờ và tốc độ đến ước tính, nên phản ứng đúng lúc tín hiệu CPU im lặng. Nó dùng nhiều worker-giây hơn 1,78× (460 so với 259) nhưng chi phí tổng nhỏ hơn 76,7× (460 so với 35.271), vì phần tiền phạt cho khách chờ quá SLO biến mất.

Giới hạn của so sánh này. Con số trên dùng `T_cold` = 0,28 s, nên worker mới gần như sẵn sàng ngay. Grader dùng `T_cold` 10–40 s và seed ẩn. Tôi chạy thêm `lab.s2.sim.replay` (không lưu vào `results/`, chỉ để kiểm tra) với seed 1, 2, 3:

| `T_cold` | p95 chờ policy CPU | p95 chờ policy queue | chi phí CPU | chi phí queue |
|---:|---:|---:|---:|---:|
| 0,28 s | 136–229 s | 0–2 s | 23.647–58.638 | 405–595 |
| 10 s | 136–229 s | 4–6 s | 23.647–58.638 | 604–1372 |
| 25 s | 136–229 s | 13–20 s | 23.647–58.638 | 2564–5988 |
| 40 s | 136–229 s | 25–33 s | 23.647–58.638 | 5903–11.621 |

Khi cold start dài, policy queue của tôi không còn đạt SLO (vi phạm 27–50% ở 10 s, 76–85% ở 25 s, 91–96% ở 40 s) vì trong lúc worker mới khởi động thì tải đã vào, nhưng nó vẫn rẻ hơn policy CPU khoảng 4 lần ở `T_cold` 40 s và hàng chục lần ở `T_cold` nhỏ. Bài học cho S3: khi cold start dài thì scale theo hàng đợi vẫn đúng tín hiệu nhưng chưa đủ, cần thêm headroom `(1−ρ)` hoặc scale theo lịch trước giờ cao điểm.

## 5. Nguồn

`results/s2/matrix.json`, `results/s2/scale_w1_processes.json`, `results/s2/shard.json`, `results/s2/autoscale_cpu_sim.json`, `results/s2/autoscale_queue_sim.json`, `results/s2.json`; `submission/s2/predictions.yaml`; `lab/s2/sim.py`, `lab/s2/policy.py`, `lab/s2/executors.py`.
