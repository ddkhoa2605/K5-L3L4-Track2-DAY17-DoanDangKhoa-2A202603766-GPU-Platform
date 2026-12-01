# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Đoàn Đăng Khoa
- **MSSV:** 2A202603766
- **Lớp:** L3
- **Email:** 26ai.khoadd@vinuni.edu.vn
- **Link repo bài nộp:** [K5-L3L4-Track2-DAY17-DoanDangKhoa-2A202603766-GPU-Platform](https://github.com/ddkhoa2605/K5-L3L4-Track2-DAY17-DoanDangKhoa-2A202603766-GPU-Platform)
- **Ngày học Day17 theo lịch lớp:** 01/12/2026
- **Môi trường S1:** Kaggle, NVIDIA Tesla T4, 15.360 MiB VRAM; Python 3.13.16, PyTorch 2.11.0+cu130. Chi tiết trong [env.json](../../results/env.json) và [STACK.md](../../submission/s1/STACK.md).
- **Môi trường S2:** laptop Lenovo cá nhân, Windows 11, Python 3.13.5, 16 CPU logic; dùng 8 worker cho matrix. Kết quả kiểm tra môi trường nằm trong [local.json](../../results/local.json).
- **Nguồn S1:** số đo thực nghiệm trên GPU T4 của phiên Kaggle, không dùng fixture dự phòng. Các lượt benchmark có `device: cuda`, `valid: true` và fingerprint môi trường. Em dùng các số đo này làm đầu vào cho S2 và S3.

## 2. Tóm tắt cách làm

Em làm bài theo luồng từ một GPU đến cách tổ chức nhiều worker, rồi dùng kết quả đó để thiết kế ứng dụng. Ở S1, em chạy ResNet-18 trên tập con CIFAR-10 do lab chuẩn bị, đọc profile baseline và thử sáu thay đổi có tag riêng. Điểm đáng chú ý là bật AMP chưa làm chương trình nhanh hơn; chuyển tiền xử lý sang GPU và điều chỉnh batch mới tạo ra khác biệt rõ. Tag cuối được chọn để export là `infer-fp16`.

Ở S2, em lưu dự đoán cho 8 worker trước lần đo matrix được nộp, sau đó so sánh sequential, threads, processes và async. Em cũng sửa phần chạy bằng `spawn`, chia dữ liệu bằng khóa ổn định và viết policy scale theo hàng đợi. Kết quả giúp em chọn cách chạy theo từng loại công việc: Python thuần, hàm tính toán trong C và tác vụ chờ IO cho ra ba lựa chọn khác nhau.

Ở S3, em chọn bối cảnh phân loại ảnh kiện hàng LogiX-VN và thiết kế ba tầng: `gateway`, `classifier`, `result-writer`. Throughput và cold start ở S1, cùng kết quả so sánh policy ở S2, là căn cứ để tính replica và chọn tín hiệu scale. Tải vận hành, công suất serving, thời gian pod Ready và giá hạ tầng được ghi là giả định.

Các sản phẩm thực hành của CP1–CP4 đã có trong repo. CP5 có thiết kế, ba manifest và báo cáo này; kết quả tự kiểm được ghi ở mục 6. Giới hạn chính là mỗi tag GPU mới đo một lượt, autoscale S2 là mô phỏng và S3 chưa được triển khai, load test trên Kubernetes thật. Em không làm phần bonus.

## 3. Kết quả và bằng chứng

### S1 — GPU

Phân tích chi tiết nằm trong [STACK.md](../../submission/s1/STACK.md) và [OPTIMISE.md](../../submission/s1/OPTIMISE.md); lượt được chọn đã export vào [s1.json](../../results/s1.json). Bảng dưới làm tròn throughput tới ảnh/giây và latency tới hai chữ số thập phân. Các tag tối ưu được áp dụng cộng dồn.

| Tag và raw benchmark | Commit của pipeline | Train (ảnh/s) | Infer (ảnh/s) | `p95_ms` (ms/batch) |
|---|---|---:|---:|---:|
| [baseline](../../results/s1/bench_baseline.json) | [0e3f49c][c-baseline] | 839 | 1.659 | 4,23 |
| [amp](../../results/s1/bench_amp.json) | [cdce418][c-amp] | 812 | 1.625 | 4,29 |
| [gpu-preprocess](../../results/s1/bench_gpu-preprocess.json) | [1507a1b][c-preprocess] | 1.083 | 3.307 | 4,80 |
| [infer-batch](../../results/s1/bench_infer-batch.json) | [216ae8d][c-infer-batch] | 1.058 | 9.101 | 12,93 |
| [channels-last](../../results/s1/bench_channels-last.json) | [9695591][c-layout] | 1.097 | 6.104 | 20,25 |
| [train-batch](../../results/s1/bench_train-batch.json) | [5bfb22c][c-train-batch] | 3.298 | 6.120 | 20,17 |
| **[infer-fp16 — tag export](../../results/s1/bench_infer-fp16.json)** | **[b58ea5b][c-fp16]** | **3.340** | **26.111** | **3,87** |

Baseline dùng mã pipeline ở commit của starter. Raw benchmark, profile và bản export S1 được đưa vào repo tại [a41a1a0][c-raw]; STACK và OPTIMISE ở [51c2d33][c-s1-docs]. Trường `pipeline_sha` của từng benchmark khớp với mã pipeline tại commit tương ứng trong bảng.

[Profile baseline](../../results/s1/profile_baseline_summary.json) ghi thời gian chờ dữ liệu **6,65 ms/step**, chuyển và tính **17,15 ms/step**. Phần chờ chiếm khoảng **28%** tổng thời gian của vòng profile. Đây là lý do em tập trung vào DataLoader và tiền xử lý. Lượt profile có overhead riêng, nên em không dùng tổng thời gian profile để thay cho thời gian benchmark.

Hai thay đổi không giúp ích thể hiện khá rõ trong số đo:

- **AMP ở batch nhỏ:** train giảm từ 839 xuống 812 ảnh/s. Bật FP16 cho train chưa giải quyết được phần chờ dữ liệu; chi phí trên mỗi step cũng có thể làm lợi ích bị mất. Nguyên nhân chi tiết mới là suy luận từ số đo, vì em chưa có profile riêng cho tag này.
- **Channels-last khi inference còn FP32:** infer giảm từ 9.101 xuống 6.104 ảnh/s, khoảng **33%**. Tag cuối kết hợp layout này với FP16 thì đạt kết quả tốt hơn, nhưng chuỗi thử nghiệm hiện tại chưa tách được đóng góp riêng của layout và FP16.

Tag export đạt **26.110,623 ảnh/s**, nhanh hơn baseline **15,74×** ở inference và **3,98×** ở train. Agreement là **0,9985**, vượt ngưỡng 0,98; loss tail **1,6504**, thấp hơn ngưỡng khoảng **2,15** tính từ baseline. Agreement ở đây là mức khớp với bản FP32 tham chiếu trên cùng trọng số, không phải accuracy phân loại 99,85%.

Cold start được export là **0,277516 s**. Theo [harness benchmark](../../lab/s1/bench.py), phép đo này bao gồm tạo/nạp model và forward batch đầu; chưa bao gồm toàn bộ quá trình khởi động container, kéo image hay khởi tạo môi trường. Trường latency đo theo batch cũng chưa đại diện cho độ trễ toàn bộ dịch vụ.

### S2 — Cụm worker

Bằng chứng chính gồm [dự đoán ban đầu](../../submission/s2/predictions.yaml), [FINDINGS.md](../../submission/s2/FINDINGS.md) và [s2.json](../../results/s2.json).

File dự đoán được commit tại [1d61ac4][c-predictions] lúc **21:35:57 ngày 01/12/2026**, trước thời điểm matrix ghi trong JSON là **21:36:23**. Commit [d858e23][c-matrix] lúc **21:36:53** lưu matrix, scaling và bản export S2. Các thời gian này dùng múi giờ Việt Nam. Bằng chứng xác nhận dự đoán có trước lần đo matrix được nộp; một số thử nghiệm S2 khác đã được chạy trước đó.

#### Matrix và lựa chọn cách chạy

[matrix.json](../../results/s2/matrix.json) có đủ **12/12 ô**: ba workload, mỗi workload chạy bằng bốn cách. Bảng dưới ghi chín dự đoán và speedup thực đo so với sequential của cùng workload, với **8 worker**.

| Workload | Threads: dự đoán → đo | Processes: dự đoán → đo | Async: dự đoán → đo |
|---|---:|---:|---:|
| W1 — tính toán Python thuần | 0,90× → 0,98× | 3,00× → 2,30× | 1,00× → 0,98× |
| W2 — SHA-256 | 3,50× → 7,61× | 2,80× → 2,12× | 1,00× → 0,99× |
| W3 — gọi server, chờ khoảng 60 ms | 7,20× → 8,10× | 5,50× → 5,31× | 7,50× → 8,32× |

Ô em đoán lệch nhất là W2 dùng threads: 3,50× so với 7,61×. Phần băm dữ liệu lớn chạy trong C và nhả GIL, nên threads tận dụng được nhiều lõi mà ít chi phí khởi động hơn processes trong lượt đo này. W1 có lợi khi dùng process; W3 có lợi khi chồng thời gian chờ bằng threads hoặc async. Kết quả W3 hơi vượt 8× chỉ xuất hiện trong một lượt đo, nên chưa đủ để kết luận mức tăng tốc đó sẽ giữ ổn định.

#### Spawn, scaling và shard

Phần sửa code nằm ở [7c3589c][c-s2-code]. [demo_spawn.py](../../lab/s2/demo_spawn.py) có `main` guard; [executors.py](../../lab/s2/executors.py) dùng hàm mức module để process pickle được, đồng thời giới hạn concurrency của async bằng semaphore. Lệnh `python run.py s2 spawn` đã được kiểm tra lại thành công; log nằm trong [report_selfcheck.txt](../../results/report_selfcheck.txt).

[Đường scaling W1](../../results/s2/scale_w1_processes.json) ghi thời gian **3,79 / 2,34 / 1,55 / 1,42 s** với **1 / 2 / 4 / 8 process**. So với một process, speedup ở tám process là **2,67×**. Fit Amdahl cho `s ≈ 0,27`; đây là hệ số hiệu dụng của lượt chạy, gồm cả ảnh hưởng của khởi động process và truyền/gom kết quả. Em chưa đo riêng từng khoản chi phí để coi 27% là phần code bắt buộc tuần tự.

[Kết quả shard](../../results/s2/shard.json) có **6.000/6.000 kiện được xử lý đúng một lần**, không mất, không trùng. Bốn worker nhận **1.546 / 1.529 / 1.418 / 1.507 kiện**, imbalance khoảng **1,031**, dưới ngưỡng 1,25. [shard.py](../../lab/s2/shard.py) dùng toàn bộ mã kiện và SHA-256 ổn định để tránh lệch tải theo kho và tránh khác biệt `hash()` giữa các process.

#### So sánh hai policy autoscale

Hai file [CPU policy](../../results/s2/autoscale_cpu_sim.json) và [queue policy](../../results/s2/autoscale_queue_sim.json) dùng cùng seed **1315**, cold start **0,277516 s** lấy từ S1 và **90 s phát sinh tải**. Mô phỏng tiếp tục xử lý cho đến khi hết hàng đợi; mỗi policy phục vụ 2.050 task.

| Chỉ số | CPU policy | Queue policy |
|---|---:|---:|
| p95 thời gian chờ | 173 s | 1 s |
| Tỷ lệ vi phạm SLO chờ 2 s | 94% | 0% |
| Worker-giây | 259 | 460 |
| Task-giây trễ quá SLO | 175.061 | 0 |
| Chi phí quy đổi của mô phỏng | 35.271,2 | 460 |
| Số lần đổi số worker | 0 | 8 |

Chi phí được tính bằng `worker_seconds + 0,2 × late_task_seconds`, đơn vị là điểm chi phí của mô phỏng, không phải USD. Queue policy dùng nhiều worker-giây hơn khoảng **1,78×**, nhưng giảm mạnh phần phạt vì chờ lâu. Trong [mô hình IO của lab](../../lab/s2/sim.py), một worker bận chỉ dùng khoảng 15% CPU, thấp hơn target 60% của CPU policy; vì vậy CPU không phản ánh lượng việc đang tồn.

Kết quả 0% vi phạm SLO chỉ áp dụng cho lượt mô phỏng có cold start ngắn này. Khi pod cần hàng chục giây để Ready, cần thêm dự phòng và scale trước giờ cao điểm. Phần thử thêm nhiều cold start được trình bày trong FINDINGS, nhưng chưa có raw riêng trong repo nên em không dùng bảng đó làm bằng chứng chính.

### S3 — Thiết kế scale

Em chọn ứng dụng **phân loại ảnh kiện hàng LogiX-VN**, với tải peak giả định **12.000 ảnh/s** và SLO **p95 ≤ 200 ms** từ camera đến quyết định. Đây là bối cảnh thiết kế của lab; dữ liệu benchmark S1 vẫn là CIFAR-10, chưa chứng minh chất lượng model trên ảnh kiện hàng thực tế.

Thiết kế được lưu tại [design.yaml](../../submission/s3/design.yaml) và [DESIGN.md](../../submission/s3/DESIGN.md), commit [3470283][c-s3]. Vị trí trả lời tám câu hỏi:

| Nội dung | Vị trí trong DESIGN.md |
|---|---|
| Ứng dụng, request và giả định tải | §1 |
| Nút thắt và bằng chứng S1/S2 | §2 |
| Sizing, Little và headroom | §3 |
| Kiến trúc, loại workload và tín hiệu scale | §4 |
| GPU, chia sẻ tài nguyên và quota | §5 |
| Manifest và lý do cấu hình | §6 |
| Failure mode, phát hiện và xử lý | §7 |
| Chi phí và phương án rẻ hơn | §8 |

§9 ghi các giới hạn của thiết kế. Ba manifest gồm:

- [classifier-deployment.yaml](../../submission/s3/manifests/classifier-deployment.yaml): Deployment, Service, PDB; mỗi replica yêu cầu một T4; có startup/readiness probe và cấu hình phân bố pod giữa các node.
- [classifier-autoscale.yaml](../../submission/s3/manifests/classifier-autoscale.yaml): KEDA scale theo queue depth và lịch 17:00–23:00, tối thiểu 2 và tối đa 5 replica.
- [gpu-quota.yaml](../../submission/s3/manifests/gpu-quota.yaml): quota 5 GPU cho production và cấu hình Kueue dành 2 GPU cho huấn luyện lại.

Theo bảng sizing, peak cần **10 gateway, 4 classifier và 5 result-writer**. Cả công suất serving 6.500 ảnh/s/replica, latency classifier 45 ms và thời gian pod Ready 35 s đều là giả định cần đo lại. Image trong manifest là địa chỉ minh họa. Em chưa triển khai cụm thật và không ghi nhận điểm bonus cho phần này.

## 4. Quyết định kỹ thuật

**Chuyển tiền xử lý sang GPU trước khi tiếp tục tăng năng lực tính.** Profile baseline cho thấy khoảng 28% thời gian vòng profile nằm ở chờ dữ liệu. Ở commit [1507a1b][c-preprocess], dataset trả ảnh `uint8` 32×32, rồi resize và chuẩn hóa trên GPU. So với tag ngay trước đó, train tăng từ 812 lên 1.083 ảnh/s và infer từ 1.625 lên 3.307 ảnh/s. Kết quả này cho em một căn cứ cụ thể để giữ cách tiền xử lý đó trong các bước sau.

**Chọn `infer-fp16` để export.** Tag này cho throughput cao nhất trong các lượt đã lưu và vẫn qua guard. Em dùng đồng thời throughput, agreement và loss để chọn, thay vì chỉ nhìn tốc độ. Các phép tính dựa trên giá trị chưa làm tròn trong JSON; số 15,74× là tỷ lệ `26110,623 / 1659,176`.

**Chọn queue depth cho autoscale.** Trong lượt S2 đã lưu, CPU policy không thay đổi số worker dù hàng đợi kéo dài, còn queue policy giảm p95 chờ xuống 1 s. Vì vậy thiết kế S3 dùng queue depth cho classifier và result-writer. Cron pre-scale bổ sung cho khoảng chờ pod khởi động; cần bắt đầu nâng số replica đủ sớm trước khi tải cao điểm đến.

**Con số em chọn để bảo vệ trong vấn đáp là bốn replica GPU ở peak.** Cách tính nằm trong DESIGN §3 và `design.yaml`:

```text
N = ceil(λ / (X × ρ))
  = ceil(12.000 / (6.500 × 0,6))
  = ceil(3,077)
  = 4 replica
```

Trong đó, `λ = 12.000 ảnh/s` là tải peak giả định; `X = 6.500 ảnh/s/replica` là công suất serving giả định, lấy khoảng 25% throughput S1 rồi làm tròn xuống; `ρ = 0,6` là mức sử dụng mục tiêu. Nếu tải tăng gấp đôi lên 24.000 ảnh/s và các đầu vào còn lại giữ nguyên, cần **7 replica**. Khi đó phải tăng cả giới hạn KEDA và quota GPU đang đặt ở 5.

Ở kịch bản burst **3× peak thiết kế**, tải là **36.000 ảnh/s**. Dù đủ năm replica Ready, công suất tối đa ước tính cũng chỉ là **32.500 ảnh/s**; phần thiếu tối thiểu **3.500 ảnh/s** phải được chuyển sang xử lý thủ công hoặc giảm tải theo thiết kế. Đây là trạng thái phục vụ suy giảm, còn phụ thuộc năng lực xử lý thủ công.

Em cũng phân biệt rõ `λ × T_cold = 12.000 × 35 = 420.000 ảnh` là **tổng lượng đến trong 35 giây**. Nếu tải và số replica Ready không đổi, phần backlog tăng thêm trước khi giảm tải là `max(0, λ − n_ready × X) × T_cold`. Các replica đang Ready vẫn xử lý trong lúc chờ pod mới.

## 5. Khó khăn và cách xử lý

| Vấn đề | Cách xử lý | Bằng chứng kiểm tra |
|---|---|---|
| Code process trong starter chưa phù hợp với `spawn`: tạo pool khi import và gửi lambda vào process | Đưa phần chạy vào `main`, thêm main guard, dùng hàm mức module có thể pickle | [Commit 7c3589c][c-s2-code], [executors.py](../../lab/s2/executors.py), kết quả chạy lại `s2 spawn` trong [log tự kiểm](../../results/report_selfcheck.txt) |
| Chia dữ liệu dễ sai giữa process hoặc lệch tải khi khóa theo kho | Dùng SHA-256 trên toàn bộ mã kiện | [shard.json](../../results/s2/shard.json): missing = 0, duplicates = 0, imbalance ≈ 1,031 |
| Thay đổi được kỳ vọng nhanh hơn lại làm hiệu năng giảm | Giữ lại tag AMP và channels-last, so số trước/sau và ghi giới hạn của cách giải thích | [OPTIMISE.md](../../submission/s1/OPTIMISE.md) và raw benchmark từng tag |
| Cùng W1, tám process cho thời gian khác nhau giữa matrix và scaling | Ghi rõ từng lượt đo và mẫu số dùng để tính speedup; cần đo lặp để kết luận ổn định hơn | [Matrix](../../results/s2/matrix.json): 1,023 s; [scaling](../../results/s2/scale_w1_processes.json): 1,422 s |

Các tình huống driver quá cũ và kernel sai kiến trúc trong STACK là nội dung phân tích của bài. Trên môi trường Kaggle đã lưu, CUDA được nhận diện và benchmark chạy được trên T4.

## 6. Tự đánh giá

### Đối chiếu CP1–CP5

| Checkpoint | Tình trạng và bằng chứng |
|---|---|
| **CP1 — Môi trường** | Có [student.txt](../../submission/student.txt), [env.json](../../results/env.json), [local.json](../../results/local.json). Laptop đạt kiểm tra Python, spawn và IO; S1 nhận GPU T4. |
| **CP2 — Một GPU** | Có baseline, profile summary, sáu tag tối ưu, STACK, OPTIMISE và S1 export. Agreement/loss qua guard; có phân tích thay đổi không giúp ích. |
| **CP3 — Chạy song song** | Có commit dự đoán trước matrix, đủ 12/12 ô, sửa spawn, đường scaling 1/2/4/8 process và phân tích Amdahl. |
| **CP4 — Shard và autoscale** | Shard không mất/trùng; có cả hai policy mô phỏng và S2 export. Chưa có bằng chứng autoscale trên cụm GPU thật. |
| **CP5 — Thiết kế và báo cáo** | Có design YAML, DESIGN trả lời tám câu hỏi, ba manifest và báo cáo này. Thiết kế qua checker; chưa được xác nhận bằng triển khai và load test. |

### Kết quả tự kiểm

Bộ tự kiểm được chạy lại trên bản checkout Windows của commit [3470283][c-s3] khi hoàn thiện báo cáo. Các lệnh đọc bằng chứng đã lưu, kiểm code CPU và replay policy; lượt này không đo lại GPU Kaggle hay matrix trên Lenovo. Output đầy đủ nằm trong [report_selfcheck.txt](../../results/report_selfcheck.txt), điểm theo từng tiêu chí nằm trong [score_public.json](../../results/score_public.json).

| Lệnh | Kết quả |
|---|---|
| `python run.py status` | 14/14 mục hiện diện |
| `python run.py s2 spawn` | Chạy thành công, trả `[0, 1, 4, 9, 16, 25, 36, 49]` |
| `python run.py s3 check` | 22/22 kiểm tra đạt |
| `python run.py grade` | **67/67 điểm script ước tính**; không xuất hiện cảnh báo FROZEN |

Theo [RUBRIC.md](../../RUBRIC.md), 67 điểm script gồm **S1: 25/25, S2: 30/30, S3: 12/12**. **33 điểm còn lại do TA chấm, có kèm vấn đáp 2 phút**; em chưa có kết quả phần này. Script cũng cảnh báo ngưỡng speedup GPU còn là mục tiêu thực hành chưa hiệu chuẩn cho chấm chính thức. Vì vậy kết quả trên chỉ là tự kiểm, chưa phải điểm tổng kết 100/100. Em không tự cộng điểm bonus.

### Các phần còn hạn chế

- **S1:** mỗi tag mới có một lượt benchmark, chỉ có profile summary của baseline. Lượt infer cuối có 16 batch; theo harness, trường `p95_ms` lấy giá trị lớn nhất khi số batch dưới 20. Muốn đánh giá latency chắc hơn cần nhiều mẫu và nhiều lần chạy.
- **S2:** số liệu matrix/scaling còn dao động. Các lượt mô phỏng đã nộp dùng cold start ngắn; việc qua tiêu chí chi phí của grader chưa chứng minh SLO luôn đạt khi cold start dài.
- **S3:** cần đo lại công suất ở batch serving thực tế, latency end-to-end và thời gian pod Ready. Cần kiểm tra thêm tình huống mất một replica khi đang ở mức tối thiểu hai replica, vì replica còn lại chỉ có công suất giả định 6.500 ảnh/s. Rollout ở mức tối đa năm GPU cũng cần chỗ cho pod surge hoặc điều chỉnh quota.
- **Chi phí:** mức khoảng 0,00017 USD/1.000 ảnh trong DESIGN là phép tính theo giả định giá và lịch vận hành, chủ yếu tính GPU/CPU. Chưa phải chi phí production đầy đủ hay báo giá đã xác thực.

### Công cụ hỗ trợ

Em sử dụng Claude và Chatgpt như công cụ hỗ trợ để giải thích khái niệm, trao đổi cách xử lý lỗi, đối chiếu phép tính, sắp xếp bằng chứng và rà soát cách diễn đạt. Việc kiểm chứng dựa trên mã nguồn, lịch sử commit và các file kết quả: đối chiếu tag export, tính lại speedup, kiểm tra đơn vị của latency/cold start và chạy bộ tự kiểm. Các giả định trong S3 được ghi riêng; câu trả lời của công cụ không được dùng thay cho số đo thực nghiệm.

