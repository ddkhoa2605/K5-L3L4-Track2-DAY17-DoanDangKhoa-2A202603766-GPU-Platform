# S1: OPTIMISE: ResNet-18 phân loại ảnh kiện hàng trên Tesla T4

Mọi số lấy từ `results/s1/bench_<tag>.json` và `results/s1/profile_baseline_summary.json`; mỗi tag là một commit và cộng dồn lên tag trước. Các số "ms/step", "ms/batch" tôi tính lại từ `epoch_s`, `img_s`, `p50_ms` trong JSON. Tôi chưa chạy lặp từng tag, nên chênh dưới khoảng 3% tôi coi là nhiễu: ba chỗ mà thay đổi không đụng tới đại lượng đó (train ở `infer-fp16` là 1,01×; infer ở `amp` là 0,98×; infer ở `train-batch` là 1,00×) đều nằm trong ±2%.

## 1. Baseline và nút thắt ban đầu

Baseline (`0e3f49c`): train 839 img/s (625 step × 16 ảnh, 11,9 s/epoch, ≈19,1 ms/step), infer 1659 img/s, p95 4,23 ms/batch 16, loss tail 1,870.

Profile baseline (`profile_baseline_summary.json`): chờ dữ liệu 6,65 ms/step, chuyển + tính 17,15 ms/step, tức 28% thời gian step là GPU ngồi chờ CPU đưa batch. Tổng 23,8 ms lớn hơn 19,1 ms đo bằng bench vì lượt profile có overhead của profiler; tôi chỉ dùng nó để lấy tỷ lệ.

Infer cho cùng kết luận: một batch 16 ảnh mất 16/1659 = 9,64 ms từ đầu đến cuối, trong khi GPU chỉ tính 4,1 ms (p50). Hơn 5 ms còn lại nằm ngoài kernel, tức là DataLoader dùng `NUM_WORKERS = 0` cho mỗi ảnh `Image.fromarray → resize PIL → ToTensor → Normalize` trên một core CPU, rồi mới chuyển float32 64×64 sang GPU. Nên nút thắt đầu tiên là CPU/data, chưa phải tính toán GPU.

## 2. Từng tag: nút thắt → đổi gì → số trước/sau → vì sao

| Tag | Train img/s | Infer img/s | Infer p95 ms | Loss tail | Agreement |
|---|---:|---:|---:|---:|---:|
| baseline `0e3f49c` | 839 | 1659 | 4,23 | 1,870 | 1,000 |
| amp `cdce418` | 812 | 1625 | 4,29 | 1,953 | 1,000 |
| gpu-preprocess `1507a1b` | 1083 | 3307 | 4,80 | 1,907 | 0,996 |
| infer-batch `216ae8d` | 1058 | 9101 | 12,93 | 1,907 | 0,996 |
| channels-last `9695591` | 1097 | 6104 | 20,25 | 1,837 | 0,9945 |
| train-batch `5bfb22c` | 3298 | 6120 | 20,17 | 1,650 | 0,998 |
| infer-fp16 `b58ea5b` | 3340 | 26111 | 3,87 | 1,650 | 0,9985 |

Loss guard là 1,15 × 1,870 = 2,151 và agreement guard là 0,98; mọi tag đều qua.

### amp: không giúp ích (train 0,97×, infer 0,98×)

- Nút thắt tôi nhắm tới: 17,15 ms "chuyển + tính" trong profile, giả định là GPU tính FP32 chậm và Tensor Core của T4 chưa được dùng.
- Đổi: `torch.autocast(float16)` + `GradScaler` trong `train_one_epoch`.
- Trước → sau: train 839 → 812 img/s (≈19,1 → 19,7 ms/step), loss tail 1,870 → 1,953. Infer 1659 → 1625 vì AMP không đụng tới đường infer, nên 0,98× là mức nhiễu đo lường.
- Vì sao không giúp: AMP chỉ rút ngắn phần tính toán, còn 6,65 ms chờ dữ liệu (28%) vẫn nguyên. Phần tính còn lại cũng không phải kiểu mà FP16 cứu được. Batch 16 ảnh 64×64 cho các kernel rất nhỏ, mỗi step lại có một `.item()` buộc CPU đồng bộ với GPU, và GradScaler thêm vài kernel (unscale, kiểm tra inf) trên mỗi step. Bằng chứng gián tiếp: ở tag `train-batch`, số ảnh mỗi step tăng 4× mà thời gian mỗi step chỉ tăng từ 14,6 lên 19,3 ms (1,32×), nghĩa là chi phí cố định mỗi step chiếm phần lớn ở batch 16. Đây là giải thích suy ra từ số đo, tôi chưa profile riêng tag amp để thấy kernel. Tôi cũng chưa kiểm AMP ở batch 64, nên không kết luận AMP vô ích về lâu dài. Tôi giữ nó trong các tag sau vì nó không làm hại và loss vẫn dưới guard.
- Bài học: tôi đã tối ưu nhầm tầng. Lẽ ra phải sửa dữ liệu trước, vì profile đã chỉ ra 28% chờ.

### gpu-preprocess: sửa đúng nút thắt (train 1,33×, infer 2,04×)

- Nút thắt: CPU làm resize PIL + Normalize từng ảnh trong `__getitem__`, trên một core, rồi gửi tensor float32 64×64 (49.152 byte/ảnh) qua PCIe.
- Đổi: dataset chỉ trả `uint8` 3×32×32 (3.072 byte/ảnh); `gpu_preprocess` làm `interpolate` bilinear lên 64×64 rồi chuẩn hóa trên GPU, dùng cả trong train và `infer_step`.
- Trước → sau: train 812 → 1083 img/s; infer 1625 → 3307 img/s. Một batch infer 16 ảnh nay mất 16/3307 = 4,84 ms, sát p50 GPU 4,42 ms, tức khoảng trống CPU 5 ms ở baseline đã gần biến mất. p95 tăng nhẹ (4,29 → 4,80 ms) vì `infer_step` giờ chứa cả bước preprocess.
- Vì sao: việc nặng nhất nằm ở CPU một core nên chuyển sang GPU, nơi nó là vài phép toán song song trên cả batch, đồng thời payload qua PCIe giảm 16×. Agreement giảm từ 1,000 xuống 0,996 vì bilinear của PyTorch trên tensor không trùng từng bit với PIL; vẫn trên guard 0,98.

### infer-batch: đổi throughput lấy latency (infer 2,75×)

- Nút thắt: sau tag trước, infer ở batch 16 là GPU-bound nhưng mỗi batch chỉ tính 16 ảnh trong 4,4 ms (0,28 ms/ảnh), chi phí cố định mỗi lần gọi bị chia cho quá ít ảnh.
- Đổi: `INFER_BATCH` 16 → 128.
- Trước → sau: 3307 → 9101 img/s; p95 4,80 → 12,93 ms/batch. Thời gian mỗi ảnh giảm từ 0,28 xuống 0,10 ms. Train 1083 → 1058 vì không liên quan (0,98×, nhiễu).
- Vì sao và cái giá: batch lớn chia overhead cho nhiều ảnh hơn và cho GPU đủ việc để chạy đầy. Latency một batch tăng 2,7×. p95 này chỉ là thời gian tính một batch, chưa gồm thời gian xếp hàng gom đủ 128 ảnh, nên với dịch vụ có SLO tôi phải tính thêm thời gian chờ gom batch (xem S3).

### channels-last: làm infer tệ đi (infer 0,67×, train 1,04×)

- Giả định lúc đổi: `channels_last` giúp convolution trên Tensor Core.
- Đổi: model và đầu ra của `gpu_preprocess` ở `memory_format=channels_last`.
- Trước → sau: infer 9101 → 6104 img/s, p50 12,73 → 19,45 ms/batch (+53%). Train 1058 → 1097 (+4%, gần mức nhiễu). Agreement 0,996 → 0,9945, vẫn trên guard.
- Vì sao: lúc này infer vẫn chạy FP32, và tài liệu của lab nói `channels_last` chỉ có lợi khi đã dùng FP16. Tôi suy ra rằng với FP32 trên T4, đổi layout là phép chuyển đổi thêm và/hoặc cuDNN chọn kernel kém hơn, nhưng tôi không có trace để xác nhận nguyên nhân. Tôi giữ tag này (không revert) để gom đúng một thay đổi mỗi commit, và vì tag cuối dùng FP16 nên layout này được trả lại ở đó. Hệ quả: tôi không thể tách đóng góp của `channels_last` khỏi `infer-fp16`. Muốn biết phải đo lại FP16 với layout mặc định.

### train-batch: thay đổi lớn nhất cho train (train 3,01×)

- Nút thắt: train mất 14,6 ms/step cho 16 ảnh, phần lớn là chi phí cố định mỗi step (launch kernel, optimizer, `.item()`, đồng bộ); 625 step mỗi epoch trả phí đó 625 lần.
- Đổi: `BATCH_SIZE` 16 → 64.
- Trước → sau: 1097 → 3298 img/s; số step/epoch 625 → 157; thời gian mỗi step 14,6 → 19,3 ms. Infer 6104 → 6120 (không đổi, đúng dự đoán vì tag chỉ đổi train). Loss tail 1,837 → 1,650.
- Vì sao: 4× ảnh mỗi step nhưng chỉ +32% thời gian step, vậy chi phí cố định được chia cho nhiều ảnh hơn. Loss tail thấp hơn cho thấy không có suy giảm khi batch lớn, nhưng nó là trung bình loss của 20% step cuối trên tập train, nên tôi không dùng nó để nói model tốt hơn; với 157 step mỗi epoch số lần cập nhật cũng ít hơn nhiều.

### infer-fp16: tag lớn nhất cho inference (infer 4,27×, train 1,01×)

- Nút thắt: infer vẫn là FP32 trong khi T4 có Tensor Core cho FP16; p50 19,36 ms cho batch 128.
- Đổi: `model.half()` khi inference trên CUDA, và `infer_step` chuyển đầu vào đã preprocess sang half.
- Trước → sau: 6120 → 26111 img/s; p50 19,36 → 3,79 ms, p95 20,17 → 3,87 ms; agreement 0,998 → 0,9985. Train 3298 → 3340 (1,01×, nhiễu, đúng vì tag chỉ đụng infer). Nếu so với tag `infer-batch` (FP32, layout mặc định) thì thời gian một batch giảm từ 12,73 xuống 3,79 ms.
- Vì sao: FP16 cho phép convolution chạy trên Tensor Core và cắt một nửa dữ liệu phải đọc ghi. Đây là tag duy nhất làm infer vừa nhanh hơn vừa giảm latency trong khi vẫn giữ agreement. Còn lại 128/26111 = 4,90 ms cho một batch, trong đó 3,79 ms là tính; khoảng 1,1 ms (≈23%) nằm ngoài kernel, nghĩa là dữ liệu lại bắt đầu quay về làm nút thắt.

## 3. Tag chọn và kết luận

Tag export: `infer-fp16`. Train 3340 img/s (3,98× baseline), infer 26111 img/s (15,74× baseline), p95 3,87 ms, loss tail 1,650 (guard 2,151), agreement 0,9985 (guard 0,98). Các hệ số 3,98× và 15,74× là tích của các hệ số liền kề, tính từ số đã làm tròn trong bảng.

Nếu chỉ được sửa một thứ: `gpu-preprocess`. Bằng chứng là profile baseline (28% chờ dữ liệu), phép tính 9,64 ms so với 4,1 ms GPU ở infer, và đây là tag duy nhất làm cả train lẫn infer nhanh hơn rõ (1,33× và 2,04×) mà không phải đổi gì khác trong model. Với nhu cầu chỉ riêng infer thì `infer-fp16` mạnh hơn (4,27×), nhưng nó chỉ thấy được lợi sau khi dữ liệu đã không còn là nút thắt.

Cold start của tag đã chọn: `T_cold = 0,2775 s` (`infer.cold_start_s` trong `bench_infer-fp16.json`, cũng là `T_cold_s` trong `s1.json`). Theo `run_infer()`, đồng hồ chạy từ lúc `build_model()` tới khi xong `infer_step` đầu tiên và `synchronize`: tạo ResNet-18, `load_state_dict`, `.to(device).half()`, lấy batch đầu, chuyển lên GPU, forward đầu (cuDNN chọn thuật toán). Nó không gồm `torch.load` đọc checkpoint từ đĩa, import torch, tạo CUDA context (đã `synchronize` trước khi bấm giờ), và không có kéo image hay khởi động container. Vì vậy 0,28 s là cận dưới của thời gian một replica sẵn sàng phục vụ, không phải thời gian pod Ready; ở S3 tôi dùng một con số lớn hơn nhiều cho pod và nói rõ lý do.

## 4. Giới hạn của kết quả

- Mỗi tag chỉ đo một lần, không có khoảng tin cậy; ngưỡng nhiễu ±2–3% là suy từ các cặp tag không đụng tới đại lượng đó.
- Tôi chỉ có profile cho baseline. Các giải thích cho amp và channels-last là giả thuyết khớp với số đo, chưa được xác nhận bằng trace.
- Throughput ở đây là chạy offline theo batch, không có hàng đợi, mạng hay SLO của dịch vụ online.

## 5. Nguồn

- Số đo: `results/s1/bench_*.json`, `results/s1/profile_baseline_summary.json`, `results/s1.json`, `results/env.json`.
- Code theo từng commit ở bảng; định nghĩa metric ở `lab/s1/bench.py` (`run_infer`, `run_train`).
- Công cụ AI được dùng để đối chiếu số liệu và soạn nháp văn bản; tôi đã kiểm lại các số với JSON và code (khai chi tiết trong báo cáo cá nhân).
