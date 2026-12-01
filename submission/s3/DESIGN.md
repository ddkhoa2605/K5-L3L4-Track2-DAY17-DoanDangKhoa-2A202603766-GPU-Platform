# Scale bộ phân loại ảnh kiện hàng LogiX-VN lên 100×

Ứng dụng là model ResNet-18 ở S1: camera trên băng chuyền chụp mặt kiện hàng (ảnh 32×32 được phóng lên 64×64), model chọn 1 trong 10 lớp để quyết định kiện đi vào máng nào. Các con số trong file này khớp với [design.yaml](design.yaml); chữ [giả định] đánh dấu số tôi đặt ra, không phải số đo.

## 1. Ứng dụng và tải

Đường đi của một request (một ảnh): camera → `gateway` (kiểm tra, nhận ảnh `uint8`) → `classifier` (GPU: gom batch, resize + chuẩn hóa trên GPU, ResNet-18 FP16) → gộp 4 mặt thành một quyết định cho kiện → `result-writer` (ghi vào DB định tuyến, ra lệnh cho cơ cấu gạt) → máng.

| | Giá trị | Ghi chú |
|---|---:|---|
| Hiện tại | 120 img/s | [giả định] 1 hub × 4 băng chuyền × ~30 ảnh/s lúc cao điểm (≈7–8 kiện/s × 4 mặt) |
| λ peak (100×) | 12.000 img/s | 100 × 120 |
| Peak/trung bình | 4 | [giả định] việc phân loại dồn vào đợt tối và ngày sale |
| SLO | p95 ≤ 200 ms | từ ảnh đến quyết định, trước khi kiện qua cơ cấu gạt ([giả định]) |

Vì sao tôi tin vào các số này: đây là ước lượng từ cấu trúc vận hành chứ chưa phải số thu thập từ hub thật. Tôi cố tình giữ chúng như tham số để thay được, và bảng dưới cho biết thiết kế đổi thế nào khi giả định sai:

| Nếu… | thì | số replica GPU |
|---|---|---:|
| λ peak đúng 12.000 | thiết kế gốc | 4 |
| λ peak gấp đôi (24.000) | cần thêm GPU, quota prod 5 → 7 | 7 |
| X thực tế chỉ bằng 0,1×X đo ở S1 (2.611 img/s) | batch nhỏ hơn dự kiến làm GPU kém hiệu quả | 8 |
| X bằng 0,5× (13.055 img/s) | batch lớn hơn dự kiến | 2 (giữ 2 vì HA) |

## 2. Nút thắt nằm ở đâu, và bằng chứng

| Tầng | Loại | Bằng chứng |
|---|---|---|
| `gateway` | IO | Mỗi request chủ yếu chờ mạng. S2/W3 (gọi server 60 ms): `async` 8,32× và threads 8,10× so với tuần tự, còn processes chỉ 5,31× (`results/s2/matrix.json`). Nên gateway chạy async trong một process với nhiều request đồng thời, không dùng pool process. |
| `classifier` | GPU | S1: `X_gpu = 26.111 img/s`, p95 = 3,87 ms/batch 128, chạy trên Tesla T4 (`results/s1.json`). Sau `gpu-preprocess` và `infer-fp16`, tầng này không còn bị CPU kéo chậm (ở baseline, CPU làm infer chỉ đạt 1.659 img/s). |
| `result-writer` | IO | Mỗi quyết định chờ DB ~60 ms (giống W3 ở S2) nên phải scale theo hàng đợi. |

Tiền xử lý trên CPU không phải lựa chọn. Nếu để Python thuần làm resize/chuẩn hóa, S2 cho biết: W1 với 8 process chỉ đạt S(8) = 2,67× và Amdahl `s ≈ 0,27` nên trần là ≈3,8× dù máy có 16 core. Thêm core không phá được trần đó. Vì vậy tôi giữ đúng cách của S1: gửi `uint8` 3.072 byte/ảnh (nhỏ hơn 16× so với float32 64×64) và làm preprocess trên GPU.

## 3. Sizing

`replicas = ⌈λ·share / (X·ρ)⌉`, `L = λ·W`, λ = 12.000 img/s.

| Tầng | share | X (1 replica) | ρ | replicas peak | min | W | L = λ·W | cold start |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gateway | 1,0 | 2.000 req/s | 0,6 | ⌈10,0⌉ = 10 | 3 | 15 ms | 180 | 5 s |
| classifier | 1,0 | 6.500 img/s | 0,6 | ⌈3,08⌉ = 4 | 2 | 45 ms | 540 | 35 s |
| result-writer | 0,25 | 1.000 dec/s | 0,6 | ⌈5,0⌉ = 5 | 2 | 60 ms | 180 | 5 s |

Nguồn của X (tầng GPU). X = 6.500 = 0,25 × 26.111 img/s. Hệ số 0,25 là [giả định]: số 26.111 đo ở batch 128 và chỉ gồm chạy model, không có mạng, giải mã và chờ gom batch. Ở serving thật tôi không gom được batch 128: mỗi replica nhận ≈3.000 img/s lúc peak, mà để đầy 128 ảnh mất 128/3.000 = 43 ms, vượt trần chờ 25 ms. Muốn đầy batch 128 trong 25 ms cần ≥ 5.120 img/s/replica. Nên batch thực tế ≈ 75 lúc peak và ≈ 37 lúc 1.500 img/s. Tôi chưa đo X ở các batch đó; đây là việc đầu tiên tôi sẽ đo (chạy `bench` với `INFER_BATCH` = 32 và 64 trên tag `infer-fp16`).

Little. L = 540 ảnh đang ở trong tầng classifier, nghĩa là mỗi replica giữ ≈135 ảnh trong bộ nhớ (vài batch), một lượng rất nhỏ so với VRAM. VRAM không phải ràng buộc: trọng số ResNet-18 FP16 ≈ 23 MB (11,7 triệu tham số × 2 byte) và activation của batch 128 ở 64×64 chỉ là vài chục MB, so với 15.360 MiB của T4. (Ứng dụng không có LLM nên không có KV cache.)

Headroom `λ·T_cold`. Một pod GPU mới cần ≈35 s để Ready ([giả định]: kéo image, khởi tạo CUDA, nạp model). `T_cold = 0,2775 s` của S1 chỉ là phần *nạp model + forward đầu*, đã loại `torch.load` từ đĩa và CUDA context (xem `run_infer()` trong `bench.py`), nên không dùng nó cho pod. Trong 35 s ở tải peak ổn định, λ·T_cold = 12.000 × 35 = 420.000 ảnh đến, nhưng đây là tổng lượng ảnh đến, không phải số ảnh bị tồn đọng: các replica đang Ready vẫn tiếp tục xử lý. Nếu tải và số replica Ready không đổi trong thời gian này, lượng ảnh tồn đọng tăng thêm (chưa tính load-shed) là `max(0, λ − n_ready·X)·T_cold`, với `n_ready` là số replica đang Ready. Rủi ro thực sự là phần tải vượt công suất hiện có trong lúc chờ pod mới. Hai cách giảm rủi ro:
1. ρ = 0,6 nghĩa là mỗi replica còn 40% dư, nên có thể hấp thụ tải tăng 1,0/0,6 = 1,67× ngay lập tức, không cần pod mới.
2. Lịch scale theo giờ trước đợt cao điểm (cron 17:00–23:00 giữ ≥4 replica), vì S2 cho thấy khi cold start dài (10–40 s), chỉ scale theo hàng đợi không đủ: p95 chờ lên 4–33 s ở các seed tôi chạy thêm.

## 4. Kiến trúc

```mermaid
flowchart LR
  cam["Camera x4 mỗi băng chuyền"] --> gw["gateway<br/>Deployment, IO, async<br/>3–10 replica<br/>scale: concurrency"]
  gw -->|"ảnh uint8"| q[("hàng đợi<br/>queue_depth")]
  q --> cls["classifier<br/>Deployment, 1×T4 mỗi replica<br/>2–5 replica (KEDA)<br/>scale: queue_depth + cron"]
  cls -->|"gộp 4 mặt → 1 quyết định"| wr["result-writer<br/>Deployment, IO<br/>2–5 replica<br/>scale: queue_depth"]
  wr --> db[("DB định tuyến<br/>~60 ms")]
  wr --> plc["cơ cấu gạt / máng"]
  gw -. "queue age > 150 ms" .-> man["máng thủ công<br/>(load-shed)"]
  cls -. "độ tin cậy < 0,6" .-> man
  jobs["Job huấn luyện lại<br/>Kueue, 2 GPU cố định"] -.-> cls
```

- Vì sao không scale theo CPU: S2 là bằng chứng của chính tôi. Cùng một tải, policy CPU cho p95 chờ 173 s (vi phạm SLO 94%, chi phí 35.271) còn policy theo hàng đợi cho 1 s (0%, chi phí 460). Hai kết quả p95 1 s và 173 s được đo ở `T_cold = 0,28 s`; với pod GPU có cold start ≈35 s, cần kết hợp scale theo hàng đợi với cron pre-scale trước đợt cao điểm (xem §3 và §6). Lý do là IO-bound: một worker bận 100% chỉ dùng ~15% CPU nên tín hiệu CPU không bao giờ vượt ngưỡng 60%. Tầng GPU cũng có đặc điểm tương tự (CPU của pod thấp trong khi GPU bão hòa), nên scale theo `queue_depth`.
- Kind của từng tầng: gateway và writer là Deployment đơn giản; classifier là Deployment có dùng `startupProbe` + `readinessProbe`; huấn luyện lại là Job qua Kueue.

## 5. GPU

- Loại: Tesla T4, vì toàn bộ số đo S1 là trên T4 và nó có Tensor Core FP16 (nguồn của mức 4,27× ở `infer-fp16`). Dùng loại khác thì phải đo lại X.
- Số lượng: 4 ở peak theo sizing, tối thiểu 2 (trên 2 node khác nhau, để một node hỏng vẫn còn phục vụ), tối đa 5 do KEDA khi có bất ngờ. Cụm có 7 T4: 5 GPU dành cho prod và 2 GPU dành cho retrain.
- Chia sẻ: dedicated (1 GPU/replica). Tôi cân nhắc ba kiểu: *time-slicing* và *MPS* cho 2 replica dùng chung một GPU sẽ làm latency của replica này phụ thuộc replica kia, mà SLO 200 ms là ràng buộc cứng; *MIG* không dùng được vì T4 không hỗ trợ MIG. Mỗi replica ở ρ = 0,6 đã gần bão hòa (6.500 img/s), nên không có "GPU thừa" để chia. Time-slicing chỉ hợp lý ở namespace dev/test.
- Nhiều team: đội dữ liệu huấn luyện lại model bằng Job. Namespace `logix-prod` bị chặn bởi `ResourceQuota` 5 GPU; hàng đợi `retrain` qua Kueue có 2 GPU cố định. Prod nằm ngoài Kueue nên retrain không mượn GPU từ prod.

## 6. Manifest (trong [manifests/](manifests/))

| File | Nội dung | Chọn cố ý |
|---|---|---|
| [classifier-deployment.yaml](manifests/classifier-deployment.yaml) | Deployment + Service + PDB cho tầng GPU | `nvidia.com/gpu: 1` (số nguyên); `nodeSelector` Tesla-T4 để không rơi vào pool `sm_90` (xem STACK §4); `maxUnavailable: 0`; readinessProbe `/ready` chỉ trả 200 khi đã nạp trọng số và chạy một forward thật trên GPU; `startupProbe` đủ 90 s cho cold start ≈35 s; `topologySpread` để 2 replica ở 2 node |
| [classifier-autoscale.yaml](manifests/classifier-autoscale.yaml) | KEDA ScaledObject | trigger `queue_depth` (Prometheus) + `cron` 17–23h; scale-up tức thì, scale-down 1 pod/120 s sau 300 s ổn định vì mỗi pod trả giá 35 s để quay lại |
| [gpu-quota.yaml](manifests/gpu-quota.yaml) | ResourceQuota + Kueue (flavor, ClusterQueue, LocalQueue) | quota 5 GPU cho prod; huấn luyện lại 2 GPU cố định |

Ngưỡng `threshold: 400` (ảnh đang chờ trên mỗi replica) tôi suy từ X = 6.500 img/s (400/6.500 ≈ 0,061 s, tức khoảng 61 ms công việc) và là điểm khởi đầu cần chỉnh sau khi load test, không phải số đã đo. Image trong manifest là địa chỉ minh họa.

## 7. Khi nó hỏng

| # | Tình huống riêng của ứng dụng | Phát hiện | Phản ứng |
|---|---|---|---|
| 1 | Camera/băng chuyền lệch: ống kính bẩn, đổi ánh sáng, loại thùng mới; model chắc chắn mà sai hoặc phân vân | tỷ lệ dự đoán có max-softmax < 0,6 trên mỗi băng chuyền trong 5 phút, cảnh báo khi gấp đôi mức nền 7 ngày; số kiện dồn vào máng thủ công | kiện độ tin cậy thấp đi máng thủ công thay vì đoán; báo hub; quay về phiên bản model trước nếu sự cố bắt đầu sau một lần deploy |
| 2 | Đợt tải tăng lên 3× so với peak thiết kế (từ 12.000 lên 36.000 img/s trong 5 phút), không phải 3× so với tải tại một thời điểm bất kỳ; pod GPU mới cần ~35 s mới Ready | tuổi của request cũ nhất trong hàng đợi classifier > 100 ms; `queue_depth` trên replica; p95 camera→quyết định tiến sát 200 ms | scale theo hàng đợi tới tối đa 5 replica (S2: 1 s so với 173 s ở `T_cold = 0,28 s`); dùng cron pre-scale và headroom với ρ mục tiêu = 0,6 để giảm rủi ro khi tải tăng. Tuy nhiên, ngay cả khi cả 5 replica đã Ready, công suất ước tính tối đa ở ρ = 1 chỉ là 5 × 6.500 = 32.500 img/s, thấp hơn tải 36.000 img/s ít nhất 3.500 img/s. Autoscaling không đủ để xử lý toàn bộ tải; khi tuổi hàng đợi > 150 ms, gateway phải load-shed, chuyển kiện sang máng thủ công thay vì xếp hàng quá SLO. Cần chuyển ít nhất lượng tải tương đương 3.500 img/s ở công suất tối đa ước tính (nhiều hơn nếu muốn giữ headroom hoặc trong lúc pod chưa Ready). Đây là chế độ phục vụ suy giảm, không bảo đảm SLO cho toàn bộ tải; hiệu quả còn phụ thuộc công suất máng thủ công. |
| 3 | Pod Running nhưng không chạy được kernel: image build sai kiến trúc (ví dụ chỉ `sm_90` trên T4) hoặc checkpoint không nạp được | readinessProbe thực hiện forward thật; rollout kẹt với 0 pod mới Ready; log `no kernel image is available for execution on the device` | `maxUnavailable: 0` giữ ReplicaSet cũ phục vụ; cảnh báo rollout kẹt, tự rollback. Lỗi này chính là STACK §4 |
| 4 | DB định tuyến chậm từ 60 ms lên 600 ms, thread của writer đầy, quyết định tới sau cơ cấu gạt | p95 latency của writer và `queue_depth`, tỷ lệ timeout gọi DB | circuit breaker với timeout ngắn; dùng bản đồ máng được cache cho các kiện kế tiếp; scale writer theo hàng đợi; giữ quyết định trong hàng đợi, không bỏ |
| 5 | Một node GPU hỏng (Xid/ECC) hoặc bị thu hồi | bộ đếm Xid/ECC của DCGM, pod restart, số replica Ready < `replicas_min` | 2 replica ở 2 node khác nhau + PDB; lập lịch tạo lại pod, thời gian chờ ≈35 s trong khi replica còn lại gánh tải (2 replica ở ρ = 1 vẫn chịu được 13.000 img/s, đúng bằng tải peak) |

## 8. Chi phí và một phương án rẻ hơn

Giá [giả định]: T4 on-demand 0,35 USD/GPU-giờ, vCPU 0,04 USD/giờ; cần kiểm lại với nhà cung cấp.

| | GPU-giờ/ngày | USD/ngày (GPU) |
|---|---:|---:|
| Mức tối thiểu (2 T4 × 24 h) | 48 | 16,8 |
| Ngày thường (2 T4 luôn bật + 2 T4 × 6 h đợt tối) | 60 | 21,0 |
| Ngày sale (4 T4 × 24 h) | 96 | 33,6 |

Mức ngày thường dựa trên cron pre-scale giữ ít nhất 4 replica trong khung 17:00–23:00; cần bắt đầu scale trước khi tải cao điểm đến để bù cold start ≈35 s của pod GPU.

Chi phí cho 1.000 request. Ngày thường: 172,8 triệu ảnh (trung bình 3.000 img/s × 16 giờ hoạt động) với GPU 21,0 USD + CPU (khoảng 9 vCPU trung bình, 8,64 USD) = 29,64 USD, tức ≈ 0,00017 USD/1.000 ảnh (≈ 0,17 USD cho 1 triệu ảnh). Chi phí này nhỏ vì X của S1 rất lớn so với tải; phần lớn chi phí đi vào dự phòng: luôn có 2 GPU bật và 40% headroom.

Phương án rẻ hơn: dùng spot T4 cho replica thứ 3–4 (phần co giãn, ≈12 GPU-giờ/ngày). Nếu giá spot giảm 65% ([giả định]), tiết kiệm 12 × 0,35 × 0,65 ≈ 2,7 USD/ngày (≈9%). Cái giá: spot có thể bị thu hồi giữa đợt cao điểm, lúc đó chỉ còn 2 replica on-demand. Chúng chịu tối đa 13.000 img/s ở ρ = 1 so với tải peak 12.000, tức không còn headroom và latency tăng mạnh. Điểm hòa vốn: phương án chỉ đáng khi thiệt hại của một lần mất headroom (kiện đi nhầm máng/máng thủ công) nhỏ hơn 2,7 USD/ngày chia cho số lần bị thu hồi mỗi ngày; với tải sale tôi sẽ không dùng spot, ngày thường thì có thể.

## 9. Giới hạn của thiết kế này

- X ở batch thực tế (37–75), `W = 45 ms`, và thời gian Ready của pod 35 s là giả định, chưa đo. Đây là ba số tôi sẽ đo đầu tiên.
- p95 3,87 ms của S1 là thời gian tính một batch trong benchmark; nó không gồm hàng đợi, mạng, giải mã hay gom batch, nên không dùng trực tiếp làm latency dịch vụ.
- λ = 12.000 là ước tính theo cấu trúc vận hành, chưa dựa trên log của hub thật.
