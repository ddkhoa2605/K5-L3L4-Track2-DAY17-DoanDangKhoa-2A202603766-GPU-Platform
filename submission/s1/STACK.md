# S1: GPU software stack

## 1. Môi trường thực nghiệm

Nguồn số liệu: `results/env.json`, sinh bởi `python run.py check env` trên máy GPU của S1 (Tesla T4).

| Tầng | Giá trị | Vai trò |
|---|---|---|
| Phần cứng GPU | NVIDIA Tesla T4, 15.360 MiB VRAM, compute capability 7.5 (`sm_75`) | Thực thi các CUDA kernel và lưu tensor trên VRAM. |
| Hệ điều hành / CPU | Linux 6.18.55, 4 core CPU | Chạy chương trình Python, chuẩn bị dữ liệu và điều phối GPU. |
| NVIDIA driver | 580.178.04 | Kết nối CUDA với GPU, quản lý bộ nhớ và thực thi kernel. |
| CUDA runtime | 13.0 | Cung cấp môi trường thực thi CUDA cho bản PyTorch được cài đặt. |
| cuDNN | 9.27.0 (`92700`) | Cung cấp các phép toán deep learning tối ưu, ví dụ convolution. |
| PyTorch | `2.11.0+cu130` | Framework xây dựng, huấn luyện và inference mô hình. |
| Python | 3.13.16 | Môi trường chạy mã ứng dụng và PyTorch. |

## 2. Chuỗi từ phần cứng đến ứng dụng

```text
NVIDIA Tesla T4, sm_75, 15.360 MiB VRAM
                 ↑
NVIDIA driver 580.178.04
                 ↑
CUDA runtime 13.0
                 ↑
cuDNN 9.27.0 và các thư viện CUDA
                 ↑
PyTorch 2.11.0+cu130
                 ↑
Python 3.13.16 / ứng dụng ResNet-18
```

Host: Linux 6.18.55, 4 core CPU. Python và PyTorch chạy trên host; mọi phép toán CUDA đi xuống GPU qua thư viện CUDA/cuDNN rồi tới driver.

Driver thuộc nhánh R580, đáp ứng yêu cầu driver của CUDA 13.0. Phiên bản `torch.version.cuda` phản ánh phiên bản CUDA dùng để build PyTorch, không phải phiên bản CUDA Toolkit cài toàn hệ thống. Việc chạy kernel còn phụ thuộc vào kiến trúc GPU được hỗ trợ bởi các binary/thư viện.

## 3. Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Lỗi nằm ở tầng driver ↔ CUDA runtime (tầng thứ hai và thứ ba tính từ phần cứng lên), không phải ở PyTorch hay code của tôi. Wheel `+cuXXX` mang theo CUDA runtime của nó; khi PyTorch gọi khởi tạo CUDA, runtime hỏi driver và nếu driver cũ hơn mức runtime yêu cầu thì CUDA không khởi tạo được. Triệu chứng tôi sẽ thấy là `CUDA driver version is insufficient for CUDA runtime version` hoặc cảnh báo driver quá cũ, và `torch.cuda.is_available()` trả về `False`. Lúc đó `import torch` vẫn thành công và CPU vẫn chạy, nên rất dễ nhầm là "máy không có GPU".

Cách sửa là một trong hai: nâng driver, hoặc cài wheel build cho CUDA thấp hơn mà driver hiện tại hỗ trợ. NVIDIA có cơ chế minor-version compatibility nên runtime hơn driver một vài minor trong cùng major đôi khi vẫn chạy; nhưng không thể dựa vào đó nếu khác major hoặc nếu code cần tính năng/PTX mà driver chưa có.

Trên máy này không gặp lỗi đó: driver 580.178.04 (nhánh R580) đáp ứng CUDA 13.0 của wheel `2.11.0+cu130`, và `cuda_available` là `true` trong `env.json`. Lưu ý `torch.version.cuda = 13.0` là CUDA mà wheel được build, không phải bộ CUDA Toolkit cài trên hệ thống.

## 4. Image chỉ build cho `sm_90` chạy trên Tesla T4

Lỗi nằm ở tầng kernel binary ↔ kiến trúc GPU. `sm_90` là Hopper (H100); T4 là Turing, compute capability 7.5 (`sm_75`, đọc từ `capability: [7, 5]` trong `env.json`). Mã máy SASS của kiến trúc này không chạy được trên kiến trúc kia. Container vẫn khởi động, driver vẫn nhận GPU, `nvidia-smi` vẫn thấy T4, và lỗi chỉ hiện ra lúc kernel đầu tiên được gọi: `no kernel image is available for execution on the device`.

PTX cũng không cứu được: nếu image chỉ có PTX `compute_90`, trình biên dịch JIT của driver chỉ dịch PTX lên kiến trúc bằng hoặc cao hơn, không dịch xuống `sm_75`. Nâng driver cũng không giúp vì vấn đề là kernel không có phiên bản cho T4, chứ driver không thiếu gì.

Cách sửa là dùng image/wheel có `sm_75` (các wheel PyTorch chính thức thường có), hoặc build lại extension với `TORCH_CUDA_ARCH_LIST="7.5"` và kiểm các thư viện phụ thuộc cũng hỗ trợ T4. Điểm tôi rút ra cho S3: readinessProbe nên chạy một forward thật trên GPU, vì lỗi kiểu này chỉ lộ khi chạy kernel, không lộ ở lúc pod Running.
