# VOI-Defer trên GTSRB

Thí nghiệm đo hai quyết định khi nhận dạng biển báo theo track. Từ Frame-0, hệ thống có thể mua thêm đặc trưng chất lượng ảnh, sau đó quyết định có đọc Frame-15 hay trả lời ngay. RQ1 đo khả năng chọn track đáng mua chất lượng. RQ2 đo độ chính xác và latency thực tế của từng chính sách.

## Chạy trên Kaggle

1. Import `notebooks/run_voi_defer.ipynb` vào Kaggle. Bật Internet, chọn GPU T4 × 2 và gắn dataset `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign` qua **Add Input**.
2. Nếu có checkpoint tương thích, gắn thư mục chứa `seed-17.pt`, `seed-29.pt` hoặc `seed-42.pt` và đặt `VOI_CHECKPOINTS` trong cell cấu hình. Với split cũ, đặt thêm `VOI_MANIFEST` trỏ tới manifest gốc. Notebook tự tìm thư mục có `Train.csv` dưới `/kaggle/input`. Có thể chỉ định `VOI_DATA` khi gắn nhiều bộ dữ liệu.
3. Đặt `RUN_MODE` trong cell code đầu tiên rồi chọn **Run All**. Mặc định `"test"` chạy seed 17 trong 1 epoch với tối đa 15 track mỗi split, khởi tạo ngẫu nhiên và lưu vào `results-test/`. Chọn `"full"` để dùng cấu hình thí nghiệm đầy đủ và lưu vào `results/`. Notebook phát hành đã điền URL và SHA đầy đủ. Cell đầu xác minh commit sau khi clone. Notebook dùng cặp torch/torchvision CUDA sẵn có trên Kaggle.
4. Mở `/kaggle/working/results/summary.md`. Chọn **Save Version** để giữ kết quả. Để tiếp tục trong phiên mới, chép toàn bộ thư mục kết quả đã lưu, gồm cả `cache/` và `parts/`, về thư mục output có quyền ghi trước khi chạy lại.

Seed 17 và phép đo online batch 1 được ưu tiên. Ngân sách mặc định là 10 giờ, gồm một giờ dành cho báo cáo. Runtime kiểm tra ETA sau từng epoch và lưu từng điều kiện đã đo xong. Khi đủ dư địa oracle, thời gian và GPU, khâu chuẩn bị seed 29 trên GPU thứ hai có thể chạy đồng thời với cache motion blur của seed 17. Hai GPU hoàn tất phần chuẩn bị trước khi đo latency. Seed 42 và throughput batch 32 phụ thuộc thời gian còn lại. Các mốc giờ trong kế hoạch là dự toán.

## Chạy từ terminal

Môi trường kiểm thử CPU dùng Python 3.12, torch 2.5.1 và torchvision 0.20.1. Trên máy có GPU, cài cặp torch/torchvision phù hợp với CUDA của máy. Ví dụ cho Linux CPU từ thư mục gốc repo:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-kaggle.txt
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m voi.run --data /duong/dan/gtsrb --out results --device cpu
```

`--config`, `--manifest` và `--checkpoints` nhận đường dẫn tùy chọn. Dataset cần giữ `Train.csv` và cấu trúc thư mục `Train/<class>/`. Lần fine-tune đầu tiên cần tải trọng số ImageNet. Cấu hình mặc định và các giả định của thí nghiệm nằm trong [gtsrb.yaml](configs/gtsrb.yaml) và [RULE_LOGIC.md](RULE_LOGIC.md).

## Đọc kết quả

| File trong thư mục kết quả | Nội dung |
|---|---|
| `manifest.csv` | Cặp frame, mã track, nhãn và split |
| `protocol.json` | Cấu hình, chi phí, ngưỡng khóa trên dev, oracle và tỷ lệ hai router bất đồng |
| `provenance.json` | SHA dữ liệu, config, code, checkpoint, phiên bản phần mềm, dtype và GPU |
| `cost_profile.csv` | Các lần đo ghép cặp trên cùng track và lịch đọc Frame-15 |
| `track_results.parquet` | Từng quyết định, dự đoán online/replay, chi phí và latency |
| `rq1.csv` | Tỷ lệ đúng, số track mua/đổi quyết định, giá trị trung bình trên track mua, CI và độ nhạy |
| `rq2.csv` | Latency trung bình, p50, p95, CI ghép cặp và số lần đọc/mua |
| `accuracy_latency.png`, `summary.md` | Hình tổng hợp, so sánh gate với window và trạng thái pilot |
| `progress-*.json`, `throughput.csv` | Tiến độ theo seed và throughput nếu đủ ngân sách |

CI được tính theo track trong từng seed và điều kiện. Xem số track thực mua ở RQ1 khi so sánh các chính sách. Các ngưỡng khóa trên dev có thể tạo tỷ lệ mua khác nhau trên eval. Khi chưa hoàn thành điều kiện eval nào, `summary.md` ghi trạng thái và các bảng kết quả sẽ xuất hiện sau điều kiện hoàn chỉnh đầu tiên.

Phần triển khai nằm trong `src/voi/`. Hai hàm baseline MIT được đóng gói cùng giấy phép. Nguồn và phiên bản được ghi trong [SOURCES.lock](third_party/SOURCES.lock).
