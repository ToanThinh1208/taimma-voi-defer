# VOI-Defer trên GTSRB

Thí nghiệm đo hai quyết định tuần tự khi nhận dạng biển báo giao thông theo track (`Frame-0` và `Frame-15`) trên GTSRB. Từ `Frame-0`, hệ thống có thể mua thêm 3 đặc trưng chất lượng ảnh (`log_roi_area`, phương sai Laplacian, độ tương phản cục bộ), sau đó quyết định có đọc `Frame-15` hay trả lời ngay.

- **RQ1**: Ở cùng số lượt mua, gate học giá trị thông tin (VOI) có chọn đúng các track đáng mua chất lượng tốt hơn các baseline (`window`, `single`, `random_acquire`, `gate_no_qcost`) không?
- **RQ2**: Ở ngân sách latency của `Confidence` chuyển tiếp 10% trên tập calibration, `gate_rq2` có tăng ít nhất 1 điểm phần trăm accuracy không?

## Chạy trên Kaggle

1. Import `notebooks/run_voi_defer.ipynb` vào Kaggle. Bật Internet, chọn GPU T4 × 2 và gắn dataset `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign` qua **Add Input**.
2. Nếu có checkpoint tương thích, gắn thư mục chứa `seed-17.pt`, `seed-29.pt` hoặc `seed-42.pt` và đặt `VOI_CHECKPOINTS`. Với split cũ, đặt `VOI_MANIFEST` trỏ tới manifest gốc.
3. Đặt `RUN_MODE` trong cell đầu (`"test"` cho smoke test nhanh vào `results-test/`, `"full"` cho cấu hình đầy đủ vào `results/`) rồi chọn **Run All**.
4. Mở `/kaggle/working/results/summary.md` và chọn **Save Version** để giữ kết quả.

## Chạy từ terminal

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m voi.run --data /duong/dan/gtsrb --out results --device cpu
```

Cấu hình mặc định nằm trong [gtsrb.yaml](configs/gtsrb.yaml) (`image_size: 64`, `epochs: 100` với early stopping, AMP trên CUDA, chia 4 split `train` / `dev_fit` / `dev_cal` / `eval`, cross-fit 3 fold trên `dev_fit`, 10.000 mẫu bootstrap) và chi tiết giao thức nằm trong [RULE_LOGIC.md](RULE_LOGIC.md).

## Đọc kết quả

| File trong thư mục kết quả | Nội dung |
|---|---|
| `manifest.csv` | Cặp frame, mã track, `log_roi_area`, nhãn và 4 split |
| `protocol.json` | Siêu tham số chọn trên `dev_cal`, chi phí profile, dung sai latency, ngưỡng khóa và oracle |
| `provenance.json` | SHA dữ liệu, config, code, checkpoint, phiên bản phần mềm và GPU |
| `cost_profile.csv` | Các lần đo ghép cặp trên cùng track cho phí `gate`, `quality` (kèm `g1`) và `defer` |
| `track_results.parquet` | Từng quyết định, phân rã `added/cancelled` & `fixed/introduced`, chi phí và latency |
| `rq1.csv` | Chỉ số RQ1 theo điều kiện và `id_pooled`: accuracy, macro-F1, CI 95%, `p_holm`, độ nhạy |
| `rq1_sensitivity.csv` | Độ nhạy RQ1 từ cache tại các ngân sách mua `5% / 10% / 15% / 25%` |
| `rq2.csv` | Chỉ số RQ2 so với `confidence@10%`: latency mean/P50/P95, tiết kiệm, dung sai, VRAM, GPU-giờ |
| `rq2_sensitivity.csv` | Đường cong deferral RQ2 từ cache tại các ngân sách chuyển tiếp `5% / 10% / 15% / 25%` (theo Jitkrittum et al., 2023) |
| `accuracy_latency.png`, `summary.md` | Hình tổng hợp và bảng kết luận riêng cho RQ1 và RQ2 |
