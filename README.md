# VOI-Defer trên GTSRB

Thí nghiệm đo hai quyết định tuần tự khi nhận dạng biển báo giao thông theo track (`Frame-0` và `Frame-15`) trên GTSRB. Từ `Frame-0`, hệ thống có thể mua thêm 3 đặc trưng chất lượng ảnh (`log_roi_area`, phương sai Laplacian, độ tương phản cục bộ), sau đó quyết định có đọc `Frame-15` hay trả lời ngay.

- **RQ1**: Ở cùng số lượt mua, gate học giá trị thông tin (VOI) có chọn đúng các track đáng mua chất lượng tốt hơn các baseline (`window`, `single`, `random_acquire`, `gate_no_qcost`) không?
- **RQ2**: Ở ngân sách latency của `Confidence` chuyển tiếp 10% trên tập calibration, `gate_rq2` có tăng ít nhất 1 điểm phần trăm accuracy không?

## Chạy trên Kaggle

1. Import `notebooks/run_voi_defer.ipynb` vào Kaggle. Bật Internet, chọn GPU T4 (ưu tiên một T4 rảnh khi đo latency batch 1) và gắn dataset `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign` qua **Add Input**.
2. Nếu có kết quả/cache cũ từ commit mốc `e357f23906ac1623b1a6ab7634814ee2534a0747`, gắn vào Input và đặt `VOI_OLD_RESULTS` (hoặc đặt `VOI_CHECKPOINTS` và `VOI_MANIFEST`).
3. Trong Cell 0 đặt `RUN_MODE` (`"smoke_test"` để kiểm tra nhanh seed 17 / `clean_clean` / 100 bootstrap vào `results_benchmark_smoke/`, hoặc `"full"` cho 3 seed `17/29/42`, 6 điều kiện, 10.000 bootstrap vào `results_benchmark/`) và `EVAL_ROLE` (`"exploratory"` hoặc `"confirmatory"`), rồi chọn **Run All**.
4. Notebook gồm 6 cell (`0. Cấu hình và nguồn dữ liệu` -> `5. Xuất kết quả`), mặc định chỉ hiển thị Bảng 1, Bảng 2 và Hình 1 cùng `paper_summary.md` và các CSV chi tiết trong `results_benchmark/`.

## Chạy từ terminal

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m voi.run --data /duong/dan/gtsrb --out results --device cpu
```

Cấu hình mặc định nằm trong [gtsrb.yaml](configs/gtsrb.yaml) (`image_size: 64`, `primary_fusion: mean`, `epochs: 100` với early stopping, AMP trên CUDA, chia 4 split `train` / `dev_fit` / `dev_cal` / `eval`, 10.000 mẫu bootstrap ghép cặp) và chi tiết giao thức nằm trong [RULE_LOGIC.md](RULE_LOGIC.md).

## Đầu ra benchmark cố định ngân sách

| File trong `results_benchmark/` | Nội dung |
|---|---|
| `manifest.csv`, `protocol_lock.json`, `provenance.json` | Manifest kèm cột `eval_role`, khóa giao thức trước tập xác nhận, SHA mốc `e357f23` và SHA code mới |
| `eval_scores.parquet`, `alpha_selection.csv` | Điểm Frame-0 của Confidence, Margin, Ridge (`g0_mean`) và chọn `alpha` riêng cho `ridge_basic` trên `dev_cal` |
| `fixed_budget_by_seed_condition.csv` | Kết quả top-k (`5% / 10% / 25%`) gồm Random (kỳ vọng), Confidence, Margin, Ridge, Oracle và số ca sửa/làm sai |
| `table1_fixed_budget.csv`, `table2_online_cost.csv`, `figure1_paired_diff.png` | Hai bảng và một hình chính cho paper (`paper_summary.md`) |
| `paired_bootstrap_details.csv`, `online_tracks.parquet` | 10.000 bootstrap ghép cặp theo track ID (xếp hạng lại top-k) và log online T4 batch 1 |
