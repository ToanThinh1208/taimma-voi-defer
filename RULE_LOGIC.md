# Quy tắc quyết định và cách kiểm chứng

## Dữ liệu và backbone

- Đọc nhãn, đường dẫn và bounding box ROI (`Roi.X1`, `Roi.Y1`, `Roi.X2`, `Roi.Y2`) từ `Train.csv`. Tên ảnh chứa bộ ba class, track và frame. Mỗi track phải có đúng một Frame-0 và một Frame-15, với `Roi.X2 > Roi.X1` và `Roi.Y2 > Roi.Y1`. Lưu `log_roi_area` của Frame-0 vào `manifest.csv`.
- Chia 4 tập tách biệt theo `(class_id, track_id)` trong từng lớp: `train` (~50%), `dev_fit` (15%), `dev_cal` (15%), `eval` (20%). Tất cả seed dùng cùng manifest. Khi truyền manifest cũ, giữ tập track, thứ tự và split của nó sau khi đối chiếu với CSV. Tập Test chính thức trên Kaggle chỉ có ảnh rời nên evaluation dùng `eval` tách từ `Train`.
- Resize toàn ảnh về 64×64 theo mặc định, chuẩn hóa ImageNet, ResNet18 có 43 đầu ra. Fine-tune trên hai frame sạch của phần `train` (tách thêm `train_val` 15% theo track để early stopping), áp dụng augmentation nhẹ an toàn cho biển báo trên `tr_fit` (`RandomAffine` ±10°, dịch ±8%, scale 0.9–1.1, `ColorJitter`, không lật ngang) và `label_smoothing = 0.05`, dùng `batch_size = 32`, `epochs = 100`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `CosineAnnealingLR`, AMP trên CUDA và `patience = 8`. Đóng băng backbone sau khi train. Checkpoint ngoài phải chứa `state_dict` và `meta` khớp `checkpoint_meta()`.
- Cache logits batch 1 theo frame và kiểu ảnh. Gaussian blur áp dụng sau resize để ghép 4 điều kiện in-distribution (`clean_clean`, `blur_clean`, `clean_blur`, `blur_blur`). Motion blur ngang chỉ dùng cho OOD (`motion_clean`) trên Frame-0. Khóa cache gồm cấu hình, manifest, nội dung ảnh, mã nguồn, seed, SHA checkpoint, runtime, `corruption_version` và phiên bản đặc trưng `roi-lap-lc-v1`.

## Hai quyết định trên một track

1. Đọc Frame-0 và tính logits (ngoại trừ baseline `frame15` chỉ đọc Frame-15). Vector rẻ `x` gồm `[max_prob, margin, norm_entropy]` với `norm_entropy = H(p) / log(43)`.
2. Gate dự đoán giá trị mua từ `x` và áp ngưỡng đã khóa. Khi mua, tính vector `q` trên Frame-0 gồm `[log_roi_area, laplacian_var, local_contrast]`.
3. Router Ridge `g0(x)` hoặc `g1(x, q)` ước lượng lợi ích `u` khi đọc thêm Frame-15. Đọc Frame-15 khi giá trị dự đoán **lớn hơn** ngưỡng defer (`λ·c2` hoặc `defer_cutoff` cho `gate_rq2`).
4. Sau defer, chọn lớp có tổng hai logits lớn nhất (`logits0 + logits15`). Khi exit sớm, dùng `argmax(logits0)`.

## Nhãn học, cross-fit trên dev_fit và chọn siêu tham số

- Gọi `u = 1[fusion đúng] − 1[Frame-0 đúng]` (`gain`).
- Trên `dev_fit` (ảnh backbone chưa từng thấy khi train), dùng cross-fit `GroupKFold` 3 fold theo `track_id` để fit lại `StandardScaler` + `g0` + `g1` trong từng fold, tạo nhãn VOI ngoài fold: `v = (d1 − d0) × (u − λ·c2)`.
- `g1(x, q)` dùng đặc trưng `x`, `q` và các tích tương tác chéo `x × q` (không có `x²`); `gate(x)` dùng đa thức bậc 2 của `x` (`x` và các cặp `x_i·x_j`) để học vùng bất định không đơn điệu như `window`. Tất cả bộ định tuyến tuyến tính và `mlp_u` được biên dịch sang suy luận NumPy thuần (`FastLinear` / `FastMLP`) nhằm loại bỏ overhead batch-1 khi chạy online.
- Fit `gate` (Ridge dự đoán `v` từ đa thức bậc 2 của `x`), `mlp_u` (MLPRegressor trực tiếp học `u` từ `x`, fit 1 lần mỗi seed), `g1_roi` (Ridge học `u` từ `x + log_roi_area`), rồi refit `g0` và `g1` trên toàn `dev_fit`.
- Trên `dev_cal`, chọn cặp `(λ, α)` từ `lambda_grid × alpha_grid`: ưu tiên các cặp đạt chi phí ước lượng không vượt chi phí thêm của `confidence@10%` và tối đa accuracy trên `dev_cal` (nếu chưa có cặp khả thi thì giảm thiểu độ vượt ngân sách).

## Hiệu chỉnh chi phí và khóa chính sách trên dev_cal

- Đo chi phí batch 1 trên các track lấy từ `dev_fit` với thứ tự biến thể ngẫu nhiên theo seed: `gate` (phí chạy gate probe), `quality` (phí tính `q` + chạy `g1` trừ `g0`), `defer` (phí đọc + suy luận Frame-15).
- **RQ1 (so ở cùng số lần mua)**: Khóa `gate` trong ngân sách `acquire_budget = 10%` trên `dev_cal` với sàn `λ·c_q`. Khóa `single`, `window` (tìm tâm trên 21 phân vị tối đa tổng `v − λ·c_q`), `random_acquire` theo đúng số lượt mua thực tế của `gate`, cùng `gate_no_qcost` (ablation bỏ sàn `c_q`). Xuất thêm bảng độ nhạy `rq1_sensitivity.csv` cho các mức ngân sách `[5%, 10%, 15%, 25%]` từ cache.
- **RQ2 (so ở latency của Confidence 10%)**: Khóa `confidence`, `entropy`, `mlp_u`, `random_defer` tại mức chuyển tiếp `defer_budget = 10%` trên `dev_cal`. Đo lặp `cal_timing_repeats` lần trên `dev_cal` để chốt latency mục tiêu và dung sai, và lưu cache `latency_cal.json` để đảm bảo resume khớp tuyệt đối `protocol.json`. Khóa `gate_rq2` ưu tiên giữ nguyên `defer_cutoff = λ·c2` (đồng bộ với nhãn `v`) trong ngân sách chi phí của `confidence@10%`, chỉ siết ngưỡng nếu ngân sách chưa khả thi. Xuất thêm `rq2_sensitivity.csv` mô tả đường cong deferral ở `[5%, 10%, 15%, 25%]` từ cache.
- Baseline `frame15` chỉ đọc và suy luận 1 khung hình (`Frame-15`), nên không bị tính phí đọc thêm khung thứ 2 trong `cost_ms_est` hay công thức tiết kiệm.
- Đầy đủ nhóm đối chứng: `frame0`, `frame15`, `always_both`, `confidence`, `entropy`, `ridge_basic` (`g0`), `mlp_u`, `random_defer`, `g0_roi`, `always_acquire` (`g1`), `single`, `window`, `random_acquire`, `gate_no_qcost`, `gate`, `gate_rq2`.
- **Oracle trên `dev_cal`**: Chọn nhánh `d0` hoặc `d1` từng track tối đa tổng số đúng dưới ngân sách chi phí ước lượng của `confidence@10%` (tính cả phí gate, mua và chuyển tiếp), trừ `λ·c_q` khi tính `oracle_net_gain`. Nếu mức cải thiện lớn nhất của oracle (so với `g0` và `confidence@10%`) nhỏ hơn 1 điểm phần trăm, hoàn tất đo điều kiện chính của seed hiện tại rồi dừng mở rộng.

## Đo online và xuất báo cáo

- Chạy lại từ đường dẫn ảnh gốc trên `eval` theo batch 1, đảo thứ tự track và policy theo seed, đồng bộ CUDA ở hai đầu đồng hồ. Đối chiếu chặt `(acquire, defer, prediction, n_quality, n_read15)` với replay từ cache.
- Lưu phân rã quyết định `added_defer`, `cancelled_defer`, `fixed_error`, `introduced_error` và đếm số track bất đồng độc lập có `v > 0` / `v < 0`.
- Bootstrap ghép cặp 10.000 lần theo `track_id` cho từng `(seed, condition)` và bảng gộp đồng trọng số 4 điều kiện ID (`id_pooled`, gộp theo `track_id` trước khi lấy mẫu bootstrap). Báo `accuracy`, `macro_f1`, CI 95%, hiệu chỉnh đa kiểm định `Holm–Bonferroni`, xấp xỉ tiết kiệm vs đo thực tế, độ nhạy bỏ 1 track, `peak_vram_mb` và `gpu_hours`.

## Benchmark cố định ngân sách top-k và Mean Fusion

- **Khóa Mean Fusion & chọn `alpha` riêng cho `ridge_basic`** (`src/voi/routers.py::select_zero_cost_routers`): fit `g0` trên `dev_fit` theo nhãn `1[Mean Fusion đúng] − 1[Frame-0 đúng]`. Chọn `alpha_g0` riêng trên `dev_cal` theo accuracy top-10% gộp đồng trọng số qua từng điều kiện (không dùng tiêu chí `g1_roi`), lưu `alpha_g0`, `seed` và `fusion_mode`.
- **So cùng top-k (`k = round(0.10 · N)`)** (`src/voi/fixed_budget.py`): chọn đúng `k` track (ví dụ `k = 26` trên `N = 261`) riêng cho từng seed và điều kiện bằng điểm Frame-0 (`-max_prob`, `-margin`, `g0_mean`); phá hòa bằng hash SHA-256 cố định của `track_id`, độc lập hoàn toàn với nhãn và Frame-15. Báo thêm `Random (kỳ vọng)` với xác suất chọn `k/N` và `Oracle` chọn `k` gain thật lớn nhất.
- **Bootstrap ghép cặp theo track & trạng thái xác nhận** (`src/voi/report.py::paired_fixed_budget_bootstrap`, `src/voi/benchmark_pipeline.py`): dùng chung 10.000 mẫu bootstrap theo `track_id` cho mọi policy, seed và điều kiện, xếp hạng lại top-k trong từng mẫu bootstrap, tính trực tiếp `Margin−Confidence` và `Ridge−Margin` (CI 95% có điều kiện trên 3 backbone). Ghi rõ `eval_role` (`exploratory` vs `confirmatory`) trong `manifest.csv` và khóa `protocol_lock.json` trước khi mở nhãn tập xác nhận. Mốc kết quả cũ là commit `e357f23906ac1623b1a6ab7634814ee2534a0747`.
