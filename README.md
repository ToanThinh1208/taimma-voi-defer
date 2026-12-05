# VOI-Defer trên GTSRB

Thí nghiệm đánh giá bài toán nhận dạng biển báo giao thông hai khung hình theo track (`Frame-0` và `Frame-15`) trên GTSRB: **“Biển báo nào đáng được xem thêm một khung hình?”** (tham chiếu nhánh `main`, commit `054b63227295ec4118e7765836a35896b1d74fea`).

- **Tách riêng các seed (`configs/gtsrb.yaml`)**: `split_seed: 17` (chia fold ngoài và vai trò bên trong), `train_seeds: [17, 29, 42, 53, 71]` (5 seed huấn luyện trong chế độ `full`; `train_seeds_smoke: [17, 29]`), `tie_break_seed: 202604` và `bootstrap_seed: 17`. Hỗ trợ khóa toàn bộ manifest cũ qua `--locked-manifest` (`VOI_LOCKED_MANIFEST`) và tái sử dụng checkpoint seed 17 đã xác minh qua `--seed17-results` (`VOI_SEED17_RESULTS`) kèm kiểm tra hồi quy (`seed17_regression_check.json`) trước khi train thêm 4 seed còn lại.
- **H1 (chính, ảnh sạch, quota 10%)**: Ở cùng quota chuyển tiếp 10% qua 3 fold ngoài độc lập (Mean Fusion), `Ridge + ROI (g1_roi)` dự đoán từ Frame-0 (`max_prob`, `margin`, `norm_entropy`, `log_roi_area`) có đạt accuracy cao hơn `Margin` hay không (`CI 95% > 0`, đối chiếu thêm mốc thực dụng `+1 điểm %`)? Phép so `ROI − Margin` (H1) và `ROI − g0` (giá trị riêng của ROI) luôn được tách riêng ở cả mức fold, mức gộp 1.046 track và tổng hợp 5 seed.
- **Phân tích cơ chế ROI (thăm dò sau phản biện)**:
  - Phân tầng kích thước ROI thành `Nhỏ / Vừa / Lớn` theo phân vị 1/3 và 2/3 học trên `dev_fit` của từng fold, chọn top-k trên toàn fold trước rồi mới thống kê theo nhóm (`rq1_roi_size_stratification_summary.csv`).
  - Đối chứng tương tác `g1_roi_interact` (`g0 + log(ROI) + log(ROI)×margin`) với `ridge_crop_interact` (`g0 + log(crop) + log(crop)×margin`) chuẩn hóa trên `dev_fit`, chọn `alpha` trên `dev_cal` với cùng lưới và quota (`rq1_roi_interaction_contrasts.csv`).
- **RQ2 (hai cận Oracle)**: Tách giới hạn trên do chung Frame-0 (`Oracle chung` vs `Margin/g1_roi`) khỏi giới hạn do trạng thái tương lai của Frame-15 (`Oracle riêng` vs `Oracle chung`) trên hai cặp điều kiện cùng Frame-0 (`clean_clean ↔ clean_blur`, `blur_clean ↔ blur_blur`).
- **RQ3 theo thời hạn trả lời F0/F15 & độ nhạy cỡ mẫu**: Xuất bảng so sánh `F0-only`, `Ridge + ROI`, `Margin`, `F15-only` và `Always Both` (`table_rq3_f0_f15_tradeoff.csv`), đường cong đánh đổi trả lời sớm (`rq3_early_exit_tradeoff_curve.csv`) và ước lượng power theo tỷ lệ bất đồng đúng/sai ghép cặp (`rq1_paired_disagreement_power.csv`). Chỉ gọi mốc là `F0` và `F15`; thời gian ms trên GPU chỉ đo xử lý ảnh (không gồm chờ giữa khung).

## Chạy trên Kaggle (`notebooks/run_voi_defer.ipynb`)

1. Import [notebooks/run_voi_defer.ipynb](notebooks/run_voi_defer.ipynb) vào Kaggle. Bật Internet (nếu tải weights ImageNet), chọn GPU T4 (T4×2 hỗ trợ train song song 2 fold + giao fold thứ 3 cho GPU rảnh; RQ3 đo batch 1 trên một GPU `cuda:0` rảnh) và gắn dataset `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign` qua **Add Input**.
2. Nếu đã có kết quả/manifest pilot từ commit `054b63227295ec4118e7765836a35896b1d74fea` (hoặc `e357f23906ac1623b1a6ab7634814ee2534a0747`), gắn vào Input và đặt `VOI_OLD_RESULTS` / `VOI_PILOT_MANIFEST` (hoặc `VOI_PILOT_IDS_SHA`). Trong chế độ `full`, pipeline **bắt buộc** danh sách 261 biển pilot đã xác minh để loại hoàn toàn trước khi chia 3 fold ngoài.
3. Trong Cell 0 chọn `RUN_MODE`:
   - `"smoke_test"`: kiểm tra kỹ thuật nhanh 3 fold nhỏ (mặc định dùng dữ liệu tổng hợp `SMOKE_DATA_MODE="synthetic"`, 100 bootstrap, xuất vào `results_proposal_smoke/`).
   - `"full"`: chạy toàn bộ ma trận 3 fold ngoài × 6 điều kiện × 10.000 bootstrap (xuất vào `results_proposal/`). Nếu bị ngắt giữa fold, chạy lại notebook để resume từ các fold đã hoàn tất (`fold_done.json`).
4. Chọn **Run All** qua 7 cell (`Cell 0` cấu hình & provenance → `Cell 1` kiểm kê & khóa split → `Cell 2` pilot replay & train 3 fold → `Cell 3` RQ1 ngoài mẫu → `Cell 4` RQ2, bootstrap & RQ3 online → `Cell 5` kiểm tra đủ 3 fold & xuất Bảng 1–2, Hình 1–2 → `Cell 6` hậu xử lý Post-hoc RQ1 trên CPU).

## Chạy từ terminal

```bash
python -m venv .venv
source .venv/bin/activate  # Trên Windows: .\.venv\Scripts\activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v

# Chế độ proposal mới (smoke_test dùng dữ liệu tổng hợp)
PYTHONPATH=src python -m voi.run --mode proposal --run-mode smoke_test --out results_proposal_smoke --device cpu

# Chế độ proposal full (trên dataset thật + manifest pilot lịch sử)
PYTHONPATH=src python -m voi.run --mode proposal --run-mode full --data /duong/dan/gtsrb --pilot-manifest /duong/dan/manifest_cu.csv --old-results /duong/dan/ket_qua_cu --out results_proposal

# Chế độ proposal trên LISA Traffic Sign (gỡ crop bias với ảnh toàn khung)
PYTHONPATH=src python -m voi.run --mode proposal --dataset lisa_sign --run-mode smoke_test --out results_lisa_sign_smoke --device cpu
PYTHONPATH=src python -m voi.run --mode proposal --dataset lisa_sign --run-mode full --data /duong/dan/lisa_traffic_sign --out results_lisa_sign

# Chế độ proposal trên LISA Traffic Light (có Origin track & chuỗi Ngày/Đêm thực tế)
PYTHONPATH=src python -m voi.run --mode proposal --dataset lisa_light --run-mode smoke_test --out results_lisa_light_smoke --device cpu
PYTHONPATH=src python -m voi.run --mode proposal --dataset lisa_light --run-mode full --data /duong/dan/lisa_traffic_light --out results_lisa_light

# Giữ tương thích luồng benchmark cũ
PYTHONPATH=src python -m voi.run --data /duong/dan/gtsrb --out results --device cpu
```

Cấu hình chuẩn nằm trong [configs/gtsrb.yaml](configs/gtsrb.yaml), [configs/lisa_sign.yaml](configs/lisa_sign.yaml) và [configs/lisa_light.yaml](configs/lisa_light.yaml) (mục `proposal:` / `lisa:`), notebook chạy LISA trên Kaggle nằm ở [notebooks/run_voi_defer_lisa.ipynb](notebooks/run_voi_defer_lisa.ipynb) (`lisa_sign`) và [notebooks/run_voi_defer_lisa_light.ipynb](notebooks/run_voi_defer_lisa_light.ipynb) (`lisa_light`), và quy tắc chi tiết nằm trong [RULE_LOGIC.md](RULE_LOGIC.md).

## Đầu ra bổ sung cho LISA Traffic Sign & LISA Traffic Light

| Tệp | Nội dung |
|---|---|
| `class_mapping.json` | Ánh xạ `class_id` (`0..C-1`) sang nhãn gốc giữ lại sau lọc lớp hiếm |
| `rq1_lighting_subgroup_summary.csv`, `rq1_lighting_bootstrap_contrasts.csv` | So sánh `day` vs `night` tự nhiên ở quota 10% kèm CI 95% ghép cặp theo track |
| `rq1_day_to_night_shift.csv` | Kiểm định chuyển miền thực tế: fit/calibrate trên `day` và đánh giá trên `day` vs `night` (cả top-k và ngưỡng khóa) |
| `rq2_dual_oracle_by_lighting.csv`, `rq2_lighting_oracle_comparison.csv` | Hai cận Oracle và khoảng cách `Oracle − Router` giữa suy giảm ánh sáng thực tế (`day`/`night`) và nhiễu nhân tạo |
| `rq3_lighting_online_summary.csv`, `table_rq3_lighting_tradeoff.csv`, `figure_lighting_day_vs_night.png` | Đánh đổi trả lời sớm F0/F15 online và biểu đồ so sánh `day` vs `night` |

## Đầu ra chính của phiên bản proposal

| Tệp trong `results_proposal/` | Nội dung |
|---|---|
| `manifest.csv`, `inventory_exclusions.csv`, `inventory_class_counts.csv`, `rare_class_exceptions.csv`, `pilot_audit.json`, `protocol_lock.json` | Kiểm kê `Train.csv`, audit 261 biển pilot (hash, trạng thái `reconstructed_from_legacy_seed` hoặc đối chiếu manifest gốc, kiểm tra giao = 0), 3 fold ngoài phân tầng theo `split_seed` và khóa giao thức đa seed |
| `pilot_replay/pilot_clean_k26.csv`, `pilot_tiebreak_replay.csv`, `pilot_pairwise_disagreement.csv` | Replay tách biệt trên tập pilot lịch sử với fit/cal sạch ở `k=26`, so sánh phá hòa cũ/mới và kiểm tra mốc sàng lọc ngân sách |
| `folds/seed_<S>/fold_{0,1,2}/`, `fold_train_stats.csv`, `eta_estimate.json`, `seed17_regression_check.json` | Thư mục riêng cho từng `(seed, fold)` (checkpoint, logits, router, `dev_fit`/`cal`/`oof` parquet), kiểm tra hồi quy seed 17 và dự toán ngân sách 10 giờ |
| `oof_tracks.parquet`, `oof_tracks_all_seeds.parquet`, `rq1_multiseed_contrasts.csv`, `rq1_multiseed_bootstrap_contrasts.csv`, `rq1_table5_overlap_display.csv` | Dự đoán OOF từng seed và gộp đa seed; tách biệt `ROI − Margin` và `ROI − g0` qua từng seed (TB, SD, min–max, CI chung lượt lấy mẫu track); Bảng 5 với cột `Cả hai chọn` và `Chỉ một bên chọn (mỗi bên)` |
| `rq1_roi_size_stratification_summary.csv`, `rq1_crop_size_stratification_summary.csv`, `rq1_roi_interaction_contrasts.csv` | Phân tích thăm dò: phân tầng kích thước ROI/crop (1/3 và 2/3 trên `dev_fit`) và tương tác `ROI×Margin` vs `Crop×Margin` |
| `table1_data_split.csv`, `table2_clean_accuracy.csv`, `table_rq3_f0_f15_tradeoff.csv`, `rq3_early_exit_tradeoff_curve.csv`, `rq1_paired_disagreement_power.csv` | Bảng 1–2, bảng thời hạn trả lời `F0`/`F15`, đường cong đánh đổi trả lời sớm tại `F0` và phân tích power theo bất đồng đúng/sai ghép cặp |
| `figure_seed_stability_contrasts.png`, `figure_early_exit_tradeoff.png`, `figure1_dual_oracle_bounds.png`, `figure2_timely_accuracy_cost.png`, `proposal_summary.md` | Biểu đồ ổn định qua seed (`ROI−g0`, `ROI−Margin` với mốc `0` và `+1 pp`), đường cong đánh đổi `F0`, Hình 1–2 và báo cáo tổng hợp kèm URL repo/commit |
