# VOI-Defer trên GTSRB

Thí nghiệm đánh giá bài toán nhận dạng biển báo giao thông hai khung hình theo track (`Frame-0` và `Frame-15`) trên GTSRB: **“Biển báo nào đáng được xem thêm một khung hình?”** (tham chiếu nhánh `main`, commit `054b63227295ec4118e7765836a35896b1d74fea`).

- **H1 (chính, ảnh sạch, quota 10%)**: Ở cùng quota chuyển tiếp 10% qua 3 fold ngoài độc lập (Mean Fusion), `Ridge + ROI (g1_roi)` dự đoán từ Frame-0 (`max_prob`, `margin`, `norm_entropy`, `log_roi_area`) có đạt accuracy cao hơn `Margin` hay không (`CI 95% > 0`, đối chiếu thêm mốc thực dụng `+1 điểm %`)?
- **Giá trị riêng của diện tích ROI**: So sánh `Ridge + ROI (g1_roi)` với `Ridge xác suất (g0)` (chỉ dùng `max_prob`, `margin`, `norm_entropy`), đồng thời đối chiếu với `Ridge chỉ ROI`, `Ridge + crop`, `Max-logit chuẩn hóa` và 3 ablation bỏ từng đặc trưng (`bỏ P`, `bỏ M`, `bỏ H`).
- **RQ2 (hai cận Oracle)**: Tách giới hạn trên do chung Frame-0 (`Oracle chung` vs `Margin/g1_roi`) khỏi giới hạn do trạng thái tương lai của Frame-15 (`Oracle riêng` vs `Oracle chung`) trên hai cặp điều kiện cùng Frame-0 (`clean_clean ↔ clean_blur`, `blur_clean ↔ blur_blur`).
- **RQ3 (chi phí online T4 batch 1)**: Dùng ngưỡng 10% khóa trên `dev_cal` sạch để đo tỷ lệ đúng kịp ở Mốc 0 / Mốc 15, số lượt CNN/biển và thời gian xử lý (tách khỏi khoảng chờ giữa khung).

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

# Giữ tương thích luồng benchmark cũ
PYTHONPATH=src python -m voi.run --data /duong/dan/gtsrb --out results --device cpu
```

Cấu hình chuẩn nằm trong [configs/gtsrb.yaml](configs/gtsrb.yaml) (mục `proposal:`) và quy tắc chi tiết nằm trong [RULE_LOGIC.md](RULE_LOGIC.md).

## Đầu ra chính của phiên bản proposal

| Tệp trong `results_proposal/` | Nội dung |
|---|---|
| `manifest.csv`, `inventory_exclusions.csv`, `inventory_class_counts.csv`, `rare_class_exceptions.csv`, `protocol_lock.json` | Kiểm kê toàn bộ `Train.csv`, phân tách lý do loại (thiếu cặp / xung đột định danh / ROI lỗi / trùng nội dung ảnh), danh sách loại 261 biển pilot, 3 fold ngoài phân tầng và khóa giao thức |
| `pilot_replay/pilot_clean_k26.csv`, `pilot_tiebreak_replay.csv`, `pilot_pairwise_disagreement.csv` | Replay tách biệt trên tập pilot lịch sử với fit/cal sạch ở `k=26`, so sánh phá hòa cũ/mới và kiểm tra mốc sàng lọc ngân sách |
| `folds/fold_{0,1,2}/` & `fold_train_stats.csv`, `eta_estimate.json` | Checkpoint, cache logits theo `(frame, kiểu nhiễu)`, router và `fold_done.json` riêng từng fold; bảng VRAM, tốc độ epoch và dự toán ngân sách 10 giờ |
| `oof_tracks.parquet`, `alpha_selection.csv`, `rq1_clean_by_fold.csv`, `rq1_error_breakdown.csv`, `rq1_fold_contrasts.csv`, `rq1_roi_vs_confidence_overlap.csv`, `rq1_budget_sensitivity_contrasts.csv` | Dự đoán ngoài mẫu từng track (`p0`, `p15`, `pf`, `gain`, điểm 10 router, khóa phá hòa vô danh), bảng chọn `alpha` trên `dev_cal` sạch, phân rã sửa/làm sai (gồm cặp `g1_roi` vs `confidence`), bảng chênh lệch từng fold, chồng lấp `Ridge + ROI` vs `Confidence` và độ nhạy theo quota 5%/10%/25% |
| `table1_data_split.csv`, `table2_clean_accuracy.csv`, `figure1_dual_oracle_bounds.png`, `figure2_timely_accuracy_cost.png`, `proposal_summary.md` | Bảng 1 dữ liệu/split, Bảng 2 accuracy sạch gộp theo số biển, Hình 1 hai cận Oracle RQ2, Hình 2 tỷ lệ đúng kịp & chi phí online RQ3, kèm báo cáo tóm tắt |
| `oof_bootstrap_contrasts.csv`, `rq2_dual_oracle.csv`, `rq2_dual_oracle_bootstrap.csv`, `appendix_robustness_shift.csv`, `appendix_sensitivity_budgets.csv`, `appendix_rq3_online_cost.csv` | Bootstrap 10.000 mẫu phân tầng theo fold (CI cố định + độ nhạy xếp lại top-k + Holm cho họ phụ), kiểm tra độ bền 3 Gaussian / 2 motion, độ nhạy 5%/10%/25% và log online chi tiết |
