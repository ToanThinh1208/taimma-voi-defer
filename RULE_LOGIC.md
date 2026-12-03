# Quy tắc quyết định và giao thức thực nghiệm (Proposal TAIMMA GTSRB)

Tài liệu này mô tả giao thức chuẩn cho đề xuất *“Biển báo nào đáng được xem thêm một khung hình?”* (tham chiếu commit `054b63227295ec4118e7765836a35896b1d74fea` trên nhánh `main`), cùng các điểm tương thích ngược với luồng cũ (`--mode legacy`).

## 1. Kiểm kê dữ liệu, tách pilot và khóa 3 fold ngoài (`src/voi/data.py`)

- **Kiểm kê toàn bộ `Train.csv` (`inventory_tracks`)**: đọc tất cả dòng mà không dừng toàn cục khi gặp một cặp thiếu. Phân tách rõ từng loại trừ theo nhóm nguyên nhân:
  - `identity_conflict`: đường dẫn bất thường, `ClassId` không khớp tên file/thư mục cha, hoặc trùng frame trong CSV.
  - `invalid_roi`: tọa độ ROI không hữu hạn hoặc `Roi.X2 <= Roi.X1` / `Roi.Y2 <= Roi.Y1`.
  - `missing_pair`: thiếu Frame-0 hoặc Frame-15 trong CSV hoặc trên đĩa, hoặc ảnh không đọc được.
  - `duplicate_image_content`: trùng hash pixel RGB gốc (trước resize) của Frame-0 hoặc Frame-15 giữa các track.
- **Diện tích ROI & crop**: lưu `log_roi_area = log((X2 - X1) * (Y2 - Y1))` của Frame-0 với `roi_source = "train_csv_gt_bbox"`, cùng kích thước ảnh Frame-0 trước resize (`frame0_width`, `frame0_height`) và `log_crop_area = log(W * H)`. Ghi tương quan Pearson và Spearman giữa `log_roi_area` và `log_crop_area` trên tập toàn bộ hợp lệ, tập pilot và pool mới.
- **Loại tập pilot lịch sử (261 biển)**: lấy đúng các track có `split == "eval"` từ manifest lịch sử (`identify_pilot_tracks`) hoặc tái tạo theo commit/seed cũ kèm đối chiếu checksum `pilot_ids_sha` — tuyệt đối không chọn bừa lại 261 biển chỉ vì trùng số lượng. Loại thêm mọi track có nội dung ảnh trùng với pilot.
- **3 fold ngoài độc lập (`build_proposal_manifest`)**: chia toàn bộ pool hợp lệ còn lại thành 3 fold ngoài (`outer_fold` ∈ `{0, 1, 2}`) phân tầng theo `class_id` (lệch kích thước tổng ≤ 1, ví dụ 333/333/334 cho N = 1.000 cho quota `33/33/33`). Trong mỗi lượt `f`:
  - `fold_{f}_role == "test"` cho `outer_fold == f`.
  - 2 fold còn lại chia ~70% backbone (`backbone_train` + `backbone_val` theo `train_val_fraction = 0.15`), 15% `dev_fit` và 15% `dev_cal`.
  - Lớp hiếm (1–4 track ngoài test) được ưu tiên phủ ở `backbone_train`/`backbone_val` và mọi `(fold, class_id)` có vai trò bằng 0 được ghi công khai vào `rare_class_exceptions.csv` trước khi train hoặc xem kết quả.
- **Khóa phá hòa vô danh (`anonymous_tie_key`)**: mỗi track được cấp một chuỗi 16-hex cố định từ `HMAC-SHA256(tie_break_seed, track_id)`, độc lập hoàn toàn với lớp, thứ tự CSV và điểm số. Dùng chung khóa này trong `dev_cal`, đánh giá top-k offline (`fixed_budget.py`) và replay online (`policies.py`).

## 2. Bộ 10 router Frame-0 & mục tiêu học (`src/voi/routers.py`)

Từ Frame-0 (tách biệt hoàn toàn khỏi nhãn và Frame-15 qua `extract_frame0_features`), gọi `P = max_prob`, `M = margin` (chênh top-2), `H = norm_entropy = entropy / log(43)`, `A = log_roi_area`, `C = log_crop_area`, `z0` là logits Frame-0:

- **Đối chứng & chuẩn không học**:
  - `Random (kỳ vọng)`: kỳ vọng chọn đều `k` trong `N` biển.
  - `Confidence`: điểm ưu tiên `-P` (`1 - P` đồng hạng).
  - `Margin`: điểm ưu tiên `-M` (`1 - M` đồng hạng) — **đối thủ chính**.
  - `Max-logit chuẩn hóa`: `-max(z0) / max(||z0||_2, 1e-12)`.
- **7 biến thể Ridge (`StandardScaler` + `Ridge(alpha)` biên dịch thành `FastLinear`)** học đích `g = 1[Mean Fusion đúng] - 1[Frame-0 đúng] ∈ {-1, 0, +1}` trên `dev_fit` `clean_clean`:
  - `g0` (`Ridge xác suất`): `[P, M, H]`
  - `g1_roi` (`Ridge + ROI`): `[P, M, H, A]` — **ứng viên chính** (chỉ dùng hộp Frame-0, **không** tính Laplacian hay local contrast).
  - `ridge_roi_only` (`Ridge chỉ ROI`): `[A]`
  - `ridge_crop` (`Ridge + crop`): `[P, M, H, C]`
  - `ridge_no_p` (`Ridge bỏ P`): `[M, H]`
  - `ridge_no_m` (`Ridge bỏ M`): `[P, H]`
  - `ridge_no_h` (`Ridge bỏ H`): `[P, M]`
- Mỗi biến thể tự chọn riêng `alpha ∈ {0.1, 1.0, 10.0, 100.0}` bằng accuracy top-10% trên `dev_cal` `clean_clean` (quy tắc đồng hạng khóa cứng: chọn `alpha` nhỏ nhất).

## 3. Huấn luyện 3 fold và gắn danh tính cache (`src/voi/backbone.py`, `src/voi/proposal_pipeline.py`)

- Dùng chung kiến trúc `ResNet-18` (khởi tạo ImageNet, resize `64×64`, augmentation `RandomAffine` + `ColorJitter`, `label_smoothing = 0.05`, `AdamW`, `CosineAnnealingLR`, AMP trên CUDA, early stopping `patience = 8` trên `backbone_val` sạch, cùng `primary_seed = 17` cho cả 3 fold).
- Trên Kaggle T4×2, worker chạy song song 2 fold trên `cuda:0` và `cuda:1` rồi giao fold còn lại cho GPU rảnh; trên 1 GPU chạy tuần tự.
- Mọi `checkpoint.pt` và file `.npz` cache `(frame, corruption)` đều gắn chặt với `fold`, tập `train/val`, `row_order_sha`, `code_sha`, `config_sha`, `data_sha` và `protocol_lock_sha`; từ chối ngay nếu nạp nhầm fold hoặc artifact của tập pilot.
- Ghi `fold_done.json` chỉ sau khi xác minh đủ 6 tệp đầu ra của fold, cho phép resume an toàn nếu Kaggle hết giờ.

## 4. Đánh giá RQ1, RQ2, Bootstrap ngoài mẫu và RQ3 online (`src/voi/fixed_budget.py`, `src/voi/report.py`, `src/voi/policies.py`, `src/voi/benchmark.py`)

- **RQ1 (top-k cố định theo fold)**: đánh giá `k = round(0.10 · N_f)` trên ảnh sạch (tất cả 10 router + Random + Oracle), sensitivity `[5%, 10%, 25%]` trên sạch, và độ bền 4 router chính (`confidence`, `margin`, `g0`, `g1_roi`) trên 3 điều kiện Gaussian (`blur_clean`, `clean_blur`, `blur_blur`) + 2 motion (`motion_clean`, `clean_motion`). Kiểm tra bất biến `k=0`, `k=N`, `|only_A| == |only_B|`, `Δacc == (Σ g_onlyA - Σ g_onlyB)/N`, và bất biến khi hoán đổi nhãn/`Frame-15`.
- **RQ2 (hai cận Oracle)**: trên hai cặp cùng Frame-0 (`clean_clean ↔ clean_blur` và `blur_clean ↔ blur_blur`), kiểm tra đồng nhất F0, tính `Oracle riêng` (chọn `k` theo `g` từng trạng thái) và `Oracle chung` (chọn `k` theo `0.5*(g_A + g_B)`), đảm bảo `Oracle riêng >= Oracle chung >= router`.
- **Bootstrap ngoài mẫu (`paired_oof_bootstrap`, `paired_rq2_oracle_bootstrap`)**: gộp các fold **theo đúng số biển `N = Σ N_f`** (không lấy trung bình đều 3 fold nếu kích thước khác). Lấy 10.000 mẫu bootstrap phân tầng theo fold, dùng chung chỉ số mẫu qua mọi phương pháp và điều kiện.
  - CI chính giữ cố định quyết định top-k; báo thêm CI độ nhạy khi xếp lại top-k trong từng mẫu; hai Oracle luôn được chọn lại trong mỗi mẫu bootstrap.
  - Phép kiểm chính H1 (`g1_roi − Margin` trên `clean_clean` @ 10%) được hỗ trợ nếu cận dưới CI 95% `> 0`; đối chiếu riêng với mốc `+1 điểm %`. Họ tương phản phụ hiệu chỉnh theo `Holm–Bonferroni`.
- **RQ3 (replay online batch 1)**: dùng ngưỡng 10% khóa trên `dev_cal` sạch với cùng hàm chấm điểm và khóa phá hòa vô danh (đảm bảo parity 100% với replay offline cùng ngưỡng; không ép online tiêu đúng `k` trên tập test). So `F0 only`, `F15 only` (1 lượt CNN, 0% đúng kịp ở Mốc 0), `Always Both` (2 lượt CNN, 0% đúng kịp ở Mốc 0) với 4 router trên một GPU rảnh (không dùng lại latency của tập pilot).
