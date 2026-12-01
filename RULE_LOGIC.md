# Quy tắc quyết định và cách kiểm chứng

## Dữ liệu và backbone

- Đọc nhãn và đường dẫn từ `Train.csv`. Tên ảnh chứa bộ ba class, track và frame. Khóa track ghép class với track bằng định dạng cố định. Mỗi track phải có đúng một Frame-0 và một Frame-15. Loader đối chiếu nhãn CSV, tên file và thư mục lớp.
- Chia train/dev/eval theo track trong từng lớp. Tất cả seed dùng cùng manifest. Khi truyền manifest cũ, giữ tập track, thứ tự và split của nó sau khi đối chiếu từng cặp với CSV. Tập Test chính thức trên Kaggle chỉ có ảnh rời. Evaluation ở đây dùng những track được giữ riêng từ Train.
- Resize toàn ảnh về 96×96 theo mặc định, chuẩn hóa ImageNet, ResNet18 có 43 đầu ra. Fine-tune trên hai frame sạch của track train. Checkpoint bên ngoài phải là dictionary torch gồm `state_dict` và `meta`. Hàm `checkpoint_meta()` trong `src/voi/backbone.py` định nghĩa các trường architecture, classes, split_sha, seed, crop, image_size, normalize_mean, normalize_std và fusion. Checkpoint sinh trong `cache/<seed>/` có thể chép nguyên file sang `seed-<seed>.pt`.
- Cache logits batch 1 theo frame và kiểu ảnh. Gaussian blur được áp dụng sau resize để ghép bốn điều kiện sạch/mờ trên hai frame. Motion blur ngang chỉ dùng cho OOD trên Frame-0. Khóa cache gồm cấu hình, manifest, nội dung ảnh, mã nguồn, seed, SHA checkpoint, runtime và phiên bản corruption. Mọi kết quả phải dùng cùng identity khi resume.

## Hai quyết định trên một track

1. Đọc Frame-0 và tính logits. Vector rẻ `x` gồm `u = 1 − max(p)`, khoảng cách hai xác suất lớn nhất và entropy, với `p = softmax(logits0)`.
2. Gate dự đoán giá trị mua từ `x` và áp ngưỡng đã khóa. Khi mua, tính `q` trên Frame-0 gồm độ lệch chuẩn độ sáng và độ lớn gradient trung bình ngang/dọc. Đây là ba đặc trưng chất lượng chọn cho bản triển khai này.
3. Router Ridge `g0(x)` hoặc `g1(x,q)` ước lượng lợi ích khi đọc thêm frame. Đọc Frame-15 khi giá trị dự đoán **lớn hơn** chi phí defer. Khi bằng ngưỡng, trả kết quả từ Frame-0.
4. Sau defer, chọn lớp có tổng hai logits lớn nhất, tương đương lấy trung bình logits. Khi exit, dùng lớp có logit lớn nhất của Frame-0. Nếu bằng logits, lấy chỉ số lớp nhỏ nhất.

## Nhãn học và hiệu chỉnh chi phí

Gọi `Δ = đúng(sau fusion) − đúng(Frame-0)`. Cả hai Ridge học mục tiêu Δ trên train. Với `d0, d1` là quyết định defer của hai router, nhãn giá trị mua là `v = (d1 − d0) × (Δ − c_defer)`. Mỗi nhãn huấn luyện gate được tạo bởi hai router đã loại toàn bộ bản sao của track đó khỏi fold fit. Scaler fit riêng trong mỗi fold. Ridge gate và MLP nhỏ học nhãn v ngoài fold. Cuối cùng fit lại hai router trên toàn train.

Đo chi phí trên cùng track train bằng batch 1. Ba lượt base/gate/quality dùng cùng lịch defer, hai lượt exit/defer đo phần tăng thêm khi đọc Frame-15. Mỗi track dùng thứ tự biến thể ngẫu nhiên có seed. Phí từng thành phần bằng trung vị chênh lệch ghép cặp, chặn dưới ở 0. Hệ số YAML `cost_per_ms` đổi mili giây sang đơn vị utility. Chi phí gate là phép ước lượng bằng một Scaler + Ridge có cùng kích thước đầu vào. Utility báo cáo trừ phí gate ước lượng cho gate/MLP, phí chất lượng khi mua và phí Frame-15 khi defer. RQ2 dùng thời gian online đo trực tiếp cho từng chính sách.

## Khóa chính sách trên dev

- Ngân sách mặc định tối đa 25% **lượt track–điều kiện trên dev**. Gate lấy các điểm giá trị cao nhất vượt phí chất lượng trong ngân sách. Các baseline single/window và MLP dùng số lượt mua dev của gate làm trần. `g0` luôn bỏ qua chất lượng và `g1` luôn mua để làm mốc tham chiếu.
- Single mua khi confidence dưới hoặc bằng ngưỡng. Window mua khi khoảng cách từ confidence tới tâm cửa sổ nhỏ hơn hoặc bằng bán kính. Chọn tâm trong 21 phân vị dev để tối đa tổng `v − c_quality` trên các lượt mua. Adapter gọi trực tiếp hai hàm upstream ở commit trong `SOURCES.lock`.
- Khi điểm bằng ngưỡng, ưu tiên track ID theo thứ tự từ điển. Những lượt có cùng điểm và cùng ID được giữ thành khối. Nếu khối cuối vượt ngân sách, bỏ cả khối. Chính sách online dùng điểm của track hiện tại và quy tắc tie đã khóa, nên không cần nhìn các track eval khác.
- Oracle dev biết nhãn thật và hai quyết định. Dưới cùng trần mua đã cấu hình, oracle accuracy chọn các chuyển đổi có ích cho accuracy so với g0. Oracle utility chọn các `v − c_quality` dương cao nhất. Khi trần cải thiện accuracy nhỏ hơn 1 điểm phần trăm, hoàn tất RQ1/RQ2 cho các điều kiện chính của seed hiện tại rồi dừng mở rộng.

## Đo online và xuất báo cáo

Chạy lại từ đường dẫn ảnh gốc cho từng policy và track, đảo thứ tự có seed. Đồng bộ CUDA ở hai đầu thời gian đo. Đồng hồ gồm đọc/giải mã ảnh, corruption, chuyển tensor, copy, backbone và mọi nhánh thực sự chạy. Warm-up đứng ngoài số đo. Hệ điều hành có thể giữ cache file giữa các lượt. Đây là latency xử lý batch 1, chưa bao gồm thời gian vật lý chờ camera chụp Frame-15.

Sau mỗi lượt, đối chiếu acquire, defer và lớp dự đoán với replay từ cache. Bộ đếm tại nơi thực hiện kiểm tra `n_read15 == n_defer` và `n_quality == n_acquire`. Một sai khác sẽ dừng phép đo. Các cột g0, g1 và v trong log là giá trị kiểm toán offline, kể cả khi policy bỏ qua chất lượng.

Bootstrap ghép cặp theo track cho hiệu **gate trừ policy** trong từng seed và điều kiện. Cột nhạy bỏ một track đánh dấu khi dấu hiệu accuracy đổi hoặc về 0 sau khi bỏ một track. Khi không mua track nào, trung bình v trên các track đã mua để trống. Báo cáo cập nhật sau mỗi điều kiện hoàn chỉnh, dùng các phần kết quả đã lưu khi resume.
