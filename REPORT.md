# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), dùng cùng một weight cho mọi vòng. Cấu hình mặc định của notebook: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh, 99 box: `car` 80, `truck` 9, `pedestrian` 10. 4 ảnh test không có vật nào đạt tiêu chí (d19_035, d19_068, d19_139, d19_267), chủ yếu vì xe ở xa, cao dưới 16 px.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng `al.py init --seed 42`. Lệnh này lấy ảnh lần lượt từ từng đoạn ghi trong pool, các ảnh cách nhau ít nhất 3 giây. Kết quả là 20 ảnh trải đều 7 đoạn ghi (R01, R02, R03, R07, R08, R09: mỗi đoạn 3 ảnh; R10: 2 ảnh), có cả nắng gắt, ngược sáng, bóng râm, phố đông xe và đường vắng. Tôi giữ nguyên danh sách gợi ý để tập train đầu đa dạng tình huống và không thiên về một đoạn ghi. Danh sách có 4 ảnh không có vật đạt tiêu chí (d19_039, d19_155, d19_195, d19_278). Tôi vẫn giữ các ảnh này làm mẫu âm (đường vắng, lóa nắng). Vòng 0 có 44 box: `car` 32, `truck` 7, `pedestrian` 5.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):
  - Quy trình: dùng detector COCO đề xuất box trước, sau đó soát từng ảnh theo guideline (phóng to, sửa lớp, xóa box sai, thêm vật bị sót).
  - Vật cao khoảng 15 px (sát ngưỡng) thì bỏ, để ngưỡng 16 px được áp dụng nhất quán. Ví dụ: xe trắng ở d19_145 và d19_035, hàng xe đỗ bên trái d19_116, xe xa ở d19_180.
  - Pickup thùng thấp chuẩn, kể cả có giá nóc hoặc đang kéo rơ-moóc, gán `car`: d19_037, d19_220, d19_084, d19_184, d19_212. Riêng rơ-moóc không gán.
  - Xe có thùng hoặc thiết bị chuyên dụng gán `truck`: xe tải dịch vụ có thùng đồ nghề (d19_070, d19_272), xe camper hoặc nhà di động (d19_272), xe thùng lưới chở đồ làm vườn (d19_007, d19_047), xe công trình gắn bảng mũi tên (d19_137). Với đầu kéo, chỉ box phần xe kéo (d19_168).
  - Người lái trong xe (d19_037), người đang đạp xe (d19_253), xe buýt hoặc shuttle (d19_084, d19_184) không gán.
  - Vật tối, mờ, không chắc là gì thì bỏ: mép trái d19_024, vật trắng sau cây d19_115, xe trong bóng cây d19_170, mảng tối d19_156. Xe nhìn thấy trên kính tòa nhà (d19_170) coi là phản chiếu và bỏ.
  - Người đứng sau xe, chỉ thấy phần thân trên, vẫn gán phần nhìn thấy (d19_266).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

…

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | … | … | … |
| round2 | … | … | … |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) …
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? …
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) …
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? …

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? …
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? …
