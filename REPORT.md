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
  - Vòng 1–2 (soát pre-label): xe thùng lưới chở đồ làm vườn vẫn gán `truck` như vòng 0. Box bắt đầu từ đỉnh khung lưới, không kéo lên cột đèn hoặc tán cây phía trên (d19_051, d19_075, d19_228, d19_191, d19_286, d19_071, d19_279). Nếu model vẽ cả `car` lẫn `truck` trên xe này thì giữ một box `truck` (d19_071, d19_286).
  - Xe cứu hộ sàn phẳng: một box `truck` ôm cả cabin và sàn (d19_238). Van chở hàng thân kín có logo, chỉ có kính ở cabin, gán `truck` (d19_008). Pickup có giá chở thang vẫn gán `car` (d19_129).
  - Ảnh ngược sáng hoặc tối (d19_129, d19_193): tăng sáng khi soát. Chỉ gán khi thấy rõ hình xe, ví dụ đầu xe tải lớn ở mép trái d19_129 hoặc xe tải thùng ở xa d19_193.
  - Vật cao khoảng 13–15 px vẫn bỏ: pickup trắng d19_188, xe tối, người đi bộ và xe trắng ở xa trong d19_117, SUV trắng d19_193. Mảnh xe rộng dưới 10 px ở mép ảnh (d19_237) và mảng sáng không rõ hình ở mép phải (d19_012) cũng bỏ.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.698 | 0.806 | 0.798 | 0.802 | 0.889 | 0.387 | 0.819 |
| round0 | 20 | 0.735 | 0.814 | 0.798 | 0.806 | 0.907 | 0.572 | 0.727 |
| round1 | 35 | 0.762 | 0.798 | 0.838 | 0.818 | 0.931 | 0.600 | 0.754 |
| round2 | 50 | 0.762 | 0.787 | 0.859 | 0.821 | 0.939 | 0.645 | 0.703 |

Số TP/FP/FN theo lớp ở conf ≥ 0,25 (từ `metrics.json`):

| Model | car TP/FP/FN | truck TP/FP/FN | pedestrian TP/FP/FN |
|---|---|---|---|
| baseline | 66 / 9 / 14 | 6 / 9 / 3 | 7 / 1 / 3 |
| round0 | 70 / 7 / 10 | 5 / 9 / 4 | 4 / 2 / 6 |
| round1 | 73 / 14 / 7 | 5 / 5 / 4 | 5 / 2 / 5 |
| round2 | 74 / 13 / 6 | 6 / 8 / 3 | 5 / 2 / 5 |

Mọi vòng dùng cùng `yolo26n.pt`, 50 epoch, ảnh 640, `freeze=23`, seed 19. Tôi chạy `tools/train.py` trên GPU của máy (RTX 4050, ultralytics 8.4.215, torch 2.11.0+cu128) thay cho Colab. Sau mỗi lượt train, tôi nhập ZIP bằng `al.py unpack`.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 15 / 2 / 8 / 5 (72 box gợi ý → 75 box sau soát) | d19_188 (0,897): nhiều xe ở xa cao sát ngưỡng 16 px, pickup trắng chỉ cao 15 px. d19_097 (0,889): ngược sáng lúc hoàng hôn, xe che nhau. d19_075 (0,877): model vẽ cả `car` và `truck` lên pickup và xe tải thùng, thêm một box trên kính cabin pickup. |
| round2 | 15 / 15 | 37 / 3 / 3 / 6 / 3 (46 box gợi ý → 49 box sau soát) | d19_032 (0,816): ngược sáng, hai người đi bộ nhỏ, model chỉ thấy một người. d19_117 (0,736): nhiều xe ở xa cao 14–17 px. d19_071 (0,579): xe thùng lưới nhận cả `car` lẫn `truck` trên cùng vật. d19_048 và d19_061 (0,500): model không ra box nào, sau soát cả hai đều không có vật đạt ngưỡng. |

Tôi dừng sau vòng 2. Model đã sinh sẵn `selections/round3.txt` (15 ảnh) và `prelabels/round3.xml`, nhưng tôi chưa gán vòng 3.

## 4. Phân tích

- **So sánh model sau train với baseline COCO.** mAP50 tăng từ 0,698 lên 0,735 (round0), 0,762 (round1) và giữ 0,762 ở round2 (0,7617 → 0,7625). Recall tăng từ 0,798 lên 0,859, còn precision giảm nhẹ từ 0,806 xuống 0,787. Theo lớp: `car` 0,889 → 0,939 (FN từ 14 xuống 6), `truck` 0,387 → 0,645, `pedestrian` 0,819 → 0,703.
- **Lớp cải thiện nhiều nhất là `truck` (+0,258 AP50), lớp kém nhất là `pedestrian` (giảm 0,116).** Lớp `truck` của COCO gộp cả pickup, còn guideline gán pickup là `car`. Baseline vì vậy nhận pickup thành `truck` với độ tin cậy cao: d19_037 (`truck` 0,89, IoU 0,97 với nhãn `car`), d19_084 (0,67), d19_184 (0,77), d19_220 (0,67). Sau khi train trên nhãn của tôi, các pickup này được nhận là `car`, nên vừa giảm FP của `truck` xếp hạng cao vừa tăng TP của `car`. Với `pedestrian`, tập train chỉ có 13 box người so với 132 box `car` và 23 box `truck` (tính cả ba vòng). Với `freeze=23`, chỉ đầu phát hiện được train, nên đầu phân loại bị kéo về phía xe và mất bớt tri thức `person` của COCO. Lớp này chỉ có 10 box test, nên thêm hoặc mất một người đã làm recall đổi 0,1.
- **Lỗi theo ID ảnh (round2).**
  - *Bỏ sót:* d19_272, `truck` [342,121,383,166] là một xe camper màu trắng. Không phase nào phát hiện được xe này. Xe camper thứ hai [58,130,120,163] bị nhận thành `car` 0,48. Giả thuyết: pool không có xe camper hay nhà di động nào, nên model coi khối thân trắng có cửa sổ là van chở người (`car`) hoặc bỏ qua. Một ví dụ khác là d19_266, người đứng sau xe [278,145,299,190] chỉ thấy thân trên. Model bỏ sót người này ở mọi phase vì tập train gần như không có người bị che một phần.
  - *Nhận nhầm:* d19_267 không có vật nào trong nhãn test, nhưng model nhận nhóm thùng rác có bánh xe [384,152,453,212] là `truck`. Độ tin cậy tăng dần qua các phase: 0,26 (baseline), 0,43 (round0), 0,54 (round1), 0,79 (round2). Giả thuyết: vòng 1–2 thêm nhiều ảnh xe thùng lưới nhìn từ phía sau (một khối tối hình hộp có bánh nhỏ, gán `truck`). Model học "khối tối hình hộp có bánh" là `truck`, trong khi tập train không có mẫu âm như thùng rác. Một ví dụ khác là d19_253: người đang đạp xe [440,123,466,180] bị nhận là `pedestrian` 0,74, dù guideline loại người đạp xe. Model kế thừa lớp `person` của COCO và không có mẫu người đạp xe để học bỏ qua.
- **Ảnh model chọn khác ảnh tôi tự chọn ở vòng 0.** Vòng 0 trải đều 7 đoạn ghi, trung bình 2,2 box/ảnh, có 4 ảnh trống. Model chọn ảnh đông hơn và khó hơn. Vòng 1 có 5,0 box/ảnh và dồn vào R07 (6/15 ảnh) cùng R03 (4/15), toàn cảnh xe che nhau, ngược sáng và nhầm `car`/`truck`. Có 3 ảnh gần như cùng một cảnh xe thùng lưới (d19_051, d19_075, d19_228, cách nhau 4–7 giây), nên quy tắc 3 giây chưa đủ để tránh trùng nội dung. Vòng 2 có 3,3 box/ảnh, gồm 2 ảnh trống theo quy tắc điểm 0,5 và nhiều ảnh ngược sáng (d19_012, d19_129, d19_133, d19_193). Pre-label tốt dần: vòng 1 tôi phải chỉnh, đổi lớp hoặc xóa 22/72 box gợi ý (31%) và thêm 8 box. Vòng 2 chỉ phải sửa 9/46 box (20%) và thêm 6 box. Trong đó có xe tải thùng ngay trước xe ghi hình ở d19_133 mà model bỏ sót hoàn toàn. Mức tăng mAP lại chững ở round2. Active learning giúp nhanh ở lớp `car`/`truck`, nhưng các ảnh bất định không chứa thêm người đi bộ (vòng 2 chỉ có 3 box `pedestrian`), nên lớp yếu nhất không được cải thiện.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test nhỏ và khác đoạn ghi với pool.** 30 ảnh test lấy từ ba đoạn ghi R04, R05, R06, không đoạn nào có trong pool (R01–R03, R07–R10). Phép đo vì vậy cho biết model khái quát sang đoạn đường mới, nhưng mỗi lớp hiếm có rất ít mẫu: `truck` 9 box, `pedestrian` 10 box. Một box đổi kết quả làm recall của lớp đổi 0,10–0,11, nên chênh lệch round1 → round2 (0,7617 → 0,7625) nằm trong mức nhiễu. Nhiều lỗi tập trung ở vài ảnh đặc thù (xe camper ở d19_272, nhóm người ở d19_266), nên kết quả theo lớp phản ánh vài cảnh này nhiều hơn phân bố chung. Mỗi phase chỉ train một lần với một seed, nên tôi chưa đo được độ dao động giữa các lần train.
- **Dừng ở vòng 2.** Tôi đã hoàn thành đủ hai vòng active learning theo đề, và mAP đã chững giữa round1 và round2. Nếu có thêm hai giờ, tôi sẽ: (1) gán vòng 3 theo danh sách model đã chọn (15 ảnh trong `selections/round3.txt`); (2) ghi nhận việc thiếu mẫu âm (thùng rác, người đạp xe) và thiếu xe camper trong pool là giới hạn của dữ liệu, không chọn tay ảnh ngoài danh sách model; (3) train lại mỗi vòng với 2–3 seed để biết chênh lệch mAP nào là thật; (4) thử cấu hình ít đóng băng hơn (`freeze` nhỏ hơn) trong một thí nghiệm riêng, chọn cấu hình bằng tập train thay vì điểm test.
