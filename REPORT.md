# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định trên toàn bộ các phase: `baseline`, `round0`, `round1` và `round2`).
- **Số ảnh test và số box theo từng lớp:** Bộ test gồm **30 ảnh** với tổng cộng **94 box** chuẩn (`car`: **77**, `truck`: **7**, `pedestrian`: **10**).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh `python tools/al.py init --seed 42` để lấy mẫu 20 ảnh khởi điểm theo seed cố định (`seed = 42`). Lý do là ở vòng 0 mô hình chưa được tinh chỉnh trên dữ liệu miền mục tiêu nên chưa có điểm bất định (`scores.csv`); việc chọn theo seed cố định đảm bảo tính tái lập của thí nghiệm, tránh thiên lệch chủ quan của người gán và tạo tập nền đa dạng cho vòng huấn luyện đầu tiên.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - **Ngưỡng kích thước cận biên 16 px:** Với các phương tiện ở xa có chiều cao nằm sát ngưỡng `16 px` trên ảnh `480 × 300` (ví dụ `d19_024.jpg`, `d19_035.jpg`, `d19_068.jpg`), kiểm tra trực tiếp cảnh báo viền cam đứt nét của editor; giữ lại box nếu chiều cao đạt từ `16 px` trở lên và nhìn rõ hình dạng xe, xóa bỏ toàn bộ box thấp hơn ngưỡng.
  - **Che khuất bởi tán cây và dãy xe đỗ nối tiếp:** Chỉ kéo box ôm sát phần thân xe thực sự nhìn thấy, không đoán phần đầu/đuôi khuất hẳn trong bụi cây (ví dụ `d19_042.jpg` và xe đỗ rìa phải); với dãy xe đỗ dọc vỉa hè, chỉ tách box cho từng xe còn phân biệt được ranh giới và cao $\ge 16\text{ px}$, bỏ qua cụm xe ở xa đã hòa thành một khối mờ.
  - **Loại trừ phương tiện ngoài phạm vi & vật thể nền:** Bỏ hẳn xe buýt, shuttle bus, rơ-moóc và dải nắp capo tối màu sát đáy ảnh ghi hình; phân tách chặt chẽ xe bán tải thùng thấp (`car`) với xe tải thùng chuyên dụng/van giao hàng thân kín không cửa kính bên (`truck`).

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.627 | 0.745 | 0.777 | 0.760 | 0.796 | 0.346 | 0.741 |
| round0 | 20 | 0.756 | 0.802 | 0.734 | 0.767 | 0.836 | 0.651 | 0.781 |
| round1 | 35 | 0.719 | 0.765 | 0.830 | 0.796 | 0.839 | 0.544 | 0.773 |
| round2 | 50 | 0.708 | 0.755 | 0.851 | 0.800 | 0.865 | 0.485 | 0.775 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 38 / 15 / 4 / 12 / 12 | `d19_097.jpg` (model tạo hai box đè lên cùng một đối tượng với IoU > 0,90 do phân vân về biên bao và lớp phương tiện), cùng các ảnh `d19_051.jpg`, `d19_089.jpg`, `d19_204.jpg` có nhiều xe kích thước nhỏ cận ngưỡng 16 px, xe đỗ nối tiếp và xe van/pickup dễ nhầm giữa `car` và `truck`. |
| round2 | 15 / 15 | 29 / 11 / 1 / 11 / 6 | `d19_017.jpg`, `d19_019.jpg` (xuất hiện box chồng lấn IoU > 0,90 do một phương tiện kích hoạt đồng thời hai khung dự đoán hoặc hai lớp `car`/`truck` có độ tin cậy xấp xỉ nhau), cùng chuỗi khung hình `d19_008.jpg`, `d19_012.jpg`, `d19_015.jpg` chứa đối tượng bị che khuất một phần và nằm trong vùng bóng râm. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Model `baseline` (`yolo26n.pt` chưa huấn luyện trên miền dữ liệu bài lab) chỉ đạt `mAP50 = 0.627` và `F1 = 0.760` do quy ước nhãn COCO khác với `GUIDELINE.md` (dễ gán nhầm xe buýt, xe tải nhẹ và không lọc ngưỡng chiều cao 16 px), khiến lớp `truck` chỉ đạt `AP50 = 0.346` (`10` FP trên `7` GT). Ngay sau `round0` (20 ảnh), `mAP50` tăng mạnh lên `0.756` (+0.129) và `AP50 truck` tăng gần gấp đôi lên `0.651`. Qua `round1` (35 ảnh) và `round2` (50 ảnh), khả năng bao phủ đối tượng cải thiện rõ rệt: **Recall** tăng liên tục từ `0.734` lên `0.851` và **F1** tổng thể tăng đều từ `0.760` (`baseline`) lên `0.800` (`round2`), riêng `AP50 car` tăng bền vững qua từng vòng đạt `0.865`. Tuy nhiên, `mAP50` giảm nhẹ từ `0.756` xuống `0.708` do `AP50 truck` biến động giảm khi số mẫu `truck` trong bộ test rất ít.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** Lớp **`car`**, với `AP50` tăng đều qua cả 3 vòng (`0.796` $\rightarrow$ `0.836` $\rightarrow$ `0.839` $\rightarrow$ `0.865`), số dự đoán đúng tăng từ `62/77` lên `69/77` (`Recall = 89.6%`, `F1 = 0.868`). Nguyên nhân là `car` chiếm tỷ trọng lớn nhất trong dữ liệu (`77/94` GT boxes ở tập test), giúp mô hình hội tụ tốt về đặc trưng hình dáng và biên kích thước $\ge 16\text{ px}$.
  - **Kém nhất:** Lớp **`truck`**, chỉ đạt `AP50 = 0.485` và `F1 = 0.400` ở `round2` (`TP = 4`, `FP = 9`, `FN = 3`). Nguyên nhân do: (1) mất cân bằng lớp nghiêm trọng (bộ test chỉ có đúng `7` mẫu `truck`, nên chỉ cần phát sinh thêm 2–3 dự đoán nhầm từ xe van/pickup/bus là Precision tụt xuống `0.308` và kéo AP50 giảm sâu); (2) ở độ phân giải nhỏ `480 × 300`, ranh giới thị giác giữa van chở người (`car`) với van chở hàng thân kín (`truck`) hoặc pickup có thùng cao rất dễ nhầm lẫn.
- **Lỗi theo ID ảnh (từ `results/round2/test_predictions.csv`):**
  - **Ví dụ nhận nhầm (FP):** Trên ảnh **`d19_084.jpg`**, model dự đoán trùng hai nhãn `car` (`conf = 0.4692`) và `truck` (`conf = 0.2670`) cho cùng một phương tiện ở vùng `(131.3, 124.5, 226.6, 213.6)`, đồng thời bắt nhầm thêm một `truck` sát mép trái `(2.1, 57.8, 102.5, 213.5)` (`conf = 0.2501`); hiện tượng gán song song `car` và `truck` lên cùng một xe cũng lặp lại ở **`d19_184.jpg`** và **`d19_220.jpg`**. *Giả thuyết:* Các mẫu xe SUV cỡ lớn, van hoặc xe tải nhẹ có đặc trưng trung gian khiến cả hai đầu ra lớp đều vượt ngưỡng `0.25` và không bị loại bỏ bởi NMS theo từng lớp riêng lẻ.
  - **Ví dụ bỏ sót (FN):** Trên ảnh **`d19_042.jpg`**, model chỉ nhận diện được chiếc `car` bên trái (`conf = 0.6779`) và `pedestrian` trên vỉa hè (`conf = 0.2729`), nhưng **bỏ sót hoàn toàn chiếc `truck` thùng trắng ở làn giữa**. *Giả thuyết:* Chiếc xe tải thùng trắng nằm ở khoảng cách trung bình, phần đầu xe bị che một phần và có màu sáng hòa vào nền trời/cây phía sau nên điểm tin cậy rơi xuống dưới ngưỡng đánh giá hoặc khung dự đoán lệch IoU < 0,50.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - **Vòng 0 (20 ảnh chọn theo `seed 42`):** Phân bố ngẫu nhiên trên toàn tập, bao gồm nhiều khung hình đường thoáng, ít xe hoặc đối tượng tách rời dễ nhận diện.
  - **Vòng 1 và Vòng 2 (mỗi vòng 15 ảnh do Active Learning chọn):** Tập trung vào các khung hình có độ bất định cao: mật độ phương tiện dày đặc hơn (trung bình ~4,6 box/ảnh ở vòng 1), xuất hiện nhiều chuỗi khung hình liên tiếp cùng một đoạn đường phức tạp (như cụm `d19_008.jpg`, `d19_012.jpg`, `d19_015.jpg`, `d19_017.jpg`, `d19_019.jpg`), nhiều xe đỗ chồng lớp, đối tượng trong bóng râm và các phương tiện nằm ở ranh giới giữa `car` và `truck`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Quy mô bộ test nhỏ (`30` ảnh trích từ `3` đoạn video) khiến độ biến thiên thống kê lớn: lớp `truck` chỉ có `7` mẫu và `pedestrian` chỉ có `10` mẫu. Vì `mAP50` lấy trung bình cộng không trọng số của cả 3 lớp, chỉ một vài lỗi dự đoán trên `truck` cũng làm `mAP50` toàn cục giảm đáng kể dù `F1` và `Recall` chung của mô hình thực tế vẫn tăng tiến đều qua từng vòng. Bên cạnh đó, các khung hình lấy từ cùng 3 đoạn ghi có sự tương đồng cao về bối cảnh đường phố và điều kiện ánh sáng ban ngày, chưa phản ánh đầy đủ khả năng tổng quát hóa sang thời tiết xấu hoặc ban đêm.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Lý do dừng ở `round2`:** Sau `round2` (tổng cộng `50` ảnh train), quy trình đã hoàn tất đầy đủ 3 mốc huấn luyện, `F1` đạt mức cao nhất (`0.800`), `Recall` đạt `0.851`, `AP50 car` đạt `0.865`, đồng thời chi phí chỉnh sửa nhãn giảm rõ rệt so với vòng 1 (số box xóa giảm từ `12` xuống `6`, số box đổi lớp giảm từ `4` xuống `1`).
  - **Nếu có thêm hai giờ:** Tôi sẽ (1) bổ sung dữ liệu có mục tiêu cho lớp `truck` và các mẫu âm tính khó (`xe buýt`, `pickup`, `van`) thông qua vòng 3 để khắc phục hiện tượng tụt `AP50 truck`; (2) áp dụng hậu xử lý **class-agnostic NMS** nhằm loại bỏ tình trạng một phương tiện bị dự đoán trùng cả hai nhãn `car` và `truck` cùng lúc; và (3) thử nghiệm backbone lớn hơn (`yolo26s.pt`) để cải thiện khả năng phân biệt chi tiết ở ảnh độ phân giải thấp `480 × 300`.