# SCRIPT 1 — PHẦN 1: TỔNG QUAN BÀI TOÁN & PHƯƠNG PHÁP (SLIDE 1–4)

> **Phạm vi:** `00:00–04:45` (**4 phút 45 giây** — yêu cầu đề bài: 4–6 phút)  
> **Tài liệu chiếu trên màn hình:** 4 trang đầu của [slides/main.tex](file:///Users/cyhapun/Documents/Lập%20trình%20song%20song/Final/cuda-image-stitching/slides/main.tex) (`Group09_Slides.pdf`)  
> **Người trình bày:** 1 người nói xuyên suốt (xưng **`em`**, đại diện cho Nhóm 09)

---

### Slide 1 — Trang bìa (`00:00–00:35` | 35 giây)
* **Thao tác màn hình:** Chiếu toàn màn hình **Slide 1 (Trang bìa)** có tên đề tài, tên Nhóm 09 và danh sách 3 thành viên kèm MSSV. Giữ ổn định khi đọc lời chào.
* **Lời thoại:**
  > Kính chào thầy cô và các bạn. Hôm nay, em xin đại diện cho Nhóm 09 môn Lập trình song song trình bày đồ án cuối kỳ với đề tài: **Ghép ảnh panorama song song bằng CUDA**, được phát triển qua phiên bản tuần tự V0 và bảy phiên bản tối ưu trên GPU từ V1 đến V7.
  >
  > Nhóm gồm ba thành viên là Trương Quang Phát, Châu Huỳnh Phúc và Huỳnh Tấn Phước. Trong khoảng 24 phút tới, trước tiên em sẽ trình bày tổng quan bài toán, phương pháp và bộ dữ liệu trên 4 slide mở đầu, sau đó chuyển sang Google Colab để chạy trực tiếp từng bước trên notebook báo cáo, phân tích hiệu năng từng phiên bản và tổng kết các bài học rút ra.

---

### Slide 2 — Bài toán và pipeline 6 bước (`00:35–02:30` | 1 phút 55 giây)
* **Thao tác màn hình:** Chuyển sang **Slide 2 (`Bài toán và pipeline`)**. Rê chuột theo mũi tên từ hai ảnh `A`, `B` ở bên trái qua `P1 → P2 → P3`, hợp nhất sang `P4 → P5 → P6` rồi tới `Panorama`.
* **Lời thoại:**
  > Bắt đầu với bài toán đặt ra trên **Slide 2**: đầu vào là hai ảnh màu có vùng chồng lấp — ảnh A bên trái và ảnh B bên phải — mục tiêu là ghép chúng thành một bức ảnh panorama mở rộng liền mạch trong hệ tọa độ của ảnh A. Song song với việc chuyển toàn bộ thuật toán sang GPU CUDA để tăng tốc, yêu cầu bắt buộc là kết quả đầu ra trên GPU phải khớp chuẩn với bản chạy tuần tự trên CPU.
  >
  > Về mô hình hình học, nhóm sử dụng ma trận **Homography 3×3** ánh xạ từ ảnh B sang ảnh A, vì phép biến đổi phẳng xạ ảnh mô tả chính xác quan hệ giữa hai góc nhìn khi khung cảnh ở xa, gần phẳng hoặc khi máy ảnh xoay quanh tâm quang học.
  >
  > Toàn bộ quy trình ghép ảnh được chia thành **6 stage** giữ nguyên giữa CPU và GPU:
  > * **P1 – Tiền xử lý:** chuyển ảnh màu về ảnh xám theo chuẩn BT.601 và làm mờ nhẹ bằng bộ lọc 5×5 để giảm nhiễu trước khi dò điểm.
  > * **P2 – Tìm điểm góc:** dựng tháp ảnh 8 tầng tỉ lệ 1,2 để nhận diện đặc trưng đa kích thước, phát hiện góc bằng FAST-9, loại bỏ điểm trùng cục bộ rồi xếp hạng bằng độ đo Harris, giữ lại tối đa 2.000 điểm đại diện cho mỗi ảnh.
  > * **P3 – Tạo bộ mô tả:** tính hướng xoay chính theo trọng tâm độ sáng quanh mỗi điểm góc rồi sinh chuỗi mô tả nhị phân 256 bit bất biến xoay. Trên sơ đồ, ba bước P1 đến P3 được vẽ thành hai nhánh để thể hiện ảnh A và ảnh B xử lý độc lập; còn trong bản cài đặt hiện tại trên GPU, hai ảnh vẫn chạy nối tiếp nhau trên một luồng CUDA mặc định.
  > * **P4 – Ghép cặp đặc trưng:** so khớp các chuỗi nhị phân bằng khoảng cách Hamming theo hai láng giềng gần nhất, lọc bằng tỉ lệ 0,8 và kiểm tra tương hỗ hai chiều để giữ lại những cặp thật sự tin cậy.
  > * **P5 – Ước lượng Homography:** dùng phương pháp DLT chuẩn hóa kết hợp RANSAC chạy 2.000 giả thuyết để tìm ma trận biến đổi bền vững trước điểm nhiễu, sau đó tinh chỉnh lại trên toàn bộ các điểm đúng.
  > * **P6 – Biến đổi và hòa trộn:** dựng khung ảnh chung, chiếu ngược từng điểm ảnh kết quả về hai ảnh gốc bằng nội suy song tuyến tính và trộn mượt vùng giao nhau theo khoảng cách tới biên.

---

### Slide 3 — Lộ trình các phiên bản V0–V7 (`02:30–03:35` | 1 phút 05 giây)
* **Thao tác màn hình:** Chuyển sang **Slide 3 (`Các phiên bản`)**. Chỉ lần lượt từ dòng `V0`, `V1` xuống chuỗi `V2 → V7` và cột `Stage` chịu ảnh hưởng.
* **Lời thoại:**
  > Sang **Slide 3**, đây là kiến trúc tổng thể của 8 phiên bản mà nhóm đã hiện thực và kiểm chứng trên cùng một bộ tham số:
  > * **V0** là bản chạy tuần tự trên một luồng CPU, đóng vai trò là chuẩn đối chứng về cả độ chính xác lẫn mẫu số để tính tốc độ tăng tốc.
  > * **V1** đưa toàn bộ 6 bước lên GPU với cách cài đặt cơ bản trên bộ nhớ toàn cục.
  > * Từ **V2 đến V7**, điểm quan trọng nhất là nhóm **không chọn hướng tối ưu theo cảm tính**. Mỗi phiên bản đều kế thừa trọn vẹn các tối ưu trước đó và chỉ tập trung giải quyết đúng thành phần đang đứng hạng nhất trong báo cáo đo đạc của công cụ Nsight Systems ở bản liền trước: từ việc nén mảng góc trước khi sắp xếp ở **V2**, đổi tính Harris sang số nguyên ở **V3**, chuyển khâu trộn ảnh sang số thực 32-bit ở **V4**, tái sử dụng vùng nhớ bền và bộ nhớ ghim ở **V5**, giao một nhóm 32 luồng xử lý mỗi điểm góc ở **V6**, cho đến hợp tác hóa khâu chọn và tinh chỉnh RANSAC ở **V7**.

---

### Slide 4 — Bộ dữ liệu thực nghiệm (`03:35–04:45` | 1 phút 10 giây)
* **Thao tác màn hình:** Chuyển sang **Slide 4 (`Dữ liệu`)** hiển thị lưới 4 cặp ảnh. Chỉ chuột lần lượt 3 cặp chuẩn (Tòa F, VNG Campus, Cầu Phú Mỹ) rồi tách riêng cặp thứ 4 (Ký túc xá ĐHQG khu B ban đêm).
* **Lời thoại:**
  > Cuối Phần 1 ở **Slide 4**, đây là bộ dữ liệu gồm 4 cặp ảnh thực tế do nhóm tự chụp tại bốn địa điểm khác nhau. Ba cặp đầu là cảnh chuẩn ban ngày có nhiều chi tiết rõ ràng gồm Tòa F cơ sở 2, khuôn viên VNG và cầu Phú Mỹ; riêng cặp thứ tư chụp mặt đường ban đêm tại ký túc xá khu B là cặp thử thách để kiểm tra giới hạn của thuật toán trong điều kiện thiếu sáng và hoa văn lặp lại.
  >
  > Mỗi cặp ảnh được cắt khung 16:9 rồi chạy thử nghiệm ở đủ ba mức độ phân giải: **720p, 1080p và 4K** để đánh giá quy luật mở rộng hiệu năng. Có một điểm nhóm luôn làm rõ để đảm bảo tính trung thực: vì ảnh chụp gốc của ba cặp chuẩn nhỏ hơn 4K nên dữ liệu 4K ở ba cặp này là ảnh phóng to nội suy, chỉ riêng cặp ban đêm là ảnh 4K gốc tự nhiên.
  >
  > Vừa rồi là phần tổng quan bài toán, phương pháp và bộ dữ liệu trên slide. Ngay sau đây, em xin chuyển sang Google Colab để chạy trực tiếp từng bước trên file notebook báo cáo `Group09_Final.ipynb` và phân tích chi tiết các kết quả đo được.
