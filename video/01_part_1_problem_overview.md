# PART 1 SCRIPT – PROBLEM OVERVIEW AND APPROACH
**Khung giờ:** `00:00–04:45` (**4 phút 45 giây** — yêu cầu đề: 4–6 phút)  
**Số cảnh:** Scenes 1–5 | **Người trình bày:** `[TBD – Chưa gán]`

---

## Scene 1: Opening (`00:00–00:30` | 30 giây)
* **Visual / Screen:** Khung hình Mở đầu — Tên môn học `CSC14120 – Parallel Programming`, Group 09, tên đề tài `Panorama Image Stitching with CUDA (V0–V7)`, banner ảnh panorama `river_standard` (1080p V7 từ Notebook Cell `[85]`), danh sách 3 thành viên & MSSV.
* **Exact Action:** Mở toàn màn hình khung giới thiệu. Giữ ổn định 30 giây, đọc rõ ràng, dứt khoát.
* **On-screen Text:**
  * **CSC14120 – Parallel Programming**
  * Panorama Image Stitching with CUDA (V0–V7)
  * **Group 09:** `23120318` Trương Quang Phát | `23120329` Châu Huỳnh Phúc | `23120334` Huỳnh Tấn Phước
* **Full Narration:**
  > Xin chào thầy cô và các bạn. Chúng em là Nhóm 09 môn CSC14120 – Lập trình song song. Hôm nay nhóm xin trình bày đồ án cuối kỳ: **Ghép ảnh Panorama song song bằng CUDA** từ phiên bản tuần tự V0 đến V7. Nhóm gồm ba thành viên: Trương Quang Phát, Châu Huỳnh Phúc và Huỳnh Tấn Phước. Trong hơn 24 phút tới, chúng em sẽ đi qua tổng quan bài toán, demo chạy trực tiếp trên GPU, phân tích hiệu năng, tính đúng đắn và các tối ưu cốt lõi.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[0]`, Cell `[85]` (`river_standard` V7 1080p); `README.md:1-12`.
* **Transition:** Trước hết, hãy cùng nhìn vào bài toán đặt ra và mô hình hình học mà nhóm lựa chọn.

---

## Scene 2: Problem Statement (`00:30–01:20` | 50 giây)
* **Visual / Screen:** Khung hình Problem Statement — Cặp Input A, Input B của `school_standard` và kết quả Panorama V7 bên dưới (Cell `[85]`), kèm minh họa vùng chồng lấp (overlap) và lưới chiếu phối cảnh $H_{B\to A}$.
* **Exact Action:** Chuyển sang khung hình Problem Statement. Dùng con trỏ chuột khoanh vùng giao nhau giữa hai ảnh tòa F, sau đó chỉ vào hình thang biến đổi phối cảnh ở ảnh B trên panorama kết quả.
* **On-screen Text:**
  * **Problem:** 2 Overlapping RGB Images (A, B) → 1 Panorama
  * **Core Challenges:** 1. Robust correspondence matching | 2. Accurate alignment & seamless blending
  * **Model:** 3×3 Homography $H_{B \to A}$
* **Full Narration:**
  > Bài toán Panorama Image Stitching nhận đầu vào là hai ảnh RGB A bên trái và B bên phải cùng chụp một khung cảnh và có vùng chồng lấp. Đầu ra là một ảnh panorama mở rộng liền mạch trong hệ tọa độ của ảnh A. Thách thức cốt lõi nằm ở hai điểm: làm sao tìm được các cặp điểm tương ứng chính xác giữa hai góc nhìn khác nhau dù có biến đổi tỉ lệ hay phối cảnh, và làm sao căn chỉnh, hòa trộn chúng mượt mà trên một canvas chung. Về mô hình hình học, nhóm dùng ma trận **Homography 3×3** ánh xạ trực tiếp từ hệ tọa độ ảnh B sang ảnh A, vì phép biến đổi phẳng xạ ảnh mô tả chính xác quan hệ giữa hai ảnh khi cảnh gần phẳng hoặc khi máy ảnh xoay quanh tâm quang học.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[2]`, Cell `[85]` (`school_standard`, `building_standard`), Cell `[86]`; `geometry.h:67-70`.
* **Transition:** Mô hình này được thử nghiệm và đánh giá trên những dữ liệu nào? Hãy cùng xem bộ dataset của nhóm.

---

## Scene 3: Dataset (`01:20–02:05` | 45 giây)
* **Visual / Screen:** Khung hình Dataset — Ảnh A/B của 4 cặp từ Cell `[85]` (`school_standard`, `building_standard`, `river_standard`, `night_challenging`) + bảng thông số kích thước gốc & bảng `upscaled` từ Cell `[3]`.
* **Exact Action:** Chuyển sang khung hình Dataset. Highlight cột `Original size` và cột `4K upscaled = True` cho 3 cặp chuẩn; tách riêng hàng `night_challenging`.
* **On-screen Text:**
  * **4 Self-captured Pairs (16:9, LANCZOS):** `school_standard` (1920×1080 / 1429×804) | `building_standard` (1244×700 / 1296×729) | `river_standard` (1920×1080 / 1934×1088) | `night_challenging` (3840×2160 native)
  * **Note:** 4K on 3 standard pairs is LANCZOS-upscaled
* **Full Narration:**
  > Nhóm tự chụp 4 cặp ảnh tại 4 địa điểm khác nhau: 3 cặp chuẩn gồm *Tòa F ĐH KHTN* (`school_standard`), *VNG Campus* (`building_standard`), *Cầu Phú Mỹ* (`river_standard`), và 1 cặp thử thách là mặt đường ban đêm tại *KTX khu B* (`night_challenging`). Mỗi cặp được cắt khung 16:9 bằng `make_crops.py` rồi resize bằng bộ lọc **LANCZOS** về ba mức độ phân giải: 720p, 1080p và 4K. Một điểm cần minh bạch rõ: vì ảnh gốc của ba cặp chuẩn nhỏ hơn 4K, dữ liệu 4K của ba cặp này đều là **ảnh phóng upscale bằng LANCZOS** chứ không phải ảnh chụp gốc 4K; chỉ riêng `night_challenging` có ảnh nguồn 3840×2160 gốc, và cũng là cặp giúp nhóm kiểm thử giới hạn của thuật toán.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[2]`, Cell `[3]`, Cell `[85]`; `src/make_crops.py:16-32`; `src/final_support.py:337-350`.
* **Transition:** Tiếp theo là luồng xử lý 6 bước từ hai ảnh đầu vào đến kết quả panorama cuối cùng.

---

## Scene 4: Pipeline Overview (`02:05–03:20` | 1 phút 15 giây)
* **Visual / Screen:** Khung hình Pipeline Overview (P1–P6) — Sơ đồ khối phản ánh chính xác code (2 nhánh A, B đi tuần tự qua P1→P2→P3 trên default stream, rồi hợp nhất ở P4→P5→P6 → Panorama).
* **Exact Action:** Chuyển sang sơ đồ Pipeline P1–P6. Chỉ chuột lần lượt theo mũi tên từ nhánh A/B ở P1–P3 sang luồng chung ở P4–P6. Nhấn mạnh hộp ghi chú *"Sequential on default stream"*.
* **On-screen Text:**
  * **Pipeline P1–P6:**
  * P1 Preprocessing → P2 Keypoint → P3 Description *(A then B, sequential on default stream)*
  * → P4 Matching → P5 Homography → P6 Warp & Blend
* **Full Narration:**
  > Toàn bộ quy trình ghép ảnh được chia thành 6 stage từ P1 đến P6, giữ nguyên cấu trúc thuật toán giữa bản CPU và các bản GPU. **P1 – Preprocessing** chuyển ảnh RGB sang ảnh xám và làm mượt giảm nhiễu. **P2 – Keypoint Detection** xây tháp ảnh đa tỉ lệ, tìm các điểm góc nổi bật và giới hạn số lượng theo ngân sách. **P3 – Description** tính hướng chính và trích xuất bộ mô tả nhị phân 256-bit cho từng điểm. Lưu ý về mặt thực thi hiện tại: ở P1, P2 và P3, ảnh A và ảnh B được xử lý **nối tiếp nhau trên default CUDA stream**, không dùng hai stream song song đồng thời. Sau đó, dữ liệu hai ảnh hợp nhất ở **P4 – Feature Matching** để tìm các cặp tương ứng tin cậy. **P5 – Homography Estimation** ước lượng ma trận $H_{B\to A}$ và xác định khung canvas hợp lệ. Cuối cùng, **P6 – Warping & Blending** biến đổi ngược ảnh B sang hệ tọa độ A và trộn hai ảnh thành panorama.
* **Source / Evidence:** `src/pipeline.cpp:103-156`; `src/cuda_stitching.cu:787-855`; `Group09_Final.ipynb` Cell `[2]`.
* **Transition:** Vậy mỗi stage dùng thuật toán cụ thể nào và kiến trúc V0–V7 được tổ chức ra sao?

---

## Scene 5: Chosen Methods and Overall Architecture (`03:20–04:45` | 1 phút 25 giây)
* **Visual / Screen:** Khung hình Methods & V0–V7 Architecture — Bảng 6 stage + thuật toán/tham số (`params.h`) bên trái; sơ đồ tiến hóa V0 → V1 → V2..V7 bên phải.
* **Exact Action:** Chuyển sang khung hình Methods & V0–V7 Architecture. Lướt nhanh qua các tên thuật toán chuẩn từ P1 đến P6, rồi trỏ sang lộ trình V0–V7 bên phải.
* **On-screen Text:**
  * **Methods (`params.h`):** P1 BT.601 + Binomial 5×5 | P2 8-oct FAST-9 → 3×3 NMS → Harris 7×7 (≤2000 KPs) | P3 Centroid + rBRIEF 256b | P4 Hamming 2-NN, ratio < 0.8, cross-check | P5 Norm-DLT + 2000-iter RANSAC | P6 Inverse bilinear + analytic feather
  * **Versions:** V0 (CPU) → V1 (CUDA) → V2–V7
* **Full Narration:**
  > Trong từng stage, nhóm lựa chọn các phương pháp kinh điển thân thiện với GPU. P1 dùng công thức xám BT.601 fixed-point và lọc binomial 5×5. P2 dựng tháp 8 octave tỉ lệ 1.2, phát hiện góc bằng **FAST-9**, triệt tiêu cực đại cục bộ **NMS 3×3 trên điểm FAST**, rồi xếp hạng bằng **Harris 7×7** ($k=0.04$) theo quota từng octave tối đa 2.000 điểm/ảnh. P3 tính hướng **intensity-centroid** và **steered rBRIEF 256-bit**. P4 dùng khoảng cách Hamming **2-NN**, **ratio test `< 0.8`** và **cross-check** tương hỗ. P5 chạy **Normalized DLT** và **RANSAC 2.000 iterations** có kiểm tra suy biến. P6 thực hiện **inverse bilinear warping** và **feather blending** theo khoảng cách biên giải tích. Về kiến trúc, tất cả 8 phiên bản dùng chung tham số trong `params.h` và hình học `geometry.h`: **V0** là baseline CPU một luồng; **V1** đưa toàn bộ 6 stage lên GPU; và **V2 đến V7** là 6 bước tối ưu nối tiếp nhau dựa trên bottleneck đo được thực tế.
* **Source / Evidence:** `src/params.h:4-16`; `src/orb.cpp`; `src/matching.cpp`; `src/geometry.h`; `src/cuda_stitching.cu:1-6`.
* **Transition:** Bây giờ nhóm xin chuyển sang phần thứ hai: **Demo chạy chương trình thực tế** trên Google Colab GPU Tesla T4.
