# PART 3 SCRIPT – PERFORMANCE RESULTS AND ANALYSIS (TRÌNH BÀY TRÊN `Group09_Final.ipynb`)
**Khung giờ:** `12:15–19:30` (**7 phút 15 giây** — yêu cầu đề: 6–9 phút)  
**Hình thức trình bày:** Trực tiếp cuộn và phân tích trên các bảng số liệu, biểu đồ và nhận xét trong **`Group09_Final.ipynb`**  
**Số cảnh:** Scenes 13–18 | **Người trình bày:** `[TBD – Chưa gán]`

---

## Scene 13: Correctness Results (`12:15–13:15` | 1 phút)
* **Vị trí Notebook / Cuộn tới:**
  1. Kéo tới **Mục `3. Phương pháp và tham số`** → **`### Kiểm tra tính đúng`** và **Cell `[5]` (`@title Kiểm tra hình học và CPU–GPU`)**.
  2. Cuộn nhanh qua bảng kiểm tra real-data ở **Cell `[53]` (`V5` giống `V4`)**, **Cell `[65]` (`V6` giống `V5`)** và **Cell `[75]` (`V7` kiểm chứng với `V0`)**.
* **Exact Action:** Tại Cell `[5]`, chỉ chuột vào dòng tóm tắt `truth_max_px = 2.234` (chi tiết `rotation max=2.2336 px`) và bảng `correctness` (28 dòng đều `pass = True`, chỉ rõ cột `model_equal = False` ở `synthetic` kèm `H_max_px = 1.809e-13`). Sau đó mở nhanh Cell `[75]` để chỉ các cột `count_equal`, `angle_max_difference_rad`, `descriptor_bit_difference_fraction`, `image_mae` và `pass = True` trên 9 cấu hình ảnh thật.
* **Highlight trên màn hình:** Cell `[5]` (`28/28` synthetic, max holdout `2.2336 px < 6 px`) | Cells `[13]..[75]` (`63/63` real standard, `MAE ≤ 0.003293`, `angle diff ≤ 2.384e-07 rad`, `V5=V4 & V6=V5` byte-identical).
* **Full Narration:**
  > Kéo vào Mục 3, **Cell `[5]`** tổng hợp kết quả kiểm tra trên bộ ảnh tổng hợp có ground-truth. Với **4 trường hợp biến đổi nhân cho 7 phiên bản GPU**, cả **28/28 dòng** đều `pass = True`: sai số trên lưới holdout lớn nhất chỉ là **`2.2336 px`** ở phép xoay (xa dưới ngưỡng `6.0 px`) và MAE so với V0 tối đa chỉ `0.0001444`. Ở ca `synthetic` tịnh tiến thuần túy, các bạn thấy cột thông tin `model_equal` ghi `False` — đây không phải lỗi, mà do sai khác dấu phẩy động rất nhỏ làm CPU và GPU chọn hai hypothesis có cùng điểm số ở hai vòng lặp khác nhau, ma trận $H$ chiếu vẫn khớp đến **`1.809e-13 px`**. Tiếp theo, khi tổng hợp qua các cell kiểm chứng ảnh thật của từng phiên bản từ `V1` đến `V7` (như tại **Cell `[53]`**, **Cell `[65]`** và **Cell `[75]`**), trên **9 cấu hình standard ghép thành công nhân với 7 bản GPU**, cả **63/63 dòng** đều đạt chuẩn (*cặp `night_challenging` không nằm trong 63 dòng này vì cả V0 và GPU đều dừng an toàn ở P5*). Độ lệch góc tối đa chỉ `2.384e-07 rad`, khác biệt bit descriptor bằng `0`, `image_mae` tối đa là **`0.003293` mức xám**, và **V5 so V4** lẫn **V6 so V5** đều khớp **từng byte**.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[4]`, `[5]`, `[13]`, `[23]`, `[33]`, `[43]`, `[53]`, `[65]`, `[75]`; `src/final_support.py:453-457`.
* **Transition:** Tính đúng đắn đã được khóa chặt ở mọi tầng; tiếp theo hãy xem quy chuẩn đo thời gian để đảm bảo mọi con số hiệu năng hoàn toàn minh bạch.

---

## Scene 14: Benchmark Methodology (`13:15–14:15` | 1 phút)
* **Vị trí Notebook / Cuộn tới:** Kéo nhẹ lên **Mục `3. Phương pháp và tham số`** → phần **`### Cách đo`** và bảng tham số chung tại **Cell `[4]`**, kết hợp nhắc lại **Cell `[1]`** (môi trường đo cố định).
* **Exact Action:** Chỉ chuột từng dòng mục `### Cách đo` trong Cell `[4]` (`1 warm-up + 10 lượt đo`, `std::chrono` cho host/E2E, CUDA events cho stage/H2D/D2H, và phần nằm ngoài vùng đo).
* **Highlight trên màn hình:** Cell `[1]` (`Tesla T4`, `v-final @ 5b5be0c`) | Cell `[4]` (`### Cách đo`: 1 warm-up + 10 timed runs | `E2E` vs `Kernel Time` | Excluded: đọc/ghi ảnh, `--trace`, copy `pinned→vector` V5+).
* **Full Narration:**
  > Ngay phía trên tại **Mục 3 (`### Cách đo`, Cell `[4]`)**, nhóm cố định toàn bộ quy trình benchmark: mọi phiên bản từ `V0` đến `V7` cùng chạy trên **một GPU Tesla T4, trong cùng một phiên Colab và cùng một binary**. Mỗi cấu hình chạy **1 lần warm-up** (ghi nhận là `cold_e2e_ms`) rồi đo liên tiếp **10 lượt** trong cùng tiến trình. Thời gian toàn trình phía host dùng `std::chrono::high_resolution_clock`; còn phía GPU dùng **CUDA Events** cho 6 stage (cộng lại thành `kernel_ms`) và cho truyền H2D, D2H. Điểm nhóm nhấn mạnh nhất là **luôn so sánh hiệu năng bằng End-to-End (E2E)** — bao gồm cả cấp phát thiết bị, H2D, 6 stage kernel, D2H (kể cả D2H biến đếm ở V2+), cấp phát output trên host và launch/sync overhead — chứ không lấy `kernel_ms` làm đại diện. Chỉ thao tác I/O đĩa, ghi `trace.json` và bước copy từ pinned host buffer sang `std::vector` ở V5+ mới nằm ngoài đồng hồ đo E2E.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[1]`, `[4]`; `src/cuda_stitching.cu:749-872`; `src/final_support.py:625-643`.
* **Transition:** Với quy chuẩn đo End-to-End nghiêm ngặt như vậy, kết quả tăng tốc tổng thể từ V0 đến V7 đạt được ra sao? Hãy kéo xuống Mục 7.

---

## Scene 15: Overall Performance Comparison (`14:15–15:30` | 1 phút 15 giây)
* **Vị trí Notebook / Cuộn tới:** Mở thanh Mục lục bên trái Colab, bấm nhảy xuống **`## 7. So sánh cuối cùng`** → **Cell `[80]` (`@title Bảng speedup, charts và breakdown`)**.
* **Exact Action:** Tại Cell `[80]`, chỉ chuột vào **bảng đầu tiên (Speedup tổng hợp E2E `V0..V7`)** và **biểu đồ 2 panel `comparison.png`** ngay bên dưới (trái: E2E mean theo thang log, phải: Speedup so với V0). Rê chuột lần lượt qua các điểm 720p, 1080p và 4K của V6/V7.
* **Highlight trên màn hình:** Cell `[80]` (`comparison.png` & Bảng 1): **720p:** `1073.30 → 15.11 ms` (**71.0×**, V6; V7 `16.19 ms`, **66.3×**) | **1080p:** `2247.44 → 15.46 ms` (**145.4×**, V7) | **4K:** `8642.15 → 40.35 ms` (**214.2×**, V7).
* **Full Narration:**
  > Kéo xuống **Mục 7 (`So sánh cuối cùng`, Cell `[80]`)**, đây là bảng tổng hợp và cặp biểu đồ chính thức của cả 8 phiên bản trên 9 cấu hình standard thành công. Nhìn vào kết quả tốt nhất theo từng mức: ở **4K**, phiên bản tối ưu cuối **V7** giảm E2E trung bình từ **`8642.15 ms` xuống `40.35 ms`**, đạt speedup **`214.2×`**; ở **1080p**, giảm từ **`2247.44 ms` xuống `15.46 ms`**, đạt **`145.4×`**; và ở **720p**, E2E từ **`1073.30 ms` xuống `15.11 ms`** ở **V6 (`71.0×`)** và **`16.19 ms`** ở **V7 (`66.3×`)** (chênh ~1 ms do nhiễu đo ở các stage trước P5). Cần nói rõ hai điểm để diễn giải trung thực các con số này: thứ nhất, speedup ở đây là **tỉ số của thời gian E2E trung bình trên cả 3 cặp standard** ($\overline{T}_{V0}/\overline{T}_{Vn}$), không phải chọn riêng một cặp cao nhất (ở 4K, `building_standard` đạt `224.1×`, `school_standard` đạt `221.0×` và `river_standard` đạt `199.4×`); thứ hai, speedup tăng từ ~66–71× lên `214.2×` không có nghĩa GPU chạy ở 4K nhanh hơn 720p — thực tế E2E của V7 ở 4K là `40.35 ms`, chậm hơn gần 2,5 lần so với 720p, chỉ là chi phí CPU V0 tăng nhanh hơn rất nhiều.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[80]` (`comparison.png`, Table 0), Cells `[8]`, `[65]`, `[75]`, `[83]`; `src/final_support.py:1111-1118`.
* **Transition:** Vậy bên trong từng con số E2E đó, 6 stage và phần truyền dữ liệu đã dịch chuyển ra sao từ V0 sang V7? Hãy cuộn tiếp xuống bảng và biểu đồ breakdown ngay bên dưới trong Cell `[80]`.

---

## Scene 16: Per-stage Timing and Breakdown (`15:30–17:00` | 1 phút 30 giây)
* **Vị trí Notebook / Cuộn tới:**
  1. Kéo nhanh lên **Mục `4. V0 — Tuần tự` → Cell `[9]` (`@title Thời gian từng stage, stage chi phối và panorama V0`)** để chỉ số baseline V0 (hoặc đọc trực tiếp từ **Cell `[80]`** + **Cell `[93]`**).
  2. Quay lại **Cell `[80]`** phần **bảng thứ hai (`Per-stage Breakdown`)** và **biểu đồ `breakdown.png`** ở cuối Cell `[80]` (có thể đối chiếu thêm **Cell `[75]`** bảng V7).
* **Exact Action:** Chỉ vào tỷ trọng `P2` của V0 (`55.5% / 63.8% / 69.4%` ở Cell `[9]`), sau đó tại `breakdown.png` trong Cell `[80]`, chỉ lần lượt vào thanh `V0 4K` (xanh `P2` chiếm đa số), thanh `V7 720p` (tổng kernel `87.7%` E2E) và phần màu cam **H2D + D2H (`35.8%`)** nổi bật trên thanh `V7 4K`.
* **Highlight trên màn hình:** V0 4K (`P2 = 5999 ms [69.4%]`, `P6 = 1390 ms [16.08%]`, `P3 = 816.3 ms`) | V7 4K (`kernel = 25.81 ms [64.0%]`, `H2D = 10.94 ms + D2H = 3.49 ms [35.8%]`).
* **Full Narration:**
  > Để thấy sự dịch chuyển chi phí giữa từng bước, trước hết ở **V0** (tại Cell `[9]`), **P2 – Keypoint Detection** thống trị tuyệt đối ở mọi độ phân giải: chiếm **`55.5%`** (`595.7 ms`) ở 720p, **`63.8%`** (`1433 ms`) ở 1080p và **`69.4%`** (`5999 ms`) ở 4K; đứng thứ hai là P6 chiếm `15.6–16.1%` (`1390 ms` ở 4K) và P3 (`816.3 ms` ở 4K). Bây giờ nhìn vào **biểu đồ và bảng breakdown trong Cell `[80]`** đối với **V7**: ở mức 4K, tổng `kernel_ms` chỉ còn **`25.81 ms`** — P1 giảm hơn 246× còn `1.138 ms`, P6 giảm gần 850× còn `1.64 ms`, P2 giảm gần 400× còn `15.14 ms`, và P3 còn `3.58 ms`. Khi đó bức tranh tỉ trọng đảo chiều giữa các độ phân giải: tại **720p**, các stage chạy theo keypoint/hypothesis vẫn chiếm phần lớn, đẩy tổng kernel lên tới **`87.7%` E2E**; còn tại **4K**, tổng kernel chỉ còn **`64.0%`**, trong khi truyền dữ liệu **H2D (`10.94 ms`) và D2H (`3.49 ms`)** vọt lên chiếm **`35.8%` E2E** — trở thành giới hạn lớn tiếp theo ngay sau P2.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[8]`, `[9]`, `[75]`, `[80]` (`breakdown.png`, Table 1), `[83]`, `[93]`.
* **Transition:** Chuỗi thay đổi tỉ trọng này không phải đoán mò, mà là kết quả của quy trình soi Nsight Systems sau mỗi phiên bản. Hãy cùng lướt nhanh chuỗi bottleneck Nsight trong Mục 6.

---

## Scene 17: Profiling and Bottleneck Migration (`17:00–18:15` | 1 phút 15 giây)
* **Vị trí Notebook / Cuộn tới:** Lướt nhanh qua các cell **`(a) Bottleneck: số đo và Nsight`** đầu mỗi mục từ **6.1 đến 6.6** và bảng Nsight của **V7**:
  * **Cell `[18]`** (`V1 4K`): `#1 Thrust sort = 35.1%` (`47.89 ms`)
  * **Cell `[28]`** (`V2 4K`): `#1 harrisNms = 45.5%` (`37.38 ms`)
  * **Cell `[38]`** (`V3 4K`): `#1 render = 48.5%` (`24.49 ms`)
  * **Cell `[48]`** (`V4 4K`): `#1 alloc_path = 44.3% E2E` (`31.55 ms`, `cudaMalloc/Free = 116 lần`)
  * **Cell `[60]`** (`V5 720p`): `#1 describe = 31.0%` (`7.481 ms`)
  * **Cell `[70]`** (`V6 720p`): `#1 selectModel = 19.5%` (`2.889 ms`)
  * **Cell `[75]`** (`V7 4K`): `#1 blur = 20.7%` (`4.698 ms`), `#2 fast = 15.7%` (`3.567 ms`)
* **Exact Action:** Dùng mục lục bên trái (hoặc cuộn nhanh từng phần `(a)`) dừng 3–5 giây tại mỗi bảng `nsys` để chỉ chuột vào dòng `#1` và đọc tên kernel + phần trăm.
* **Highlight trên màn hình:** `V1 Thrust sort 35.1%` → `V2 harrisNms 45.5%` → `V3 render 48.5%` → `V4 alloc_path 44.3% E2E` → `V5 describe 31.0%` → `V6 selectModel 19.5%` → `V7 blur 20.7%` *(Chỉ dùng Nsight Systems `nsys`, không dùng `ncu`)*.
* **Full Narration:**
  > Ở đầu mỗi mục `6.1` đến `6.6`, nhóm đều lưu nguyên bảng profiling từ **Nsight Systems (`nsys`)** để chọn mục tiêu cho bước tối ưu kế tiếp. Bắt đầu tại **Cell `[18]` (V1 ở 4K)**, `Thrust sort` đứng hạng 1 với **`35.1%`** thời gian kernel. Sau khi V2 loại pixel nền trước khi sort, đến **Cell `[28]` (V2 ở 4K)**, `harrisNms` FP64 vọt lên hạng 1 với **`45.5%`**. Sau khi V3 đổi Harris sang tổng nguyên `int32`, tại **Cell `[38]` (V3 ở 4K)**, `render` FP64 chiếm hạng 1 với **`48.5%`**. Sau khi V4 chuyển `render` sang FP32, toàn bộ kernel thu nhỏ còn `28.58 ms` nên ở **Cell `[48]` (V4 ở 4K)**, đường cấp phát và output phía host (`alloc_path_ms`, gồm `116` lần `cudaMalloc/Free` và `host_output 20.23 ms`) trồi lên hạng 1 với **`44.3%` E2E**. Sau khi V5 dùng workspace bền, soi ở độ phân giải nhỏ **720p** tại **Cell `[60]`** thì `describe` đứng đầu với **`31.0%`** kernel; và sau V6, tại **Cell `[70]`**, `selectModel<<<1,1>>>` chiếm **`19.5%`** kernel ở 720p. Cuối cùng ở **V7 (Cell `[75]`, 4K)**, các kernel nhẹ còn lại như `blur` (**`20.7%`**) và `fast` (**`15.7%`**) trở thành điểm nghẽn tiếp theo. Xin lưu ý: mọi số liệu profiling trong notebook đều trích từ **Nsight Systems** (`cuda_gpu_kern_sum` và `cuda_api_sum`); nhóm không chạy Nsight Compute nên không suy đoán hay tuyên bố về achieved occupancy hay băng thông bộ nhớ.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[18]`, `[28]`, `[38]`, `[48]`, `[60]`, `[70]`, `[75]`; `src/final_support.py:672-705`.
* **Transition:** Từ toàn bộ chuỗi số liệu trên, chúng ta rút ra được quy luật mở rộng theo độ phân giải như thế nào? Hãy cuộn xuống cuối Mục 7.

---

## Scene 18: Scalability Analysis (`18:15–19:30` | 1 phút 15 giây)
* **Vị trí Notebook / Cuộn tới:** Quay lại **`## 7. So sánh cuối cùng`** → chỉ vào bảng **`Cell [82]` (`@title Các trường hợp bản sau chậm hơn`)** và đọc/chỉ phần phân tích tại **`Cell [83]` (`**Nhận xét so sánh cuối.**`)** (kèm đối chiếu với **`Cell [10]`** của V0 nếu cần).
* **Exact Action:** Tại Cell `[83]`, bôi đen câu so sánh E2E V7 ở 720p và 1080p gần như bằng nhau (`16.19` vs `15.46 ms`) và đoạn giải thích 9 dòng trong bảng `nhiễu đo` (Cell `[82]`).
* **Highlight trên màn hình:** `0.92M → 2.07M → 8.29M px` | V7 `16.19 → 15.46 ms` (phẳng) `→ 40.35 ms` | Nhóm pixel-bound (`P1, P2, P6`) vs fixed-bound (`P3, P4, P5 ≈ 5.1–7.9 ms`) vs transfer (`35.8%` ở 4K) | `Cell [82]` (9 dòng).
* **Full Narration:**
  > Kéo về cuối Mục 7 tại **Cell `[82]` và Cell `[83]`**, toàn bộ bài toán từ 720p (0,92 triệu pixel) lên 1080p (2,07 triệu pixel) và 4K (8,29 triệu pixel — gấp 9 lần) thể hiện hai quy luật scaling rất rõ. Trên **CPU V0**, các stage duyệt pixel (`P1, P2, P6`) chiếm áp đảo nên E2E tăng gần theo diện tích ảnh từ `1,07 giây` lên `8,64 giây`. Ngược lại trên **GPU V7**, các stage có khối lượng chặn bởi `2.000 keypoints` và `2.000 hypotheses` (`P3, P4, P5` với trung bình chỉ `131–155 matches`) tạo ra một nền chi phí ổn định quanh **`5.1–7.9 ms`** ở mọi cỡ ảnh. Nhờ đó khi đi từ 720p lên 1080p, phần tính thêm theo pixel trên GPU rất nhỏ nên E2E đi gần như ngang (**`16.19 ms` so với `15.46 ms`**), còn CPU V0 tăng hơn gấp đôi — khiến speedup tăng vọt từ **`66.3×` lên `145.4×`**. Chỉ đến 4K, phần tính toán theo pixel (`P2 = 15.14 ms`) và **H2D từ bộ nhớ pageable (`10.94 ms`)** mới kéo V7 lên `40.35 ms`, đưa speedup lên **`214.2×`**. Ngoài ra, bảng **Cell `[82]`** cũng ghi nhận trung thực cả 9 trường hợp bản sau có mean nhỉnh hơn bản trước — trong đó các ca ở V6 hay V2 có `min E2E` thấp hơn và sai khác nằm ở dao động runtime của những stage chưa sửa (`p2_ms`).
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[10]`, `[75]`, `[77]`, `[80]`, `[82]`, `[83]`, `[93]`.
* **Transition:** Bây giờ nhóm xin chuyển sang phần cuối cùng: **Key Optimizations and Lessons Learned**, đi vào cơ chế cài đặt của từng tối ưu V2–V7, ca thất bại và các bài học rút ra ngay trong notebook.
