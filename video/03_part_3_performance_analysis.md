# PART 3 SCRIPT – PERFORMANCE RESULTS AND ANALYSIS
**Khung giờ:** `12:15–19:30` (**7 phút 15 giây** — yêu cầu đề: 6–9 phút)  
**Số cảnh:** Scenes 13–18 | **Người trình bày:** `[TBD – Chưa gán]`

---

## Scene 13: Correctness Results (`12:15–13:15` | 1 phút)
* **Visual / Screen:** Khung hình Correctness Results — Bảng tổng hợp 28/28 synthetic (Cell `[5]`) + bảng tổng hợp 63/63 real data (`V1`–`V7` × 9 cấu hình chuẩn), làm nổi bật `2.2336 px`, `0.003293`, `2.384e-7 rad`.
* **Exact Action:** Chuyển sang bảng Correctness Results. Chỉ vào 3 nhóm kiểm chứng tách biệt: (1) GPU vs V0, (2) Ground truth, (3) Byte-identical.
* **On-screen Text:**
  * **28/28** Synthetic (Holdout max: **2.2336 px** `< 6 px`) | **63/63** Real Standard (`night_challenging` excluded, MAE max: **0.003293** `≤ 1.0`)
  * **Byte-identical:** V5 = V4 & V6 = V5 | `model_equal=False` on synthetic tie-break (`H_max_px = 1.8e-13`)
* **Full Narration:**
  > Trên bộ kiểm chứng đầy đủ trong notebook đã chạy, nhóm thu được ba lớp kết quả rõ ràng. Thứ nhất, trên **4 cặp ảnh tổng hợp nhân với 7 phiên bản GPU**, cả **28/28** dòng kiểm tra đều đạt: sai số **holdout lớn nhất là 2.2336 px** trên trường hợp xoay (ngưỡng cho phép `< 6 px`), và sai số MAE so với V0 tối đa chỉ `0.0001465`. Một chi tiết đáng lưu ý: ở trường hợp tịnh tiến thuần túy, cột thông tin `model_equal` là `False` vì sai khác dấu phẩy động rất nhỏ làm CPU và GPU chọn hai hypothesis khác số iteration nhưng cùng điểm số, kết quả chiếu H vẫn khớp đến `1.8e-13 px`. Thứ hai, trên **9 cấu hình ảnh thật ghép thành công nhân với 7 phiên bản GPU**, cả **63/63** dòng đều đạt chuẩn (*cặp `night_challenging` không tính vào 63 dòng này vì cả V0 và GPU đều từ chối ở P5*). Sai lệch góc lớn nhất chỉ `2.384e-7 rad`, tỉ lệ bit descriptor khác nhau bằng `0`, và **Image MAE lớn nhất chỉ là 0.003293 mức xám** trên thang 255. Thứ ba, cả **V5 so với V4** và **V6 so với V5** đều đạt **byte-identical** ở toàn bộ 4 ca tổng hợp lẫn 9 cấu hình ảnh thật.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[5]`, `[13]`, `[23]`, `[33]`, `[43]`, `[53]`, `[65]`, `[75]`; `final_support.py:453-457`.
* **Transition:** Độ chính xác đã được đảm bảo; tiếp theo là phương pháp đo benchmark để bảo đảm các số liệu hiệu năng hoàn toàn minh bạch.

---

## Scene 14: Benchmark Methodology (`13:15–14:15` | 1 phút)
* **Visual / Screen:** Khung hình Benchmark Methodology — Sơ đồ thanh thời gian `E2E` tách rõ thành phần nằm trong E2E (`device_alloc`, `h2d`, `P1–P6 [kernel_ms]`, `d2h`, `host_output`, `overhead_other`) và phần ngoài E2E (`readImage`, `writeImage`, `trace`, copy `pinned → vector`).
* **Exact Action:** Chuyển sang sơ đồ Benchmark Methodology. Chỉ rõ ranh giới bắt đầu (`begin = Steady::now()`) và kết thúc E2E, phân biệt rõ `E2E` với `Kernel Time`.
* **On-screen Text:**
  * **GPU:** Tesla T4 (same host, binary & session) | **Runs:** 1 warm-up + **10 timed runs**
  * **Clocks:** `chrono` (CPU/E2E) & CUDA Events (stages, H2D, D2H)
  * **E2E =** `device_alloc + H2D + P1..P6 (kernel) + D2H + host_output + overhead` *(Excluded: Disk I/O, trace, V5+ `pinned→vector`)*
* **Full Narration:**
  > Để so sánh công bằng, tất cả V0 đến V7 đều được đo trên **cùng GPU Tesla T4 và trong cùng một Colab session**, biên dịch từ cùng một binary. Mỗi cấu hình chạy **1 lần warm-up** (ghi nhận là `cold_e2e_ms`) rồi đo **10 lượt liên tiếp** trong cùng tiến trình. Phía CPU V0 đo bằng `std::chrono::high_resolution_clock`; phía GPU đo từng stage, H2D và D2H bằng **CUDA Events** (cộng 6 stage thành `kernel_ms`). Đặc biệt, nhóm **không bao giờ lấy `kernel_ms` làm đại diện cho tốc độ toàn cục**, mà dùng đồng hồ host đo **End-to-End (E2E)**: bao gồm thời gian cấp phát bộ nhớ thiết bị, truyền H2D, 6 stage kernel, truyền D2H (kể cả transfer scalar ở V2+), cấp phát buffer output phía host và các overhead launch/đồng bộ. Thời gian đọc/ghi đĩa, ghi `trace.json` — và riêng từ V5+ là bước copy từ pinned host buffer sang `std::vector` để ghi ảnh — nằm ngoài mốc E2E.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[1]`, `[4]`; `src/cuda_stitching.cu:749-872`; `src/final_support.py:625-643`.
* **Transition:** Với quy chuẩn đo End-to-End chặt chẽ như vậy, kết quả tăng tốc tổng thể từ V0 đến V7 đạt được ra sao?

---

## Scene 15: Overall Performance Comparison (`14:15–15:30` | 1 phút 15 giây)
* **Visual / Screen:** Khung hình Overall Performance Comparison — Hình `comparison.png` thật từ Notebook Cell `[80]` (`2380×869`, log E2E & Speedup V0–V7) + bảng tóm tắt E2E V0 vs V7 (720p, 1080p, 4K).
* **Exact Action:** Chuyển sang biểu đồ Overall Performance Comparison. Đọc lần lượt ba con số ở 720p, 1080p và 4K; chỉ rõ chú thích dưới biểu đồ cách tính Speedup.
* **On-screen Text:**
  * **Overall E2E Speedup (Mean of 3 Standard Pairs):**
  * **720p:** `1183.52 ms` → `14.82 ms` (**79.8×**) | **1080p:** `2438.23 ms` → `15.14 ms` (**161.1×**) | **4K:** `9508.83 ms` → `41.81 ms` (**227.4×**)
  * *Formula: Ratio of mean E2E across 3 standard pairs*
* **Full Narration:**
  > Đây là biểu đồ tổng hợp E2E trung bình và Speedup của cả 8 phiên bản trên 9 cấu hình chuẩn thành công ở cả ba mức độ phân giải. Phiên bản tối ưu cuối **V7** đạt hiệu năng cao nhất ở mọi mức: ở **720p**, E2E giảm từ **1183.52 ms** xuống **14.82 ms**, đạt speedup **79.8×**; ở **1080p**, từ **2438.23 ms** xuống **15.14 ms**, đạt **161.1×**; và ở **4K**, từ **9508.83 ms** xuống **41.81 ms**, đạt **227.4×**. Lưu ý hai điểm quan trọng về phương pháp tính: thứ nhất, speedup này là **tỉ số của thời gian E2E trung bình** ($\overline{T}_{V0} / \overline{T}_{V7}$) tính trên **cả 3 cặp standard**, không phải lấy từ một cặp đơn lẻ (ví dụ ở mức 4K riêng `river_standard` đạt tới 244.7× còn `building_standard` là 208.4×); thứ hai, speedup tăng từ 79.8× lên 227.4× không có nghĩa GPU chạy ở 4K nhanh hơn 720p về thời gian tuyệt đối — thực tế V7 vẫn mất 41.81 ms ở 4K so với 14.82 ms ở 720p.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[80]` (`comparison.png`, Table 0), Cell `[8]`, Cell `[75]`; `src/final_support.py:1111-1118`.
* **Transition:** Để hiểu rõ thời gian ở từng stage đã thay đổi thế nào giữa V0 và V7, hãy đi sâu vào bảng breakdown tiếp theo.

---

## Scene 16: Per-stage Timing and Breakdown (`15:30–17:00` | 1 phút 30 giây)
* **Visual / Screen:** Khung hình Per-stage Timing & Breakdown — Hình `breakdown.png` thật từ Notebook Cell `[80]` (`1496×695`) bên trái; bảng so sánh P1–P6 + H2D/D2H giữa V0 và V7 ở 720p, 1080p, 4K bên phải.
* **Exact Action:** Chuyển sang biểu đồ Per-stage Breakdown. So sánh từng hàng P1–P6 từ V0 sang V7, sau đó chỉ vào phần màu cam H2D/D2H trên thanh 4K của biểu đồ `breakdown.png`.
* **On-screen Text:**
  * **Stage Breakdown (4K: V0 → V7):** P1 `314.9→1.17` | P2 `6601→15.64` | P3 `885.1→3.73` | P4 `131.5→1.31` | P5 `37.66→3.17` | P6 `1539→1.71 ms`
  * **V7 Share:** 720p = 86.0% kernel | 4K = 63.9% kernel + **35.8% transfer**
* **Full Narration:**
  > Khi bóc tách từng stage, bức tranh thay đổi rất rõ rệt. Ở **V0**, **P2 (Keypoint Detection)** thống trị tuyệt đối ở mọi mức, chiếm **55.3%** (654 ms) ở 720p, **62.8%** (1531 ms) ở 1080p và **69.4%** (6601 ms) ở 4K; tiếp theo là P6 chiếm 15.3–16.6% (1539 ms ở 4K) và P3 (885 ms ở 4K). Sang đến **V7**, tổng `kernel_ms` ở 4K chỉ còn **26.73 ms**: **P1** giảm hơn 268× còn **1.17 ms**, **P6** giảm 900× còn **1.71 ms**, **P2** giảm 422× còn **15.64 ms**, và **P3** còn **3.73 ms**. Trong khi đó, tại **720p**, các stage phụ thuộc vào số keypoint và số hypothesis (không giảm theo diện tích ảnh) vẫn giữ tỉ trọng đáng kể: P2 (5.25 ms) và P5 (3.87 ms) cùng P3 (1.76 ms) và P4 (1.44 ms) làm tổng kernel chiếm tới **86.0%** E2E. Ngược lại tại **4K**, phần kernel chỉ còn chiếm **63.9%** E2E, còn truyền dữ liệu **H2D (11.48 ms) và D2H (3.47 ms)** vọt lên chiếm **35.8% E2E** — trở thành yếu tố chi phối mới.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[8]`, `[9]`, `[75]`, `[80]` (`breakdown.png`, Table 1), `[93]`.
* **Transition:** Chuỗi thay đổi tỉ trọng này không diễn ra ngẫu nhiên mà được dẫn dắt bởi profiling Nsight Systems ở từng phiên bản.

---

## Scene 17: Profiling and Bottleneck Migration (`17:00–18:15` | 1 phút 15 giây)
* **Visual / Screen:** Khung hình Profiling & Bottleneck Migration — Chuỗi 7 bước V1→V7 kèm số liệu Nsight Systems (`nsys`) top-1 trước mỗi lần tối ưu (trích từ Cells `[18]`, `[28]`, `[38]`, `[48]`, `[60]`, `[70]`, `[75]`).
* **Exact Action:** Chuyển sang sơ đồ Bottleneck Migration. Đi lần lượt từ trái sang phải theo chuỗi mũi tên V1 → V2 → ... → V7, đọc % thời gian kernel / E2E từ `nsys` tại từng trạm.
* **On-screen Text:**
  * **Nsight Systems Bottleneck Migration:** V1 (4K) `Thrust sort` **35.3%** → V2 (4K) `harrisNms` **45.3%** → V3 (4K) `render` **49.5%** → V4 (4K) `alloc_path` **43.6% E2E** → V5 (720p) `describe` **30.5%** → V6 (720p) `selectModel` **19.5%** → V7 (4K) `blur` **20.8%**, `fast` **15.8%**
  * *(Evidence: `nsys` only; no `ncu` metrics claimed)*
* **Full Narration:**
  > Thay vì tối ưu cảm tính, nhóm dùng **Nsight Systems (`nsys`)** ở cuối mỗi phiên bản để tìm đúng thành phần đứng hạng 1 cho bản tiếp theo. Ở **V1 (4K)**, `Thrust sort` đứng hạng 1 với **35.3%** thời gian kernel (47.99 ms/lượt). Sau khi **V2** compact góc, `harrisNms` FP64 vọt lên hạng 1 với **45.3%** kernel. Sau khi **V3** dùng tổng nguyên `int32`, `render` FP64 chiếm hạng 1 với **49.5%** kernel. Sau khi **V4** chuyển sang FP32, toàn bộ kernel đã thu nhỏ chỉ còn 30.84 ms, khiến đường cấp phát & output phía host (`alloc_path_ms` gồm 116 lần `cudaMalloc/Free`, `host_output` 20.84 ms và D2H) nổi lên thành bottleneck hạng 1 chiếm **43.6% E2E**. Sau khi **V5** giải quyết bộ nhớ bằng workspace bền, soi Nsight ở **720p** thì thấy hai kernel có số thread cố định trồi lên hạng 1: `describe` chiếm **30.5%** kernel ở V5 (mục tiêu cho **V6**), và sau V6 thì `selectModel<<<1,1>>>` chiếm **19.5%** kernel ở 720p (mục tiêu cho **V7**). Cuối cùng ở **V7 (4K)**, các kernel nhỏ còn lại như `blur` (**20.8%**), `fast` (**15.8%**) và `Thrust sort` (**11.6%**) trở thành top bottleneck tiếp theo. Lưu ý: mọi số liệu profiling nhóm trình bày đều trích từ **Nsight Systems** (`cuda_gpu_kern_sum` & `cuda_api_sum`); nhóm không sử dụng Nsight Compute nên không tuyên bố đo đạc achieved occupancy, memory bandwidth hay warp stall.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[18]`, `[28]`, `[38]`, `[48]`, `[60]`, `[70]`, `[75]`; `src/final_support.py:672-705`.
* **Transition:** Trước khi đi vào chi tiết kỹ thuật của từng phiên bản tối ưu, hãy tổng hợp quy luật mở rộng (scalability) từ 720p đến 4K.

---

## Scene 18: Scalability Analysis (`18:15–19:30` | 1 phút 15 giây)
* **Visual / Screen:** Khung hình Scalability Analysis — Đường cong/bảng so sánh E2E V0 vs V7 theo số pixel (`0.92M → 2.07M → 8.29M px`) + bảng tách nhóm pixel-bound vs fixed-bound vs transfer.
* **Exact Action:** Chuyển sang khung hình Scalability Analysis. Chỉ vào sự chênh lệch độ dốc: CPU V0 tăng gần tuyến tính theo diện tích, trong khi GPU V7 giữ gần phẳng từ 720p sang 1080p (`14.82` vs `15.14 ms`).
* **On-screen Text:**
  * **Scalability (720p → 1080p → 4K):** Pixel-bound (P1, P2, P6) | Fixed-bound ≤2000 KPs/hyps (P3, P4, P5) | Transfer-bound at 4K (35.8% E2E)
  * 720p→1080p flat E2E (`14.82 → 15.14 ms`), speedup doubles (`79.8× → 161.1×`)
* **Full Narration:**
  > Nhìn xuyên suốt ba độ phân giải từ 720p (0,92 triệu pixel) lên 1080p (2,07 triệu pixel) và 4K (8,29 triệu pixel — gấp 9 lần), bài toán thể hiện hai quy luật scaling trái ngược. Trên **CPU V0**, thời gian tăng gần tương ứng với số pixel ở P1, P2 và P6, đẩy tổng E2E từ 1,18 giây lên 9,51 giây. Trên **GPU V7**, các stage có khối lượng cố định — cụ thể là P3 (≤ 2.000 keypoint/ảnh), P4 (matching trên ≤ 2.000 descriptor) và P5 (2.000 hypothesis với chỉ 131–155 matches trung bình) — tạo thành một "nền chi phí" tương đối ổn định khoảng 5.1–8.2 ms bất kể ảnh lớn hay nhỏ. Nhờ vậy, khi tăng từ 720p lên 1080p, chi phí pixel tăng thêm trên GPU rất nhỏ, khiến E2E gần như đi ngang (`14.82 ms` so với `15.14 ms`), trong khi mẫu số V0 tăng gấp đôi nên speedup nhảy vọt từ `79.8×` lên `161.1×`. Đến 4K, phần tính toán theo pixel (`P2 = 15.64 ms`) và đặc biệt **H2D transfer từ bộ nhớ pageable (`11.48 ms`)** mới kéo E2E của V7 lên `41.81 ms` — nhưng vẫn chậm hơn nhiều so với tốc độ tăng của V0, đưa speedup lên `227.4×`.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[10]`, `[75]`, `[77]`, `[80]`, `[83]`, `[93]`.
* **Transition:** Phần cuối cùng sẽ đi sâu vào cơ chế cài đặt của từng tối ưu cốt lõi từ V2 đến V7, những hạn chế và bài học rút ra.
