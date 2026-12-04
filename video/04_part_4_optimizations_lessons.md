# PART 4 SCRIPT – KEY OPTIMIZATIONS AND LESSONS LEARNED (TRÌNH BÀY TRÊN `Group09_Final.ipynb`)
**Khung giờ:** `19:30–24:30` (**5 phút 00 giây** — yêu cầu đề: 4–6 phút)  
**Hình thức trình bày:** Trực tiếp cuộn qua **Mục `6.1–6.6`**, **Mục `8` (`Gallery & Failure case`)**, **Mục `9` (`Kết luận`)** và **Cell `[0]`** trong **`Group09_Final.ipynb`**  
**Số cảnh:** Scenes 19–24 | **Người trình bày:** `[TBD – Chưa gán]`

---

## Scene 19: V2 and V3 (`19:30–20:30` | 1 phút)
* **Vị trí Notebook / Cuộn tới:**
  1. Bấm vào Mục lục trái Colab: **`### 6.1. V2 — Gom corner trước sort`** → lướt qua `(b) Ý tưởng` (**Cell `[19]`**), **`@title (c) Mã chính V2` (Cell `[21]`)** và **`@title (e) Tác động của compaction` (Cell `[25]`)**.
  2. Cuộn tiếp xuống **`### 6.2. V3 — Harris tổng số nguyên`** → lướt qua `(b) Ý tưởng` (**Cell `[29]`**), **`@title (c) Mã chính V3` (Cell `[31]`)** và **`@title (e) Tác động của Harris số nguyên` (Cell `[35]`)**.
* **Exact Action:** Tại Cell `[21]`, dùng chuột chỉ dòng `atomicAdd(count, 1)` trong `compactCorners()` và `a < b` trong `ResponseOrder`; rồi chỉ bảng Cell `[25]` (`4K: 91.39 → 43.55 ms, ×2.1`). Tiếp tục cuộn sang Cell `[31]` chỉ nhánh `integer_sums` (`int sxx, syy, sxy` và `scale = 4096.0 * 510.0 * 510.0`) rồi chỉ bảng Cell `[35]` (`43.55 → 12.96 ms, ×3.4`, `Response Δ = 0`).
* **Highlight trên màn hình:** `6.1 V2`: `compactCorners` + `ResponseOrder` (`a < b`) → 4K P2 `×2.1` | `6.2 V3`: `integer_sums` (`4096 × 255² < INT32_MAX`) → 4K P2 `×3.4`, `Response Δ = 0`.
* **Full Narration:**
  > Quay lên **Mục 6** để xem cơ chế từng bản tối ưu. Đầu tiên tại **Mục `6.1` (`V2`)**, ở V1 thì `thrust::sort` phải sắp xếp toàn bộ hàng triệu pixel mỗi octave dù phần lớn có response là `-FLT_MAX`. Trong **Cell `[21]`**, `compactCorners()` dùng `atomicAdd` trên biến đếm `kept` để chỉ nén những pixel hợp lệ (`response != -FLT_MAX`) vào đầu mảng `indices`, D2H đúng một số nguyên `candidate_count` và chỉ sort phần rút gọn đó. Để kết quả không phụ thuộc thứ tự chạy thread của `atomicAdd`, `ResponseOrder` dùng chính chỉ số pixel `a < b` để phá vỡ hòa nên đầu ra hoàn toàn tất định. Bảng **Cell `[25]`** cho thấy ở 4K, P2 giảm từ `91.39` xuống `43.55 ms` (**×2.1**).
  >
  > Cuộn tiếp xuống **Mục `6.2` (`V3`)**: để bỏ nghẽn FP64 trong `harrisNms`, nhánh `integer_sums` ở **Cell `[31]`** thay vòng cộng 49 phần tử `double` bằng `int32`. Vì hiệu hai byte nằm trong `[-255, +255]` và tổng trọng số 7×7 là `4096`, tổng lớn nhất chỉ là `4096 × 255² ≈ 2,66×10⁸`, nhỏ hơn gần 8 lần `INT32_MAX` nên chắc chắn không tràn số; cuối vòng mới chia một lần cho `4096 × 510²`. Kết quả ở **Cell `[35]`**: P2 tại 4K giảm thêm **×3.4** xuống `12.96 ms`, trong khi `Response Δ` so với V0 vẫn bằng **`0`**.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[19]`, `[21]`, `[25]`, `[29]`, `[31]`, `[35]`; `src/cuda_stitching.cu:290-334`, `L677-686`.
* **Transition:** Sau khi P2 giảm hơn 7 lần, nút thắt chuyển sang P6 và đường cấp phát bộ nhớ ở Mục 6.3 và 6.4.

---

## Scene 20: V4 and V5 (`20:30–21:15` | 45 giây)
* **Vị trí Notebook / Cuộn tới:**
  1. Cuộn xuống **`### 6.3. V4 — Render FP32`** → **`@title (c) Mã chính V4` (Cell `[41]`)** và **`@title (e) Tác động của render FP32` (Cell `[45]`)**.
  2. Cuộn tiếp xuống **`### 6.4. V5 — Workspace bền (arena, panorama, output pinned)`** → **`@title (c) Mã chính V5` (Cell `[51]`)**, **`(e) Tác động` (Cell `[55]`)** và đặc biệt bảng **`@title (e) Workspace bền: lượt đo, warm-up và phần tiết kiệm` (Cell `[57]`)**.
* **Exact Action:** Tại Cell `[41]` & `[45]`, chỉ nhanh `renderFp32()`/`sampleF()` và con số P6 ở 4K `23.79 → 1.54 ms (×15.5)`. Sau đó cuộn xuống Cell `[51]` và **Cell `[57]`**, chỉ vào từng cột trong bảng `allocation_v5`: `E2E warm` (`71.23 → 45.45 ms`), `E2E cold` (`79.90 ms`), `host_output` (`20.23 → 8.037e-05 ms`), `d2h` (`9.366 → 3.449 ms`), và dòng Nsight `116.0 → 0.4 lần/lượt` (0 trong lượt đo).
* **Highlight trên màn hình:** `6.3 V4`: `renderFp32()` / `sampleF()` → 4K P6 `×15.5`, `MAE ≤ 0.0033` | `6.4 V5`: `Arena` (256B) + `ThrustScratch` + `panorama_` + `cudaMallocHost` → 4K `alloc_path ×9.1`, `0` allocs trong lượt đo, **byte-identical V4**.
* **Full Narration:**
  > Xuống **Mục `6.3` (`V4`)**, ở **Cell `[41]`**, toàn bộ phép chiếu nghịch đảo, nội suy bilinear và trọng số feather trong `renderFp32()` và `sampleF()` được chuyển sang **FP32** thay cho FP64. Vì sai số tọa độ FP32 rất nhỏ so với 1 mức xám, bảng **Cell `[45]`** cho thấy P6 ở 4K giảm từ `23.79` xuống **`1.54 ms` (×15.5)**, đổi lại `image_mae` trên ảnh thật tối đa chỉ **`0.003293`**.
  >
  > Khi kernel đã gọn, ở V4 phần cấp phát và truyền dữ liệu ngoài kernel chiếm tới `44.3% E2E` ở 4K (`116` lần `cudaMalloc/Free` mỗi lượt). Kéo xuống **Mục `6.4` (`V5`)**, **Cell `[51]`** tổ chức một `Workspace` bền cấp phát 1 lần ở warm-up: một `Arena` căn 256 byte dùng chung cho `ThrustScratch` và buffer cố định, một buffer `panorama_` thiết bị tái dùng và bộ đệm host **`cudaMallocHost` pinned** để D2H bằng `cudaMemcpyAsync`. Bảng phân tích **Cell `[57]`** chứng minh rõ: ở 4K, `host_output` rơi từ `20.23 ms` về gần `0`, D2H giảm từ `9.37` xuống `3.45 ms`, số lần cấp phát trong lượt đo bằng **`0`**, và `E2E warm` giảm từ `71.23` xuống **`45.45 ms`** (đánh đổi lần gọi cold đầu tiên `79.90 ms`), trong khi kết quả giống V4 **từng byte**.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[41]`, `[45]`, `[51]`, `[55]`, `[57]`; `src/cuda_stitching.cu:31-235`, `L617-651`, `L759-778`, `L856-865`.
* **Transition:** Tiếp theo, ở hai mục cuối của Phần 6 (`6.5` và `6.6`), nhóm xử lý các kernel bị giới hạn song song ở ảnh nhỏ.

---

## Scene 21: V6 and V7 (`21:15–22:15` | 1 phút)
* **Vị trí Notebook / Cuộn tới:**
  1. Cuộn xuống **`### 6.5. V6 — Descriptor một warp mỗi keypoint`** → **`@title (c) Mã chính V6` (Cell `[63]`)** và **`@title (e) Tác động của descriptor theo warp` (Cell `[67]`)**.
  2. Cuộn xuống **`### 6.6. V7 — P5 hợp tác (warp chấm, block chọn và refine)`** → **`@title (c) Mã chính V7` (Cell `[73]`)** và **`@title (e) Tác động của P5 hợp tác` (Cell `[77]`)**.
* **Exact Action:** Tại Cell `[63]`, chỉ nhanh trong `describeWarp()` các lệnh `__shfl_down_sync`, `__shfl_sync` và `__ballot_sync`, rồi chỉ số liệu `720p: 5.97 → 1.56 ms (×3.8)` tại Cell `[67]`. Sau đó cuộn xuống Cell `[73]`, chỉ 3 khối chính: `scoreWarps()`, `selectRefineBlock<<<1,256>>>` (các biến `__shared__` + `blockReduce`), và nhấn mạnh dòng `if (!t) { solved = solveDlt(upper, norm, h); }` (Jacobi 9×9 giữ trên Thread 0), rồi chỉ `P5` giảm `×1.4` (1080p/4K) và `5.00 → 4.34 ms` (720p) tại Cell `[77]`.
* **Highlight trên màn hình:** `6.5 V6`: `describeWarp` (1 warp/keypoint, `500×128`) → 720p P3 `×3.8`, **byte-identical V5** | `6.6 V7`: `scoreWarps` + `selectRefineBlock<<<1,256>>>` (Shared Mem, `__ballot_sync`, Thread 0 Jacobi 9×9) → P5 `×1.4` (1080p/4K), `5.00→4.34 ms` (720p).
* **Full Narration:**
  > Ở **Mục `6.5` (`V6`, Cell `[63]`)**, vì mỗi ảnh có tối đa `2.000` keypoints, kernel cũ (1 thread/keypoint) bị thiếu luồng trầm trọng ở ảnh nhỏ. `describeWarp()` đảo chiến lược: giao **mỗi keypoint cho một warp 32 lanes** (500 blocks × 128 threads). 31 lane đầu chia nhau 31 cột patch để cộng moments `long long` rồi gộp bằng **`__shfl_down_sync`**, lane 0 tính góc và phát bằng **`__shfl_sync`**, sau đó 8 vòng mỗi vòng 32 lanes đánh giá song song 32 phép so sánh BRIEF và đóng gói thẳng bằng **`__ballot_sync`** — giúp P3 ở 720p tăng **×3.8** (`5.97 → 1.56 ms` ở **Cell `[67]`**) và giữ nguyên từng byte so với V5.
  >
  > Cuối cùng ở **Mục `6.6` (`V7`, Cell `[73]`)**, để bỏ nút thắt `selectModel<<<1,1>>>`, nhóm tách đánh giá và chọn lọc thành 2 bước hợp tác: **`scoreWarps`** giao **1 warp cho mỗi trong 2.000 hypothesis** chấm song song danh sách match; rồi **`selectRefineBlock<<<1,256>>>`** dùng **Shared Memory** để 256 thread cùng chọn `best`, gom inliers giữ thứ tự bằng `__ballot_sync` + `__popc`, và cộng dồn ma trận $A^T A$ bằng `blockReduce`. Riêng bước giải **Jacobi 9×9** (`solveDlt`) có kích thước cố định rất nhỏ nên được giữ lại **trên Thread 0** để tránh chi phí đồng bộ thừa và bảo toàn ổn định số. Như **Cell `[77]`** ghi nhận, P5 nhanh **×1.4** ở 1080p và 4K (và giảm từ `5.00` xuống `4.34 ms` ở 720p), đưa V7 xuống còn `15.46 ms` ở 1080p và `40.35 ms` ở 4K.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[63]`, `[67]`, `[73]`, `[77]`, `[78]`; `src/cuda_stitching.cu:396-432`, `L479-608`, `L698`.
* **Transition:** Dù tăng tốc hơn hai trăm lần, pipeline này không phải lúc nào cũng ghép được — hãy kéo xuống Mục 8 để phân tích ca thất bại thực tế.

---

## Scene 22: Failure Case and Limitations (`22:15–23:15` | 1 phút)
* **Vị trí Notebook / Cuộn tới:**
  1. Kéo xuống **`## 8. Ảnh trước và sau khi ghép`** → lướt nhanh qua gallery **Cell `[85]`** (chỉ 3 cặp standard thành công và bảng đối chứng ảnh một màu dừng ở P5).
  2. Dừng lại tại **`### Failure case: night_challenging`** → bảng **Cell `[88]` (`@title So sánh bốn cặp và phân tán inlier`)** và hình **Cell `[89]` (`@title Ảnh đầu vào của cặp ban đêm và keypoints V0`)**.
* **Exact Action:** Tại Cell `[88]`, chỉ hàng `night_challenging` với các con số `Độ sáng TB: 21–22/255`, `Gradient mạnh: 0.1–1.0%`, `Keypoints: 54–247`, `Matches: 5–9`, `Inliers: 5`, `BBox inlier: 2.7–5.3%`. Sau đó chỉ vào hình Cell `[89]` (tăng sáng ×4 để quan sát): rê chuột vào vùng mặt đường trống trơn không có chấm xanh và cụm điểm sai lạc quanh ánh đèn xe.
* **Highlight trên màn hình:** `night_challenging` (V0–V7 cùng dừng ở P5): `Brightness 21–22/255` | `|∇|>10: 0.1–1.0%` | `KPs 54–247` | `Matches 5–9` | `Inliers 5` (`2.7–5.3%` diện tích ảnh A).
* **Full Narration:**
  > Kéo xuống **Mục 8 (`Ảnh trước và sau khi ghép`)**, trên bảng **Cell `[85]`**, ba cặp standard đều ghép đẹp ở mọi cỡ, còn ca kiểm thử ảnh một màu bị cả 8 bản từ chối trước khi warp. Ngay bên dưới tại tiểu mục **`Failure case: night_challenging`** (**Cells `[88]–[89]`**), cả V0 lẫn V1–V7 đều thất bại ở P5 với cùng thông báo: *Projective horizon intersects image B*. Số liệu ở **Cell `[88]`** và ảnh trực quan ở **Cell `[89]`** chỉ rõ ba nguyên nhân gốc: thứ nhất, ảnh quá tối (độ sáng trung bình chỉ `21–22/255`, pixel gradient mạnh chỉ `0.1–1.0%`) khiến FAST ngưỡng 20 chỉ bắt được `54–247 keypoints` và bỏ trống hoàn toàn mặt đường; thứ hai, đèn và vạch kẻ đường lặp lại làm sau ratio test và cross-check chỉ còn `5–9 matches` nhiều nhiễu; thứ ba, hai ảnh từ hai lần quét chiếu trụ khác hướng nên không tồn tại một Homography phẳng chung, 5 inliers bị co cụm trong chỉ **`2.7–5.3%`** diện tích ảnh A làm ma trận $H$ suy biến. Điều này chứng minh một giới hạn căn bản: **tăng tốc GPU không thể bù đắp dữ liệu thiếu đặc trưng hoặc sai lệch mô hình hình học**.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[85]`, `[86]`, `[88]`–`[91]`.
* **Transition:** Từ toàn bộ hành trình phát triển và phân tích giới hạn đó, hãy kéo xuống Mục 9 để tổng kết bài học và hướng tiếp theo.

---

## Scene 23: Lessons Learned and Future Work (`23:15–24:00` | 45 giây)
* **Vị trí Notebook / Cuộn tới:** Kéo xuống **`## 9. Kết luận`** → đọc và chỉ lần lượt **Cell `[92]`**, **Cell `[93]` (`@title Số liệu cho bài học`)**, **Cell `[94]` (`**Hạn chế.**`)** và **Cell `[95]` (`@title Số liệu cho hướng tiếp theo`)**.
* **Exact Action:** Chỉ vào danh sách 4 gạch đầu dòng `Bài học` (Cell `[92]`), lướt qua các con số đối chứng tại Cell `[93]`, rồi dừng tại **`Hạn chế`** (Cell `[94]`) và **`Số liệu cho hướng tiếp theo`** (Cell `[95]`): chỉ `H2D 10.94 ms (27.1%)`, `blur 20.7%`, `P1–P3 hai ảnh 19.86 ms (49.2% E2E)`.
* **Highlight trên màn hình:** `Bài học` (`[92]`–`[93]`): Profiling dẫn đường, FP64 đắt trên T4, Thread/Warp/Block cho kernel nhỏ, Workspace bền | `Hạn chế & Hướng tiếp theo` (`[94]`–`[95]`): Pinned H2D (`10.94 ms`), Shared-mem `blur` (`20.7%`), 2 CUDA streams A & B (`49.2%` E2E), song song hóa `countFeatures<<<1,1>>>` (`1.072 ms` ở 720p, Cell `[75]`), cải tiến chiếu trụ / đặc trưng cho cảnh đêm.
* **Full Narration:**
  > Kéo xuống **Mục 9 (`Kết luận`, Cells `[92]`–`[95]`)**, nhóm đúc kết 4 bài học thực chiến: (1) luôn để profiling dẫn đường thay vì tối ưu cảm tính; (2) tránh nghẽn FP64 bằng tính toán nguyên và FP32 có kiểm soát; (3) khớp chiến lược Thread/Warp/Block cho các kernel ít luồng như `describeWarp` và `selectRefineBlock`; và (4) quản lý bộ nhớ bền để không đánh mất công sức tối ưu kernel vào `cudaMalloc` và cấp phát host.
  >
  > Về **hạn chế** tại **Cell `[94]`**: hệ thống còn vướng giới hạn Homography với parallax hoặc ảnh chiếu trụ hai lần quét, feather chưa bù sáng hay lọc vật chuyển động, và mức 4K của 3 cặp chuẩn là ảnh phóng LANCZOS. Từ số đo V7 ở **Cell `[95]`**, nhóm đề xuất các **hướng tiếp theo chưa triển khai** rất rõ ràng: dùng **pinned staging cho H2D** (đang tốn `10.94 ms = 27.1%` E2E ở 4K), dùng **shared-memory tiling cho `blur`** (`20.7%` kernel), chạy **2 CUDA Streams** song song cho ảnh A và B ở P1–P3 (đang chạy nối tiếp mất `19.86 ms = 49.2%` E2E), song song hóa `countFeatures<<<1,1>>>` (`1.072 ms` ở 720p theo bảng Cell `[75]`), và nâng cấp mô hình chiếu trụ/thích nghi tương phản cho cảnh đêm.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[75]`, `[92]`, `[93]`, `[94]`, `[95]`.
* **Transition:** Sau cùng, hãy tóm lược lại toàn bộ kết quả đạt được để kết thúc bài trình bày.

---

## Scene 24: Conclusion (`24:00–24:30` | 30 giây)
* **Vị trí Notebook / Cuộn tới:** Có thể giữ tại **Mục `10` (`Cell [96]`–`[97]`: Tài liệu tham khảo, Khai báo AI & trạng thái kiểm tra toàn notebook PASS)** hoặc kéo lại lên **Cell `[0]` (`Thông tin nhóm`) / Cell `[80]`** làm màn hình kết.
* **Exact Action:** Chỉ nhanh vào **Cell `[97]` (`@title Kiểm tra và lưu báo cáo`)** hoặc kéo lên **Cell `[0]`** để hiện đầy đủ tên đồ án, 3 thành viên và link repo GitHub; giữ ổn định 3–5 giây cuối.
* **Highlight trên màn hình:** `Group 09 – Panorama Image Stitching with CUDA (V0–V7)` | `28/28` Synthetic, `63/63` Real | `71.0×` (720p V6) | `145.4×` (1080p V7) | `214.2×` (4K V7) | Repo `TruongQuangPhat/cuda-image-stitching` (`v-final`).
* **Full Narration:**
  > Tổng kết lại, Nhóm 09 đã thiết kế, cài đặt và kiểm chứng đầy đủ pipeline ghép ảnh Panorama từ phiên bản tuần tự **V0 đến V7** trên GPU CUDA. Toàn bộ mã nguồn đạt **`28/28`** phép kiểm tra tổng hợp, **`63/63`** phép kiểm tra ảnh thật chuẩn, và đạt tăng tốc End-to-End **`71.0×` ở 720p (V6), `145.4×` ở 1080p và `214.2×` ở 4K (V7)** trên Tesla T4 — toàn bộ mã nguồn và nhật ký thực nghiệm đã công khai tại repo `TruongQuangPhat/cuda-image-stitching` ở tag `v-final` kèm tài liệu tham khảo và khai báo AI ở Mục 10. Nhóm 09 xin cảm ơn thầy cô và các bạn đã theo dõi!
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[0]`, `[5]`, `[80]`, `[96]`, `[97]`; `README.md`.
* **Transition:** *(Kết thúc video)*.
