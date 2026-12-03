# PART 4 SCRIPT – KEY OPTIMIZATIONS AND LESSONS LEARNED
**Khung giờ:** `19:30–24:30` (**5 phút 00 giây** — yêu cầu đề: 4–6 phút)  
**Số cảnh:** Scenes 19–24 | **Người trình bày:** `[TBD – Chưa gán]`

---

## Scene 19: V2 and V3 (`19:30–20:30` | 1 phút)
* **Visual / Screen:** Khung hình V2 & V3 — Trích đoạn code `compactCorners` + `ResponseOrder` (trái) và nhánh `integer_sums` trong `harrisNms` (phải) + số liệu P2 và Amdahl của V2, V3.
* **Exact Action:** Chuyển sang khung hình V2 & V3. Highlight dòng `atomicAdd(count, 1)` và phép kiểm tra tràn số `4096 * 255^2` trong `harrisNms`.
* **On-screen Text:**
  * **V2 – Corner Compaction:** `compactCorners` (`atomicAdd`) → sort valid corners only | Deterministic (`a < b`) | 4K P2: `94.91 → 43.57 ms` (**×2.2**)
  * **V3 – Harris `int32`:** `max |sum| = 4096 × 255² = 2.66e8 < INT32_MAX` | 4K P2: `43.57 → 13.37 ms` (**×3.3**), `Response Δ = 0`
* **Full Narration:**
  > Mở đầu chuỗi tối ưu là **V2 và V3**, cùng nhắm vào P2. Ở **V1**, `thrust::sort` sắp xếp toàn bộ hàng triệu pixel mỗi octave dù đa số có response là `-FLT_MAX`. **V2** thêm kernel `compactCorners` dùng `atomicAdd` trên global counter `kept` để nén chỉ những pixel hợp lệ (`response != -FLT_MAX`) vào đầu mảng `indices`, D2H đúng 1 số nguyên `candidate_count` và chỉ sort đoạn rút gọn đó. Dù `atomicAdd` ghi theo thứ tự thread bất kỳ, comparator `ResponseOrder` phá vỡ hòa bằng chính chỉ số pixel `a < b`, nên đầu ra vẫn hoàn toàn tất định. Kết quả ở 4K: P2 giảm từ `94.91` xuống `43.57 ms` (**×2.2**), E2E tăng **×1.5**. Sang **V3**, để bỏ nghẽn FP64 trong `harrisNms`, vòng cộng 49 phần tử `double` được thay bằng `int32`: vì sai phân trung tâm nằm trong `[-255, +255]` và tổng trọng số 7×7 là `4096`, giá trị tuyệt đối lớn nhất của tổng chỉ là `4096 × 255² ≈ 2,66×10⁸`, nhỏ hơn gần 8 lần giới hạn `INT32_MAX` (`2,14×10⁹`) nên hoàn toàn không tràn số. Sau đó mới chia một lần cho `4096 × 510²`, giúp P2 ở 4K giảm thêm **×3.3** (xuống `13.37 ms`) mà `Response Δ` so với V0 vẫn bằng **0** tuyệt đối.
* **Source / Evidence:** `src/cuda_stitching.cu:290-334`, `L677-686`; `Group09_Final.ipynb` Cells `[25]`, `[35]`, `[36]`.
* **Transition:** Sau khi P2 được thu gọn hơn 7 lần, P6 và bộ nhớ trở thành tâm điểm của V4 và V5.

---

## Scene 20: V4 and V5 (`20:30–21:15` | 45 giây)
* **Visual / Screen:** Khung hình V4 & V5 — Trái: `renderFp32`/`sampleF` + P6 `24.03 → 1.65 ms` (×14.6). Phải: Sơ đồ `Workspace` (`Arena [ThrustScratch | Fixed Buffers]`, `panorama_`, `cudaMallocHost`) + bảng so `cudaMalloc` 116 → 0.4 lần.
* **Exact Action:** Chuyển sang khung hình V4 & V5. Chỉ vào sơ đồ `Arena` và so sánh `alloc_path_ms` V4 (`32.51 ms`) vs V5 (`3.45 ms`).
* **On-screen Text:**
  * **V4 – FP32 Rendering:** `renderFp32()` & `sampleF()` | 4K P6: `24.03 → 1.65 ms` (**×14.6**), `MAE ≤ 0.0033`
  * **V5 – Persistent Workspace:** `Arena` (256B align) + `ThrustScratch` + `panorama_` + `cudaMallocHost` | 4K `alloc_path`: `32.51 → 3.45 ms` (**×9.4**), `0` allocs in timed runs, **byte-identical to V4**
* **Full Narration:**
  > Ở **V4**, toàn bộ phép chiếu, nội suy bilinear và tính trọng số feather trong `renderFp32()` được chuyển sang **FP32** thay cho FP64. Vì sai số tọa độ FP32 nhỏ hơn nhiều so với 1 mức xám, P6 ở 4K giảm vọt từ `24.03` xuống **`1.65 ms` (×14.6)**, đổi lại độ lệch MAE trên ảnh thật chỉ tăng từ 0 lên tối đa **0.003293** mức xám (rất xa ngưỡng `1.0`). Khi kernel đã nhanh, ở V4 phần cấp phát và output phía host phình ra chiếm **43.6% E2E** ở 4K (`116` lần `cudaMalloc/Free` mỗi lượt). **V5** giải quyết triệt để bằng `Workspace` bền cấp phát 1 lần ở warm-up và tái dùng ở mọi lượt sau: một `Arena` căn 256 byte dùng bump-pointer chứa cả `ThrustScratch` (cấp cho `thrust::cuda::par`) lẫn các buffer cố định; một buffer `panorama_` thiết bị tái dùng theo kích thước lớn nhất; và một buffer **`cudaMallocHost` pinned output** để DMA chép thẳng D2H bằng `cudaMemcpyAsync`. Kết quả ở 4K: số lần cấp phát trong lượt đo giảm về **0**, `alloc_path_ms` giảm **×9.4** (`32.51 → 3.45 ms`), E2E warm tăng **×1.7** (cold `74.40 ms` vs warm `43.97 ms`), và output khớp **từng byte** với V4.
* **Source / Evidence:** `src/cuda_stitching.cu:31-235`, `L617-651`, `L759-778`, `L856-865`; `Group09_Final.ipynb` Cells `[45]`, `[55]`, `[57]`.
* **Transition:** Tiếp theo, nhóm giải quyết hai nút thắt ở ảnh nhỏ là V6 và V7.

---

## Scene 21: V6 and V7 (`21:15–22:15` | 1 phút)
* **Visual / Screen:** Khung hình V6 & V7 — Trái: sơ đồ `describeWarp` (1 warp/keypoint, 32 lanes → shuffle → ballot). Phải: sơ đồ `scoreWarps` (1 warp/hypothesis) + `selectRefineBlock<<<1,256>>>` (Shared Memory reductions + Thread 0 Jacobi).
* **Exact Action:** Chuyển sang khung hình V6 & V7. Chỉ lần lượt bên trái (V6 song song nội bộ keypoint) rồi sang bên phải (V7 song song đánh giá/chọn RANSAC), khoanh hộp `Thread 0: Jacobi 9×9`.
* **On-screen Text:**
  * **V6 – 1 Warp / Keypoint (`describeWarp`):** Parallelism *inside* a keypoint (`500×128`) | `__shfl_down_sync`, `__shfl_sync`, 8× `__ballot_sync` | 720p P3: **×3.3**, **byte-identical to V5**
  * **V7 – Cooperative P5:** `scoreWarps` (1 warp / hypothesis) + `selectRefineBlock<<<1,256>>>` (Shared Mem `blockReduce`, `__ballot_sync` inliers, parallel $A^T A$) | **Thread 0:** Jacobi 9×9 | P5: **×1.5** (720p), **×1.7** (1080p)
* **Full Narration:**
  > Ở **V6** và **V7**, hai tối ưu nhắm vào các kernel bị chặn số lượng thread ở ảnh nhỏ nhưng có cách chia việc khác nhau rõ rệt: **V6** tăng song song **bên trong mỗi keypoint**, còn **V7** tăng song song trong **đánh giá và lựa chọn 2.000 mô hình RANSAC**. Cụ thể ở **V6 (`describeWarp`)**, thay vì 1 thread/keypoint (tối đa 2.000 threads), mỗi keypoint được giao cho **1 warp 32 lanes** (500 blocks × 128 threads): 31 lane đầu chia 31 cột tính moments `long long` rồi gộp bằng **`__shfl_down_sync`**, lane 0 tính `atan2f` và phát góc bằng **`__shfl_sync`**, sau đó 8 vòng mỗi vòng 32 lanes đánh giá song song 32 phép so sánh BRIEF và đóng gói thẳng bằng **`__ballot_sync`** — giúp P3 ở 720p tăng **×3.3** (`5.92 → 1.81 ms`) và giống V5 từng byte. Sang **V7**, để xóa nút thắt `selectModel<<<1,1>>>`, `hypotheses` chỉ fit DLT; kernel **`scoreWarps`** giao **1 warp (32 lanes) chấm mỗi hypothesis** nhảy stride trên danh sách match và gộp bằng `__shfl_down_sync`. Sau đó **`selectRefineBlock<<<1,256>>>`** dùng **Shared Memory** (`pick[256]`, `sum_d[256]`, `warp_total[8]`, `upper[45]`) thực hiện song song theo block: chọn `best` theo `better()`, gom inliers giữ thứ tự bằng `__ballot_sync` + `__popc`, và cộng dồn $A^T A$ bằng `blockReduce`. Riêng **Jacobi 9×9** nhỏ (`solveDlt`) và kiểm tra chấp nhận cuối cùng vẫn chạy **tuần tự trên Thread 0**, rồi cả block chấm lại model refit. Kết quả P5 tăng **×1.5** ở 720p và **×1.7** ở 1080p, đưa V7 đạt E2E **14.82 ms** và **15.14 ms**.
* **Source / Evidence:** `src/cuda_stitching.cu:396-432`, `L479-608`, `L698`, `L809-813`; `Group09_Final.ipynb` Cells `[65]`, `[67]`, `[75]`, `[77]`, `[78]`.
* **Transition:** Dù đạt tăng tốc tới 227×, pipeline này không phải lúc nào cũng thành công — hãy cùng phân tích thẳng thắn failure case và giới hạn của hệ thống.

---

## Scene 22: Failure Case and Limitations (`22:15–23:15` | 1 phút)
* **Visual / Screen:** Khung hình Failure Case & Limitations — Hình thật `night_challenging` tăng sáng ×4 kèm vòng tròn keypoints, matches và dấu `×` inliers bị từ chối (Cell `[89]`) + bảng số liệu Cell `[88]`.
* **Exact Action:** Chuyển sang khung hình Failure Case & Limitations. Chỉ vào vùng mặt đường tối không có điểm xanh nào, chỉ vào 5 điểm matches sai lạc giữa đèn/xe máy, và bảng thống kê `2.7–5.3% BBox`.
* **On-screen Text:**
  * **Failure Case: `night_challenging` (V0–V7 fail at P5):** Brightness `21–22/255` | Strong `|∇|`: `0.1–1.0%` | KPs: `54–247` | Matches: `5–9` | **Inliers: `5`** (`2.7–5.3%` area)
  * **Takeaway:** GPU speedup cannot fix insufficient input features or cylindrical model mismatch
* **Full Narration:**
  > Đây là ca thất bại **`night_challenging`** — và cả V0 lẫn V1–V7 đều dừng lại ở P5 với cùng lý do: *Projective horizon intersects image B*. Phân tích định lượng cho thấy ba nguyên nhân kỹ thuật rõ ràng. Thứ nhất, ảnh quá tối (độ sáng trung bình chỉ **21–22/255**, pixel gradient mạnh chỉ **0.1–1.0%**), khiến FAST ngưỡng cố định 20 chỉ tìm được **54–247 keypoints** (2.7–12.3% quota) và bỏ trống toàn bộ mặt đường. Thứ hai, vạch kẻ đường và dãy đèn lặp lại gây nhập nhằng descriptor: sau ratio test và cross-check chỉ còn **5–9 matches**, phần lớn là match sai. Thứ ba, hai ảnh cắt từ hai lần quét panorama chiếu trụ khác hướng nên vạch đường cong ngược nhau; 5 inliers tìm được chỉ co cụm trong **2.7–5.3% diện tích ảnh A**, không ràng buộc được toàn cảnh nên H suy biến. Điều này chứng minh bài học học thuật quan trọng: **tăng tốc GPU không thể khắc phục dữ liệu đầu vào thiếu thông tin hoặc mô hình Homography phẳng không phù hợp với phép chiếu trụ**. Ngoài ra, hệ thống hiện tại cũng chưa bù sáng hay xử lý vật chuyển động (như bóng người mờ ở `building_standard`), và ảnh 4K standard là ảnh phóng LANCZOS.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[86]`, `[88]`–`[91]`, `[94]`.
* **Transition:** Từ toàn bộ quá trình thiết kế, đo đạc và phân tích lỗi, nhóm đã rút ra những bài học và định hướng nào tiếp theo?

---

## Scene 23: Lessons Learned and Future Work (`23:15–24:00` | 45 giây)
* **Visual / Screen:** Khung hình Lessons Learned & Future Work — 2 cột rõ ràng: cột trái **Lessons Learned** (đã chứng minh), cột phải **Future Work** (chưa triển khai, kèm số đo nền từ Cell `[95]`).
* **Exact Action:** Chuyển sang khung hình Lessons Learned & Future Work. Nhấn mạnh ranh giới rõ ràng giữa bài học từ kết quả đã làm và các đề xuất hướng phát triển tương lai.
* **On-screen Text:**
  * **Lessons Learned:** 1. Profile first | 2. Memory/alloc matters | 3. Thread/Warp/Block mapping | 4. Guard precision & correctness | 5. E2E ≠ Kernel time
  * **Future Work *(Not yet implemented)*:** Pinned H2D (`11.48 ms` 4K) | Shared-mem `blur` (`20.8%`) | 2 CUDA Streams A & B (P1–P3 `49.1%`) | Parallel `countFeatures` | Adaptive/cylindrical model
* **Full Narration:**
  > Tổng kết lại, nhóm rút ra 5 bài học thực chiến: luôn **profile trước khi tối ưu** để đánh trúng nút thắt thật; **quản lý bộ nhớ** (`V5`) quyết định không kém tính toán thuần túy; ánh xạ công việc hợp lý ở mức **Thread/Warp/Block** (`V6`, `V7`) giải quyết giới hạn độ bão hòa ở ảnh nhỏ; **kiểm soát độ chính xác** (`V3`, `V4`) và **kiểm chứng tự động chặt chẽ** giúp tối ưu mạnh tay mà vẫn đúng; và luôn phân biệt **E2E** với **Kernel time**. Về **hướng phát triển tương lai** *(chưa triển khai trong bản hiện tại)*, số đo V7 ở 4K cho thấy 4 hướng cải tiến trực tiếp: dùng **pinned staging** cho ảnh đầu vào để giảm H2D (hiện chiếm 11.48 ms = 27.5% E2E); áp dụng **shared-memory tiling cho kernel `blur`** (đứng hạng 1 Nsight 4K với 20.8% kernel); chạy **hai CUDA Streams** song song cho ảnh A và B ở P1–P3 (hiện chạy nối tiếp tốn 20.54 ms = 49.1% E2E); song song hóa các kernel còn tuần tự như **`countFeatures<<<1,1>>>`** (1.06 ms ở 720p); và nâng cấp bộ dò đặc trưng thích nghi tương phản / mô hình chiếu trụ cho cảnh đêm.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[75]`, `[92]`, `[93]`, `[94]`, `[95]`.
* **Transition:** Sau cùng là phần tổng kết đồ án của nhóm.

---

## Scene 24: Conclusion (`24:00–24:30` | 30 giây)
* **Visual / Screen:** Khung hình Conclusion — Tóm tắt 4 cột mốc (`V0→V7`, `28/28 & 63/63` checks, `79.8× / 161.1× / 227.4×` trên Tesla T4), link GitHub repo & thông tin nhóm.
* **Exact Action:** Chuyển sang khung hình Conclusion. Kết thúc chậm rãi, rõ ràng; giữ màn hình kết thúc 3–5 giây cuối trước khi dừng video.
* **On-screen Text:**
  * **Group 09 – Panorama Image Stitching with CUDA (V0–V7)**
  * Verified: `28/28` Synthetic | `63/63` Real | Speedup (Tesla T4): `79.8×` (720p) | `161.1×` (1080p) | `227.4×` (4K)
  * Repo: `TruongQuangPhat/cuda-image-stitching` (`v-final`) — **Thank you!**
* **Full Narration:**
  > Như vậy, Nhóm 09 đã hoàn thành thiết kế, hiện thực và kiểm chứng toàn diện pipeline ghép ảnh Panorama qua 8 phiên bản **V0 đến V7** bằng C++17 và CUDA. Toàn bộ mã nguồn đạt 28/28 phép kiểm chứng tổng hợp, 63/63 phép kiểm chứng ảnh thật chuẩn, đạt tăng tốc **79.8× ở 720p, 161.1× ở 1080p và 227.4× ở 4K** trên Tesla T4, đồng thời mang lại cho chúng em kinh nghiệm thực tế sâu sắc về lập trình GPU song song hướng dữ liệu và đo đạc hiệu năng. Chúng em xin cảm ơn thầy cô và các bạn đã theo dõi phần trình bày của **Nhóm 09 – Panorama Image Stitching with CUDA**.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[5]`, `[80]`, `[96]`; `README.md`.
* **Transition:** *(Kết thúc video)*.
