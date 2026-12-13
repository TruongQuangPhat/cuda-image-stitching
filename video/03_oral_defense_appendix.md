# Phụ lục chuẩn bị vấn đáp
*(Phụ lục chuẩn bị vấn đáp / phản biện với giảng viên — KHÔNG đưa vào thời lượng video 24:30)*

---

## Câu 1: Vì sao pipeline dùng homography?
* **Trả lời gợi ý:** Một ma trận Homography $3\times 3$ (8 bậc tự do) mô tả chính xác phép biến đổi giữa hai ảnh khi cảnh gần phẳng (planar scene) hoặc khi camera chỉ xoay quanh tâm quang học (pure rotation, không tịnh tiến làm thay đổi thị sai). Nó gọn nhẹ, dễ ước lượng song song trên GPU bằng Normalized DLT + RANSAC (P5) và dễ chiếu ngược từng pixel (P6). Hạn chế đã thấy trên thực tế: khi có parallax gần (`school_standard`, 2 ảnh chụp rời) hoặc khi hai ảnh bị chiếu trụ theo hai hướng khác nhau (`night_challenging`), homography không thể khớp chính xác toàn cục.
* **Bằng chứng:** `Group09_Final.ipynb` Cells `[2]`, `[88]`, `[92]`; `geometry.h:59-70`.

## Câu 2: Vì sao cần V0 tuần tự trên CPU làm mốc so sánh?
* **Trả lời gợi ý:** `V0` (`pipeline.cpp::sequential()`) đóng hai vai trò bắt buộc: (1) là **mẫu số chung** trên cùng thuật toán, cùng tham số (`params.h`) và cùng dữ liệu để đo speedup công bằng (`T_V0 / T_Vn`); (2) là **chuẩn tham chiếu đúng đắn (oracle)** để kiểm tra mọi tầng của `V1`–`V7` (hash grayscale, hash 8 tầng pyramid, tọa độ keypoint, góc, descriptor, match indices, H projection và pixel MAE). Không có V0 cùng chuẩn thuật toán thì speedup không có nghĩa và không chứng minh được GPU không làm sai kết quả.
* **Bằng chứng:** `pipeline.cpp:103-174`; `final_support.py:399-457`; Đề bài Section 3.4.

## Câu 3: Vì sao V2 nhanh hơn V1?
* **Trả lời gợi ý:** Ở `V1`, sau `fast` và `harrisNms`, mỗi octave gọi `thrust::sequence` và `thrust::sort` trên **toàn bộ $W\times H$ pixel** (ví dụ ở 4K là hơn 8,29 triệu phần tử ở octave 0), dù phần lớn pixel có `response = -FLT_MAX`. `V2` thêm kernel `compactCorners` dùng `atomicAdd` nén chỉ những pixel hợp lệ (`response != -FLT_MAX`) vào đầu mảng `indices`, D2H một scalar `candidate_count` và chỉ gọi `sortRange` trên đúng `candidate_count` phần tử. Khối lượng sort giảm theo tỉ lệ corner/pixel nên P2 ở 4K giảm từ `91.39` xuống `43.55 ms` (**×2.1**). Thứ tự vẫn tất định nhờ comparator `ResponseOrder` phá vỡ hòa bằng `a < b`.
* **Bằng chứng:** `cuda_stitching.cu:325-334`, `L678-687`; `Group09_Final.ipynb` Cell `[25]`.

## Câu 4: Vì sao V4 có MAE nhỏ so với V0?
* **Trả lời gợi ý:** `V0`–`V3` thực hiện phép chiếu nghịch đảo $H^{-1}$, nội suy song tuyến tính và trọng số feather trong P6 bằng `double` (FP64), còn `V4`–`V7` chuyển toàn bộ tính toán trong `renderFp32()` / `sampleF()` sang `float` (FP32) để tránh nghẽn FP64 (1/32–1/64 thông lượng FP32 trên Tesla T4). Khi một giá trị màu sau nội suy nằm sát ranh giới làm tròn `.5` (ví dụ `127.49999` vs `127.50001`), sai số FP32 làm hàm `rintf` đẩy lên/xuống 1 mức xám ở một tỉ lệ rất nhỏ pixel. Trên toàn ảnh thật, `image_mae` tối đa chỉ là **`0.003293`** (tức chưa đến 0.33% số pixel lệch 1 mức xám, rất xa giới hạn `≤ 1.0`).
* **Bằng chứng:** `cuda_stitching.cu:617-651`; `Group09_Final.ipynb` Cell `[43]`, `[46]`.

## Câu 5: Vì sao workspace bền có ích?
* **Trả lời gợi ý:** Ở `V4`, kernel đã thu gọn còn `28.58 ms` ở 4K, nên chi phí cấp phát và truyền dữ liệu ngoài kernel nổi lên chiếm **44.3% E2E** (`31.55 ms`): `116` lần `cudaMalloc/cudaFree` mỗi lượt (`1.95 ms`), cấp phát + zero-fill `std::vector` trên host (`20.23 ms`), và D2H qua bộ nhớ pageable (`9.37 ms`). `V5` giữ một `Workspace` bền qua các lần gọi (`Arena` bump-pointer + `ThrustScratch` + `panorama_` tái dùng + `cudaMallocHost` pinned output), đưa số lần cấp phát ở các lượt đo về **0**, rút `host_output_ms` từ `20.23` xuống `8.04e-05 ms` và giảm `d2h_ms` từ `9.37` xuống `3.45 ms` nhờ DMA trực tiếp không qua staging. Đánh đổi là lần gọi đầu (`cold_e2e_ms = 79.90 ms`) gánh chi phí cấp phát, nên tối ưu phát huy mạnh nhất khi xử lý nhiều cặp ảnh liên tiếp.
* **Bằng chứng:** `cuda_stitching.cu:31-228`, `L759-778`, `L856-865`; `Group09_Final.ipynb` Cells `[48]`, `[55]`, `[57]`.

## Câu 6: Vì sao một warp mỗi keypoint giúp P3 nhanh hơn?
* **Trả lời gợi ý:** Số keypoint tối đa mỗi ảnh bị chặn bởi `kMaxFeatures = 2000`. Do đó ở `V1`–`V5`, kernel `describe` (1 thread/keypoint) chỉ launch tối đa 2.000 threads (trong đó từng octave còn ít hơn nữa), không đủ tạo độ song song che trễ bộ nhớ và khiến P3 không giảm theo độ phân giải (5.97 ms = 28.1% E2E ở 720p). `V6` (`describeWarp`) giao **1 warp (32 lanes) cho mỗi keypoint**, tăng số thread lên **32×** (`500` blocks × `128` threads): 31 lane cộng 31 cột moments song song và dùng `__shfl_down_sync` + `__shfl_sync` (không cần shared memory), rồi 32 lanes đánh giá song song 32 phép so sánh mỗi vòng và đóng gói trực tiếp bằng `__ballot_sync`. Nhờ đó P3 tăng **×3.8** ở 720p (`5.97 → 1.56 ms`).
* **Bằng chứng:** `cuda_stitching.cu:396-432`, `L698`; `Group09_Final.ipynb` Cells `[60]`, `[67]`, `[68]`.

## Câu 7: Vì sao V7 vẫn giải Jacobi trên thread 0?
* **Trả lời gợi ý:** Ma trận chuẩn tắc $A^T A$ trong Normalized DLT chỉ có kích thước cố định rất nhỏ **$9 \times 9$** (chứa 36 phần tử ngoài đường chéo trên mỗi sweep). Với quy mô chỉ 9×9, việc tính song song vòng quay Jacobi qua Shared Memory sẽ tốn rất nhiều `__syncthreads()` cho từng cặp `(p, q)` mà không mang lại lợi ích hiệu năng, đồng thời giữ `solveDlt()` dùng chung nguyên vẹn từ `geometry.h` trên Thread 0 giúp đảm bảo tính ổn định số và khớp hoàn toàn với `V0`. Ngược lại, các phần phụ thuộc số lượng inliers/hypotheses lớn ($O(N)$ theo 2.000 hypotheses và $N$ inliers) — gồm `scoreWarps`, chọn `best`, thu thập `inliers`, cộng dồn 45 phần tử $A^T A$, và chấm lại model refit — đều đã được song song hóa ở mức warp và block.
* **Bằng chứng:** `cuda_stitching.cu:562-607`; `geometry.h:78-112`, `L148-182`.

## Câu 8: Vì sao speedup tăng ở 4K?
* **Trả lời gợi ý:** Speedup tăng từ `66.3×` (V7 ở 720p; V6 đạt `71.0×`) lên `145.4×` (1080p) và `214.2×` (4K) **không phải vì GPU chạy nhanh hơn ở 4K** (`40.35 ms` > `16.19 ms`), mà vì tỉ lệ tăng chi phí của CPU lớn hơn rất nhiều so với GPU khi số pixel tăng 9×:
  1. Trên **CPU V0**, các stage theo pixel (`P1`, `P2`, `P6`) chiếm phần áp đảo (88.7% E2E ở 4K) nên thời gian V0 tăng từ `1.07 s` lên `8.64 s` (~8×).
  2. Trên **GPU V7**, các stage có khối lượng cố định (`P3`, `P4`, `P5` bị chặn bởi 2.000 KPs / 2.000 hypotheses) và launch overhead tạo một mức sàn ~7.9 ms ở 720p (`5.1–7.9 ms` trên 3 mức); khi lên 1080p chi phí pixel tăng thêm rất ít nên E2E gần như phẳng (`16.19 → 15.46 ms`), và đến 4K E2E tăng lên `40.35 ms` (~2.5× so với 720p), chậm hơn nhiều so với mức tăng ~8× của CPU.
* **Bằng chứng:** `Group09_Final.ipynb` Cells `[8]`, `[75]`, `[80]`, `[85]`.

## Câu 9: Vì sao `night_challenging` thất bại?
* **Trả lời gợi ý:** Thất bại đến từ **đặc trưng dữ liệu và giới hạn mô hình hình học**, không phải lỗi lập trình hay thiếu song song: (1) độ sáng quá thấp (`21–22/255`) và ít kết cấu (`|∇|>10` chỉ `0.1–1.0%`) làm FAST ngưỡng cố định 20 chỉ bắt được `54–247` điểm và trống toàn bộ mặt đường; (2) vạch kẻ đường & đèn lặp làm sau ratio test và cross-check chỉ còn `5–9` matches nhiều nhiễu; (3) hai ảnh từ hai lần quét panorama chiếu trụ khác hướng nên không tồn tại một Homography phẳng chung; 5 inliers co cụm trong `2.7–5.3%` diện tích ảnh A tạo ra $H$ suy biến (đường chân trời cắt ngang ảnh B), bị bước `canvas()` từ chối hợp lệ ở P5 trên cả `V0`–`V7`.
* **Bằng chứng:** `Group09_Final.ipynb` Cells `[90]`–`[93]`; `geometry.h:269-272`.

## Câu 10: Vì sao một số bản tối ưu có E2E mean cao hơn bản trước?
* **Trả lời gợi ý:** Cell `[82]` (`noise`) thống kê cả **9 trường hợp** bản sau có E2E mean cao hơn bản trước (ví dụ ở 720p V7 `16.19 ms` vs V6 `15.11 ms`). Có hai nguyên nhân đã được chứng minh bằng dữ liệu:
  1. **Dao động giữa các lượt đo / tiến trình trên GPU dùng chung:** Ở ca byte-identical `V6 vs V5` trên `school_standard/4K`, `p3_ms` thực tế giảm mạnh (`6.43 → 3.93 ms`) và `min E2E` của V6 vẫn thấp hơn V5 (`37.02 vs 38.37 ms`), nhưng giá trị `mean` bị kéo lên (`45.10 vs 41.74 ms`) bởi dao động ở `p2_ms` (`+2.90 ms`).
  2. **Nhiễu ở stage không sửa:** Ở 4 cấu hình của `V7 vs V6` (`river_standard/4K`, `river_standard/720p`, `school_standard/1080p`, `school_standard/720p`), thành phần tăng nhiều nhất là `p2_ms` (stage V7 không sửa), trong khi `p5_ms` vẫn giảm ở 3 cấu hình (`4.69 → 3.44 ms`, `5.77 → 4.71 ms`, `3.07 → 2.86 ms`); còn ở `building_standard/1080p` dù cột đổi nhiều nhất theo trị tuyệt đối là `p5_ms` (`3.15 → 2.50 ms`), phần E2E tăng nằm ở các stage V7 không sửa.
  3. **Vì sao trung bình 10 lượt không khử được độ lệch giữa hai block:** Mười lượt của một version chạy liền nhau trong một block đo nên chịu chung trạng thái của máy đo; trung bình khử nhiễu giữa các lượt nhưng giữ độ lệch của cả block. V6 và V7 đo ở hai block khác nhau, nên chênh lệch mean = hiệu quả của V7 + độ lệch giữa hai block. Ở 720p, P2–P4 dùng chung code và cho cùng keypoint, cùng match nhưng lệch `1.694 ms` (`7.691 → 9.385 ms`), lớn hơn mức P5 giảm `0.67 ms` (`5.002 → 4.336 ms`). Nsight trên `school_standard` cho thấy cùng kernel, cùng dữ liệu lệch giữa hai block theo cả hai chiều: ở 720p Thrust sort `2.458 → 2.566`, describeWarp `1.5 → 1.566`, countFeatures `1.031 → 1.072` ms/lượt (khoảng +4%); ở 4K blur `5.995 → 4.698`, fast `4.66 → 3.567`, harrisNms `2.687 → 2.2`, Thrust sort `3.368 → 2.652` ms/lượt (−18% đến −23.5%). Vì vậy bảng speedup không cho biết bản nào nhanh hơn ở 720p.
  4. **Đo xen kẽ trong phiên bổ sung trả lời câu đó:** cell `interleaved` (ngay sau cell `noise`) đọc phiên đo V6/V7 xen kẽ trong cùng phiên, 20 vòng × 3 mức × 3 cặp × warm-up {1, 120}. Với 120 warm-up, hiệu E2E V7 − V6 là `−0.952` [−1.201, −0.919] ms ở 720p, `−0.901` [−1.064, −0.816] ms ở 1080p và `−0.973` [−1.283, −0.774] ms ở 4K (CI 95%): V7 nhanh hơn ở cả ba mức. P2–P4 của hai bản bằng nhau (hiệu trong `−0.003…+0.017 ms`), phần chênh đến từ P5 (`−0.926 / −0.821 / −0.731 ms`). Ở 4K, phiên này bị power cap như nhau cho hai bản: 120/120 tiến trình có lượt bị power cap, hiệu xung V7 − V6 theo cặp có median 0 MHz.
* **Bằng chứng:** `Group09_Final.ipynb` Cells `[65]`, `[68]`, `[75]`, `[78]`, `[82]`, `[84]`, `[85]`; `docs/analysis/p2_p4_offset.md` Mục 6; `final_support.py:1185-1229` (`noise`), `block_tie` trong cùng file.

---

## Câu hỏi phụ dự phòng

### Câu 11: Vì sao `V5+` không tính bước copy từ pinned `host_panorama` sang `std::vector` vào `e2e_ms`?
* **Trả lời gợi ý:** Tại mốc kết thúc `e2e_ms` ([cuda_stitching.cu:864](../src/cuda_stitching.cu#L864)), toàn bộ dữ liệu ảnh panorama đã được truyền DMA xong và nằm sẵn trong bộ nhớ host (tại con trỏ `host_panorama` cấp bằng `cudaMallocHost`) — hoàn toàn tương đương với mốc dữ liệu đã về tới host ở `V1`–`V4`. Việc sao chép tiếp vào `std::vector` trong `PipelineResult` chỉ phục vụ hàm `io::writeImage()` ghi file ra đĩa, vốn là thao tác I/O nằm ngoài phạm vi đo `e2e_ms` của mọi phiên bản. Nếu phần mềm gọi thư viện tiêu thụ trực tiếp buffer pinned thì không tốn bản sao này.

### Câu 12: Vì sao `countFeatures<<<1,1>>>` ở `V7` 720p vẫn mất tới `1.072 ms` (`7.8%` kernel time)?
* **Trả lời gợi ý:** `countFeatures` ([cuda_stitching.cu:358-362](../src/cuda_stitching.cu#L358-L362)) vẫn là kernel đơn luồng `<<<1,1>>>` từ `V1`, đọc tuần tự 2.000 struct `Feature` của ảnh A và 2.000 struct của ảnh B trên global memory để đếm `na, nb`. Nhóm giữ nguyên để không thêm bước đồng bộ phức tạp và đã đưa việc song song hóa các kernel còn tuần tự (`countFeatures`, `gather`) vào mục **Future Work**.
