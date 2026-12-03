# PART 2 SCRIPT – LIVE DEMONSTRATION
**Khung giờ:** `04:45–12:15` (**7 phút 30 giây** — yêu cầu đề: 6–9 phút)  
**Số cảnh:** Scenes 6–12 | **Người trình bày:** `[TBD – Chưa gán]`  
*(Tham chiếu lệnh chi tiết trong [05_live_demo_runbook.md](file:///Users/cyhapun/Documents/Lập%20trình%20song%20song/Final/cuda-image-stitching/video/05_live_demo_runbook.md))*

---

## Scene 6: Environment and Hardware (`04:45–05:30` | 45 giây)
* **Visual / Screen:** Màn hình Terminal / Colab cell đang chạy trực tiếp (Font chữ to ≥ 16pt), hiển thị output của `git rev-parse`, `nvidia-smi`, `nvcc --version`.
* **Exact Action:** Chuyển sang cửa sổ Google Colab. Chạy cell/lệnh kiểm tra GPU, CUDA compiler và git commit hiện tại của repo.
* **On-screen Text:**
  * **Live Demo – Environment**
  * Platform: Google Colab | GPU: NVIDIA Tesla T4 (15360 MiB) | Source tag: `v-final`
* **Full Narration:**
  > Đây là môi trường thực nghiệm trực tiếp của nhóm trên **Google Colab**. Khi kiểm tra phần cứng bằng `nvidia-smi`, hệ thống cấp cho chúng em GPU **NVIDIA Tesla T4** với 15.360 MiB VRAM. Mã nguồn được checkout đúng tại tag nộp bài `v-final` của nhóm, và trình biên dịch `nvcc` đã sẵn sàng. Việc kiểm tra commit và phần cứng ngay đầu phiên giúp đảm bảo mọi lượt chạy demo sau đây đều có thể truy vết và tái lập chính xác.
* **Source / Evidence:** `final_support.py:256-268`; `Group09_Final.ipynb` Cell `[1]`; `README.md:84-90`.
* **Transition:** Sau khi xác nhận phần cứng và mã nguồn, bước tiếp theo là biên dịch chương trình và xem giao diện dòng lệnh.

---

## Scene 7: Build and Execution (`05:30–06:20` | 50 giây)
* **Visual / Screen:** Colab Terminal hiển thị cây thư mục `src/`, lệnh compile `nvcc` đang chạy và output `./build/stitch --help`.
* **Exact Action:** Chạy lệnh build biên dịch 6 file nguồn Final thành `./build/stitch`, sau đó chạy `./build/stitch --help` để hiện rõ các cờ CLI.
* **On-screen Text:**
  * **Build & CLI:** `nvcc -std=c++17 -O2 --fmad=false -ffp-contract=off ... -o build/stitch`
  * `--version <0..7>` | `--runs N` | `--threshold PX`
* **Full Narration:**
  > Từ thư mục `src/`, chúng em biên dịch duy nhất 6 translation unit của bản Final gồm `main.cu`, `cuda_stitching.cu`, `pipeline.cpp`, `stb_impl.cpp`, `orb.cpp` và `matching.cpp` thành một binary duy nhất `./build/stitch`. Trong lệnh `nvcc`, hai cờ quan trọng là `--fmad=false` và `-ffp-contract=off` để vô hiệu hóa việc gộp phép nhân-cộng FMA tự động, giúp phép toán số thực giữa CPU và GPU nhất quán khi kiểm chứng. Khi chạy `--help`, một executable này hỗ trợ chọn `--version` từ `0` đến `7`, `--runs` cho số lượt đo sau warm-up, `--threshold` cho ngưỡng RANSAC và xuất JSON metrics lẫn trace chẩn đoán.
* **Source / Evidence:** `README.md:36-69`; `src/pipeline.cpp:177-186`; `src/final_support.py:144-164`.
* **Transition:** Binary đã build xong; bây giờ hãy cùng kiểm tra cặp ảnh đầu vào sẽ dùng cho màn demo trực tiếp.

---

## Scene 8: Input Images (`06:20–07:00` | 40 giây)
* **Visual / Screen:** Colab hiển thị thông tin file `dataset/final/river_standard/medium/{a,b}.ppm` (`1920×1080`) và render xem trước hai ảnh A, B cạnh nhau.
* **Exact Action:** Mở/hiển thị nhanh cặp ảnh `river_standard/medium` (`a.ppm` và `b.ppm`). Dùng chuột chỉ vùng cầu Phú Mỹ và bờ sông nằm trong vùng overlap của cả hai ảnh.
* **On-screen Text:**
  * **Demo Pair:** `river_standard` (1080p / `1920×1080`)
  * Native resolution (`upscaled = False`) | Threshold: `7.2 px` (`3.0 × 1920 / 800`)
* **Full Narration:**
  > Để phần demo trực tiếp chạy gọn và dễ quan sát chất lượng ảnh ở độ phân giải Full HD, nhóm chọn cặp **`river_standard` mức `medium` (1920×1080)**. Đây là hai ảnh cắt từ hai lần quét panorama độc lập tại cầu Phú Mỹ; ảnh gốc đạt chuẩn 1080p nên không bị phóng nội suy ở mức này. Các bạn có thể thấy phần nhịp cầu dây văng, mặt sông và dải cây ven bờ bên phải của ảnh A xuất hiện lại ở nửa trái ảnh B — đó chính là vùng chồng lấp để thuật toán tìm điểm chung và ghép lại thành một khung cảnh toàn cảnh.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[3]`, Cell `[85]`; `final_support.py:84-85`; `make_crops.py:19`.
* **Transition:** Trước tiên, nhóm sẽ chạy phiên bản tuần tự V0 trên CPU làm mốc đối chứng.

---

## Scene 9: Sequential CPU Execution (`07:00–08:00` | 1 phút)
* **Visual / Screen:** Terminal chạy `./build/stitch ... --version 0 --runs 1 --threshold 7.2 --metrics output/demo/v0.json` và chờ hoàn tất (~2.4s/lần, gồm 1 warm-up + 1 timed run); sau đó hiển thị log và `output/demo/v0.json` + ảnh `output/demo/pano_v0.png`.
* **Exact Action:** Gõ/chạy lệnh `--version 0` trực tiếp trên Colab. Để thời gian chạy trôi thực tế (không tua nhanh) cho thấy CPU mất gần 2.5 giây mỗi lượt; in dòng summary stdout và preview ảnh `output/demo/pano_v0.png`.
* **On-screen Text:**
  * **Running V0 (Sequential CPU):** `--version 0 --runs 1 --threshold 7.2`
  * Single-thread CPU baseline | Reference for correctness & speedup
* **Full Narration:**
  > Bây giờ nhóm chạy `build/stitch` với `--version 0`, tức toàn bộ 6 stage chạy tuần tự trên một luồng CPU. Vì chương trình luôn chạy một lượt warm-up trước khi đo, các bạn thấy quá trình này mất vài giây chờ đợi: trong bài đo chính thức, `V0` tốn trung bình khoảng 2,46 giây trên cặp này. Trên stdout, chương trình in ra kích thước canvas, số cặp inliers trên tổng số matches, và E2E time. Ảnh `output/demo/pano_v0.png` vừa xuất ra cho thấy đường nối cầu Phú Mỹ và mặt sông rất mượt. Đây chính là chuẩn **baseline** để đánh giá cả độ chính xác lẫn mức tăng tốc của các phiên bản GPU.
* **Source / Evidence:** `src/pipeline.cpp:103-174`, `L230-273`; `Group09_Final.ipynb` Cell `[80]` (`river_standard/medium` V0 = `2458 ms`), Cell `[88]` (`181 matches, 165 inliers`).
* **Transition:** Vừa rồi là ~2.5 giây trên CPU; giờ hãy chạy đúng cặp ảnh đó trên GPU với phiên bản V7.

---

## Scene 10: CUDA Execution (`08:00–08:45` | 45 giây)
* **Visual / Screen:** Terminal chạy `./build/stitch ... --version 7 --runs 5 --threshold 7.2 --metrics output/demo/v7.json` (hoàn tất gần như tức thì), hiển thị stdout + `output/demo/v7.json` (`kernel_ms`, `h2d_ms`, `d2h_ms`, `e2e_ms`, `timed_workspace_allocations`) + mở `output/demo/pano_v7.png`.
* **Exact Action:** Chạy lệnh `--version 7 --runs 5` ngay trên cùng `a.ppm` và `b.ppm`. Sau khi chạy xong, mở nhanh file JSON metrics để chỉ `e2e_mean_ms` và `timed_workspace_allocations = 0`.
* **On-screen Text:**
  * **Running V7 (CUDA Optimized):** `--version 7 --runs 5 --threshold 7.2`
  * Instant execution (~15 ms/run) | `timed_workspace_allocations = 0`
* **Full Narration:**
  > Bây giờ chương trình được chạy lại trên đúng hai ảnh đầu vào đó nhưng chuyển sang `--version 7` với 5 lượt đo sau warm-up. Như các bạn thấy, lệnh hoàn tất gần như ngay lập tức! Kết quả in ra cho thấy E2E mean chỉ rơi vào khoảng **mười lăm đến mười sáu mili-giây** (trong benchmark chính thức là 15.49 ms). Toàn bộ 6 stage đã chạy trên GPU, kế thừa trọn vẹn chuỗi tối ưu từ V1 đến V7: gom góc trước khi sort, Harris bằng số nguyên, render FP32, bộ nhớ arena bền không cấp phát lại ở các lượt đo, trích xuất descriptor theo warp và chấm/chọn RANSAC hợp tác.
* **Source / Evidence:** `src/cuda_stitching.cu:746-888`; `Group09_Final.ipynb` Cell `[75]`, Cell `[80]` (`river_standard/medium` V7 = `15.49 ms`).
* **Transition:** Liệu ảnh kết quả chạy tức thì này có khớp với bản CPU V0 về chất lượng và các thông số hình học không? Hãy đối chiếu trực tiếp ngay sau đây.

---

## Scene 11: Output Comparison (`08:45–10:00` | 1 phút 15 giây)
* **Visual / Screen:** Màn hình chia đôi: nửa trên hiển thị ảnh `output/demo/pano_v0.png` và `output/demo/pano_v7.png` cạnh nhau; nửa dưới hiển thị bảng so sánh JSON `output/demo/v0.json` vs `output/demo/v7.json` (canvas size, `matches`, `inliers`, `mean_reprojection_px`, `e2e_mean_ms`).
* **Exact Action:** Hiển thị song song 2 ảnh đầu ra và in 2 bản metrics cạnh nhau bằng lệnh Python đọc 2 file JSON vừa sinh. Dùng chuột chỉ từng cặp giá trị.
* **On-screen Text:**
  * **Output Comparison (V0 vs V7):** Same Canvas, Matches (`181`), Inliers (`165`) | Consistent Visual Quality | Runtime: ~2.46 s → ~15.5 ms
  * *(Note: V4–V7 use FP32 render; verified via MAE)*
* **Full Narration:**
  > Đặt hai ảnh panorama V0 và V7 cạnh nhau: bằng mắt thường, cả vùng cầu dây văng, tòa nhà phía xa và mặt sông đều liền mạch như nhau, không có vết gãy hay bóng đôi. Khi đối chiếu thông số trong hai file metrics vừa chạy: cả V0 và V7 cho **cùng kích thước canvas**, **cùng số matches và inliers** (ở cặp này là 181 matches và 165 inliers), và sai số chiếu lại trung bình gần như đồng nhất. Trong khi thời gian thực thi từ khoảng 2,46 giây trên CPU rút xuống còn khoảng 15,5 mili-giây trên V7. Lưu ý một điểm kỹ thuật chuẩn xác: do V7 dùng phép tính FP32 ở bước render P6 nên một số rất ít pixel ở ngưỡng làm tròn có thể lệch tối đa 1 mức xám so với V0 — vì vậy nhóm luôn đo chỉ số MAE và kiểm chứng tự động ở bước tiếp theo chứ không khẳng định đại khái là giống hệt từng pixel nếu chưa kiểm tra trực tiếp.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[75]`, Cell `[80]`, Cell `[88]`; `src/final_support.py:434-457`.
* **Transition:** Để chứng minh kết quả kiểm chứng không chỉ đúng trên một cặp demo này, tiếp theo nhóm sẽ chạy kiểm tra tự động và tổng kết phần trình diễn.

---

## Scene 12: Validation and Demonstration Conclusion (`10:00–12:15` | 2 phút 15 giây)
* **Visual / Screen:** Terminal chạy `python3 src/check_final.py` (hoặc hiển thị output `check_final.py` + bảng `correctness` Cell `[5]` và `checks_v5`, `checks_v6` trong `Group09_Final.ipynb`).
* **Exact Action:** Chạy `python3 src/check_final.py`, nhấn mạnh từng dòng `PASS` (primitives/SVD, 4 ca synthetic, `V5=V4`, `V6=V5`, flat image & CLI lỗi) và giải thích ý nghĩa từng tầng test.
* **On-screen Text:**
  * **Automated Validation (`check_final.py`):** `check_primitives` vs NumPy SVD (`< 1e-8`) | 4 Synthetic GT transforms | Stage-by-stage GPU vs V0 | **Byte-identical:** `V5 == V4`, `V6 == V5` | Rejection tests
* **Full Narration:**
  > Để đảm bảo mọi tối ưu từ V1 đến V7 không làm sai lệch thuật toán, nhóm xây dựng bộ kiểm thử tự động `check_final.py` và tích hợp kiểm chứng vào từng bước đo trong notebook. Trước hết, `check_primitives.cpp` kiểm tra từng hàm đơn vị và đối chiếu bộ giải DLT với `numpy.linalg.svd`. Tiếp theo, chúng em sinh 4 cặp ảnh tổng hợp có ma trận Homography chuẩn (gồm tịnh tiến, xoay, tỉ lệ và phối cảnh) để kiểm tra trên lưới điểm holdout, đảm bảo cả CPU lẫn GPU đều phục hồi đúng phép biến đổi hình học thực. Đồng thời, từng bản GPU từ V1 đến V7 được đối chiếu trực tiếp với V0 ở mọi tầng trung gian: từ mã hash của ảnh xám và 8 tầng tháp ảnh, tọa độ keypoint, độ lệch góc, tỉ lệ bit descriptor khác biệt, chỉ số cặp khớp, cho đến kích thước canvas và sai số MAE của ảnh đầu ra. Đặc biệt, đối với **V5** (chỉ thay đổi cơ chế cấp phát/output pinned) và **V6** (chỉ song song hóa phép tính descriptor theo warp), bộ test kiểm tra **khớp từng byte** (`metrics_identical`, `trace_identical`, `pixels_identical`) so với phiên bản tiền nhiệm — chứng minh việc tái tổ chức bộ nhớ và luồng thực thi không hề làm thay đổi một bit dữ liệu nào. Toàn bộ các kiểm tra lỗi như ảnh phẳng một màu hay tham số CLI sai đều bị từ chối an toàn trước khi warp.
* **Source / Evidence:** `src/check_final.py:1-83`; `src/check_primitives.cpp:13-119`; `src/final_support.py:399-538`; `Group09_Final.ipynb` Cells `[5]`, `[53]`, `[65]`, `[85]`.
* **Transition:** Kết thúc phần demo thực tế, nhóm xin chuyển sang phần ba: **Phân tích toàn diện kết quả đúng đắn và hiệu năng trên bộ benchmark chính thức**.
