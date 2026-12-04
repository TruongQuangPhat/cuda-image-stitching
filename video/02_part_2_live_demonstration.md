# PART 2 SCRIPT – LIVE DEMONSTRATION (COLAB + `Group09_Final.ipynb`)
**Khung giờ:** `04:45–12:15` (**7 phút 30 giây** — yêu cầu đề: 6–9 phút)  
**Hình thức trình bày:** Chạy trực tiếp trên **Google Colab Terminal / Cell phụ** kết hợp đối chiếu trực tiếp trên **`Group09_Final.ipynb`**  
**Số cảnh:** Scenes 6–12 | **Người trình bày:** `[TBD – Chưa gán]`  
*(Tham chiếu lệnh copy-paste từng bước trong [05_live_demo_runbook.md](file:///Users/cyhapun/Documents/Lập%20trình%20song%20song/Final/cuda-image-stitching/video/05_live_demo_runbook.md))*

---

## Scene 6: Environment and Hardware (`04:45–05:30` | 45 giây)
* **Vị trí Notebook / Cuộn tới:** Chuyển từ Slide Part 1 sang **Google Colab**, mở **`Group09_Final.ipynb`** ở đầu file → Cell `[1]` (`@title Thiết lập: clone source tại tag ghim, cài thư viện, build`) + mở **Colab Terminal** bên dưới/bên cạnh.
* **Exact Action:** Chỉ chuột vào output đã lưu của Cell `[1]` (`v-final`, `Tesla T4, 580.82.07, 15360 MiB`), rồi bấm vào Terminal Colab gõ lệnh kiểm tra môi trường sống: `cd /content/cuda-image-stitching && git rev-parse --short HEAD && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader && nvcc --version`.
* **Highlight trên màn hình:** Output `Tesla T4, 580.82.07, 15360 MiB` | Tag `v-final` | `nvcc --version`.
* **Full Narration:**
  > Kết thúc phần trình bày slide tổng quan, bây giờ chúng em chuyển trực tiếp sang **Google Colab** để thực hiện phần **Live Demonstration**. Đầu tiên, ở ngay Cell `[1]` của notebook `Group09_Final.ipynb` và trong terminal trực tiếp bên cạnh, nhóm kiểm tra lại môi trường thực thi. Khi chạy `nvidia-smi`, hệ thống cấp cho chúng em GPU **NVIDIA Tesla T4** với 15.360 MiB VRAM. Mã nguồn trong `/content/cuda-image-stitching` đang ở đúng nhánh nộp bài tag `v-final`, và trình biên dịch `nvcc` đã sẵn sàng. Việc kiểm tra phần cứng và mã nguồn ngay đầu phiên demo giúp đảm bảo mọi lượt chạy sau đây đều khớp với môi trường đo benchmark trong notebook.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[1]`; `src/final_support.py:256-268`; `README.md:84-90`.
* **Transition:** Sau khi xác nhận phần cứng và mã nguồn, bước tiếp theo là biên dịch chương trình và kiểm tra các tùy chọn dòng lệnh.

---

## Scene 7: Build and Execution (`05:30–06:20` | 50 giây)
* **Vị trí Notebook / Cuộn tới:** Giữ nguyên **Colab Terminal** (có thể mở nhanh file explorer bên trái của Colab chỉ vào thư mục `src/` gồm 6 file nguồn Final).
* **Exact Action:** Chạy lệnh `mkdir -p build output/demo && python3 -c "import sys; sys.path.insert(0,'src'); import final_support as r; print(' '.join(r.runner.build()))" && ./build/stitch --help`. Khi lệnh `nvcc` được in ra trên màn hình, dùng chuột bôi đen 6 file `.cu/.cpp` và hai cờ `--fmad=false`, `-ffp-contract=off`, sau đó cuộn xuống đọc output `--help`.
* **Highlight trên màn hình:** Lệnh `nvcc` biên dịch 6 file Final | Cờ `--fmad=false`, `-ffp-contract=off` | Các cờ `--version <0..7>`, `--runs`, `--threshold`, `--metrics`, `--trace`.
* **Full Narration:**
  > Trong terminal, nhóm chạy `runner.build()` để biên dịch đúng 6 translation unit của bản Final gồm `main.cu`, `cuda_stitching.cu`, `pipeline.cpp`, `stb_impl.cpp`, `orb.cpp` và `matching.cpp` thành một file thực thi duy nhất `./build/stitch`, đồng thời ghi lại hash kiểm chứng cho bước test tự động ở cuối phần demo. Như lệnh `nvcc` vừa in ra, nhóm bật hai cờ rất quan trọng là `--fmad=false` và `-ffp-contract=off` để tắt gộp phép nhân-cộng FMA tự động, giữ tính toán số thực giữa CPU và GPU nhất quán khi đối chiếu. Khi gọi `./build/stitch --help`, chương trình cho phép chọn `--version` từ `0` đến `7`, `--runs` cho số lượt đo sau warm-up, `--threshold` cho ngưỡng inlier RANSAC và xuất JSON metrics lẫn trace chẩn đoán.
* **Source / Evidence:** `README.md:36-69`; `src/pipeline.cpp:177-186`; `src/final_support.py:144-164`.
* **Transition:** Binary đã build xong; bây giờ hãy cùng xem cặp ảnh đầu vào được chọn để chạy demo trực tiếp.

---

## Scene 8: Input Images (`06:20–07:00` | 40 giây)
* **Vị trí Notebook / Cuộn tới:** Lướt nhanh qua **Cell `[3]` (`@title Chuẩn bị dữ liệu`)** trong `Group09_Final.ipynb` để chỉ hàng `river_standard` (`upscaled` ở 720p/1080p là `False`), sau đó chạy lệnh hiển thị ảnh trên Colab Cell phụ / Terminal.
* **Exact Action:** Chỉ chuột vào bảng `upscaled` của `river_standard` tại Cell `[3]`, rồi chạy lệnh Python mở trực tiếp `dataset/final/river_standard/medium/a.ppm` và `b.ppm` (`1920×1080`). Dùng chuột chỉ vùng cầu dây văng Phú Mỹ và bờ sông nằm trong phần giao nhau của ảnh A và ảnh B.
* **Highlight trên màn hình:** `river_standard/medium` (`1920×1080`) | `upscaled = False` | Ngưỡng demo: `7.2 px` (`3.0 × 1920 / 800`).
* **Full Narration:**
  > Ở Cell `[3]` của notebook, phần dữ liệu `dataset/final/` đã được kiểm tra hash sẵn. Để màn demo trực tiếp vừa chạy gọn vừa quan sát rõ độ nét Full HD, nhóm chọn cặp **`river_standard` mức `medium` (1920×1080)** — đây là mức **ảnh gốc không bị upscale** (`upscaled = False`). Trên màn hình là hai ảnh đầu vào A và B vừa nạp từ đĩa: ảnh được cắt từ hai lần quét panorama độc lập tại cầu Phú Mỹ. Các bạn có thể thấy phần nhịp cầu dây văng, mặt sông và dải cây ven bờ ở bên phải ảnh A xuất hiện lại ở nửa trái ảnh B — đây chính là vùng chồng lấp để thuật toán ghép nối, và theo công thức của repo thì ngưỡng RANSAC ở chiều rộng 1920 là `7.2 px`.
* **Source / Evidence:** `Group09_Final.ipynb` Cell `[3]`, Cell `[85]`; `src/final_support.py:84-85`; `src/make_crops.py:19`.
* **Transition:** Trước tiên, nhóm sẽ chạy phiên bản tuần tự V0 trên một luồng CPU để làm mốc đối chứng.

---

## Scene 9: Sequential CPU Execution (`07:00–08:00` | 1 phút)
* **Vị trí Notebook / Cuộn tới:** Quay lại **Colab Terminal / Cell demo**.
* **Exact Action:** Chạy trực tiếp lệnh:
  `./build/stitch dataset/final/river_standard/medium/a.ppm dataset/final/river_standard/medium/b.ppm output/demo/pano_v0.png --version 0 --runs 1 --threshold 7.2 --metrics output/demo/v0.json`
  Để thời gian chạy trôi tự nhiên (không tua nhanh) cho người xem cảm nhận ~4–5 giây chờ của CPU (1 warm-up + 1 timed run), sau đó mở nhanh `output/demo/pano_v0.png`.
* **Highlight trên màn hình:** `--version 0 --runs 1 --threshold 7.2` | Stdout `165/181 inliers`, `E2E mean ~2.11 s` | Ảnh `output/demo/pano_v0.png`.
* **Full Narration:**
  > Bây giờ nhóm thực thi `./build/stitch` với `--version 0`, tức toàn bộ 6 stage chạy tuần tự trên một luồng CPU. Vì chương trình luôn chạy một lượt warm-up trước khi đo, các bạn thấy terminal mất hơn 4 giây để hoàn tất 1 lượt warm-up và 1 lượt đo — trong benchmark chính thức của notebook, `V0` tốn trung bình `2109 ms` (~2,11 giây) trên cặp này. Trên stdout, chương trình in ra kích thước canvas, **`165/181 inliers`** và thời gian E2E. Khi mở ảnh `output/demo/pano_v0.png`, phần cầu Phú Mỹ và mặt sông được ghép liền mạch. Đây là chuẩn **baseline** để đối chiếu cả tốc độ lẫn độ chính xác ở bước tiếp theo.
* **Source / Evidence:** `src/pipeline.cpp:103-174`, `L230-273`; `Group09_Final.ipynb` Cell `[80]` (`river_standard/medium` V0 = `2109 ms`), Cell `[88]` (`181 matches, 165 inliers`).
* **Transition:** Vừa rồi mất hơn 2 giây mỗi lượt trên CPU; giờ hãy chạy đúng cặp ảnh đó trên GPU với phiên bản tối ưu V7.

---

## Scene 10: CUDA Execution (`08:00–08:45` | 45 giây)
* **Vị trí Notebook / Cuộn tới:** Giữ nguyên **Colab Terminal / Cell demo**.
* **Exact Action:** Chạy trực tiếp lệnh:
  `./build/stitch dataset/final/river_standard/medium/a.ppm dataset/final/river_standard/medium/b.ppm output/demo/pano_v7.png --version 7 --runs 5 --threshold 7.2 --metrics output/demo/v7.json && python3 -c "import json; d=json.load(open('output/demo/v7.json')); print({k:d[k] for k in ('version','runs','keypoints_a','keypoints_b','matches','inliers','mean_reprojection_px','canvas_width','canvas_height','e2e_mean_ms','e2e_min_ms','timed_workspace_allocations')})"`
  Chỉ chuột ngay vào tốc độ phản hồi tức thì, giá trị `e2e_mean_ms` (~14–16 ms) và `timed_workspace_allocations: 0`.
* **Highlight trên màn hình:** `--version 7 --runs 5 --threshold 7.2` | `e2e_mean_ms` (~14–16 ms) | `timed_workspace_allocations: 0`.
* **Full Narration:**
  > Giờ nhóm chạy lại trên đúng hai ảnh đầu vào đó nhưng chuyển sang `--version 7` với **5 lượt đo** sau warm-up. Như các bạn thấy, mặc dù chạy nhiều lượt hơn, chương trình hoàn tất gần như ngay lập tức! Nhìn vào JSON metrics vừa in ra: thời gian E2E trung bình chỉ còn khoảng **14 đến 16 mili-giây** (trong benchmark 10 lượt ở notebook là `13.84 ms`), và đáng chú ý là trường `timed_workspace_allocations` bằng **`0`** — nghĩa là suốt 5 lượt đo, GPU không hề cấp phát lại bộ nhớ nhờ kiến trúc workspace bền của V5 kết hợp toàn bộ tối ưu V1–V7.
* **Source / Evidence:** `src/cuda_stitching.cu:746-888`; `src/pipeline.cpp:249-272`; `Group09_Final.ipynb` Cell `[75]`, Cell `[80]` (`river_standard/medium` V7 = `13.84 ms`).
* **Transition:** Liệu ảnh kết quả chạy trong hơn chục mili-giây này có giữ nguyên chất lượng và hình học như bản CPU V0 hay không? Hãy đối chiếu trực tiếp hai kết quả vừa xuất ra.

---

## Scene 11: Output Comparison (`08:45–10:00` | 1 phút 15 giây)
* **Vị trí Notebook / Cuộn tới:** Chạy lệnh so sánh trên **Colab Cell phụ** (hiện song song 2 ảnh và bảng số JSON), sau đó có thể cuộn nhẹ vào Cell `[85]` (`@title Các cặp ảnh và panorama`) trong `Group09_Final.ipynb` để cho thấy ảnh V0/V7 trên 3 cặp standard đều đồng nhất.
* **Exact Action:** Chạy lệnh Python đọc `output/demo/v0.json`, `output/demo/v7.json` và `display(Image.open('output/demo/pano_v0.png'), Image.open('output/demo/pano_v7.png'))` (xem chi tiết tại `05_live_demo_runbook.md`). Dùng chuột chỉ từng cặp thông số: `Canvas`, `Matches/Inliers`, `Mean reprojection px`, `E2E mean ms`, rồi rê chuột dọc đường nối ghép trên 2 ảnh.
* **Highlight trên màn hình:** Same Canvas | `181` Matches, `165` Inliers | `mean_reprojection_px` khớp | E2E `~2109 ms → ~13.84 ms`.
* **Full Narration:**
  > Đặt `output/demo/pano_v0.png` và `output/demo/pano_v7.png` cạnh nhau: bằng mắt thường, vùng cầu dây văng, tòa nhà xa và mặt sông đều liền mạch tương đồng, không thấy bóng đôi hay lệch đường chân trời. Đối chiếu bảng JSON vừa in ngay bên trên: V0 và V7 cho **cùng kích thước canvas**, **cùng 181 matches và 165 inliers**, và `mean_reprojection_px` gần như đồng nhất, trong khi thời gian E2E giảm từ hơn **2,1 giây xuống chỉ còn khoảng 14 mili-giây**. Một lưu ý trung thực về kỹ thuật: vì từ V4 trở đi bước render P6 chuyển sang FP32 nên một tỉ lệ rất nhỏ pixel nằm sát ranh giới làm tròn có thể lệch 1 mức xám so với V0 — nên nhóm không khẳng định bằng mắt là "giống từng pixel", mà dùng bộ kiểm chứng tự động để đo chính xác MAE và kiểm tra mọi tầng ngay sau đây.
* **Source / Evidence:** `Group09_Final.ipynb` Cells `[75]`, `[80]`, `[85]`, `[88]`; `src/final_support.py:434-457`.
* **Transition:** Để chứng minh các phiên bản GPU không chỉ khớp trên một cặp demo này mà đúng ở mọi tầng thuật toán, nhóm chạy bộ kiểm thử tự động `check_final.py`.

---

## Scene 12: Validation and Demonstration Conclusion (`10:00–12:15` | 2 phút 15 giây)
* **Vị trí Notebook / Cuộn tới:** Chạy `python3 src/check_final.py` trong **Colab Terminal**, sau đó cuộn vào **`Group09_Final.ipynb`** tại Cell `[5]` (`@title Kiểm tra hình học và CPU–GPU`) và lướt nhanh qua các cell kiểm tra byte-identical tại Cell `[53]` (`V5=V4`) và Cell `[65]` (`V6=V5`).
* **Exact Action:** Chạy `python3 src/check_final.py`; chỉ chuột vào từng dòng `PASS:` in ra trên terminal (`check_primitives` vs SVD, `V5=V4`, `V6=V5`, flat image & invalid CLI). Khi nói sang kiểm chứng đầy đủ trong báo cáo, cuộn sang Cell `[5]` trên notebook để chỉ bảng `correctness` đã chạy sẵn.
* **Highlight trên màn hình:** `PASS: ... DLT/SVD` | `PASS: V5 giống hệt V4` | `PASS: V6 giống hệt V5` | `PASS: ảnh phẳng & lỗi CLI` | Bảng Cell `[5]` trong Notebook.
* **Full Narration:**
  > Trên terminal, nhóm chạy `python3 src/check_final.py`. Bộ test này kiểm chứng tự động bốn lớp độc lập:
  > 1. Biên dịch và chạy `check_primitives.cpp` để kiểm tra từng phép toán đơn vị (grayscale, blur, tâm pixel, descriptor, matching, canvas) và đối chiếu bộ giải DLT với `numpy.linalg.svd` sai số dưới `1e-8`.
  > 2. Sinh 4 cặp ảnh tổng hợp có ground-truth Homography (tịnh tiến, xoay, tỉ lệ, phối cảnh) để kiểm tra cả CPU và GPU V1–V7 khôi phục đúng phép biến đổi hình học thực, đồng thời so sánh từng stage trung gian với V0.
  > 3. Khẳng định **khớp từng byte** (`metrics_identical`, `trace_identical`, `pixels_identical`) giữa **V5 với V4** (chỉ đổi cấp phát bộ nhớ) và **V6 với V5** (chỉ đổi song song descriptor theo warp).
  > 4. Kiểm tra các ca từ chối an toàn: ảnh phẳng một màu và 9 cấu hình cờ CLI sai đều dừng sạch sẽ trước bước warp mà không tạo file rác.
  >
  > Như các bạn thấy trên màn hình, toàn bộ đều trả về **`PASS`**. Bây giờ nhóm chuyển hoàn toàn vào notebook **`Group09_Final.ipynb`** để bắt đầu phần ba: **Performance Results and Analysis**.
* **Source / Evidence:** `src/check_final.py:1-83`; `src/check_primitives.cpp:13-119`; `src/final_support.py:399-538`; `Group09_Final.ipynb` Cells `[5]`, `[53]`, `[65]`, `[85]`.
* **Transition:** Trong phần ba tiếp theo, nhóm sẽ đi qua toàn bộ số liệu đúng đắn, benchmark E2E, phân tích stage, profiling Nsight Systems và quy luật mở rộng ngay trên notebook này.
