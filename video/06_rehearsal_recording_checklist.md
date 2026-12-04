# DELIVERABLE 5 – REHEARSAL AND RECORDING CHECKLIST

## 1. Checklist Kỹ thuật & Môi trường trước khi bấm Record

### A. GPU & Colab Environment
- [ ] Chọn runtime **GPU T4** trên Google Colab (xác nhận `nvidia-smi` hiện `Tesla T4`, `15360 MiB`).
- [ ] Xác nhận clone đúng tag **`v-final`** (`git rev-parse --short HEAD` khớp repo nộp).
- [ ] Phóng to cỡ chữ Colab Terminal / Notebook / IDE lên tối thiểu **16–18pt** để đọc rõ ở video 1080p.
- [ ] Đóng toàn bộ thông báo hệ thống, tab trình duyệt thừa và tắt popup trình duyệt.

### B. Dataset & Input Files
- [ ] Tải/upload sẵn `Group09_Dataset.zip` (SHA-256 `67a8c15462727cc7f18e190d541fdba1c7c704534ae9bd5266c4427a52e65cc5`) và chạy xong `prepare_dataset()` để có sẵn `dataset/final/`.
- [ ] Kiểm tra cặp demo `dataset/final/river_standard/medium/a.ppm` và `b.ppm` tồn tại và có kích thước `1920×1080`.
- [ ] Kiểm tra sẵn các ảnh/biểu đồ dùng cho video từ `Group09_Final.ipynb` (Cell `[3]`, `[5]`, `[80]`, `[85]`, `[88]`, `[89]`).

### C. Build & Binary
- [ ] Biên dịch thử bằng `r.runner.build()` (sinh đồng thời `build/stitch`, `build/final_build.json`, `build/final_build_hashes.json` cho `check_final.py`).
- [ ] Xác nhận lệnh có đủ cờ `--fmad=false` và `-Xcompiler=-Wall,-Wextra,-ffp-contract=off`.
- [ ] Chạy thử `./build/stitch --help` đảm bảo binary thực thi mượt.

### D. Demo & Output Verification
- [ ] Chạy nháp toàn bộ các lệnh trong **Live Demo Runbook** (`05_live_demo_runbook.md`: Scene 9 `V0`, Scene 10 `V7`, Scene 12 `check_final.py`).
- [ ] Ghi lại chính xác thời gian thực chạy `check_final.py` trên T4 để canh nhịp Scene 12 (`2:15`).
- [ ] Mở thử `pano_v0.png`, `pano_v7.png` cạnh nhau và kiểm tra script in so sánh JSON từ Scene 11.
- [ ] Chuẩn bị sẵn `output/demo/` sạch sẽ trước khi quay chính thức để không có file cũ gây nhầm lẫn.

### E. Audio, Screen Resolution & Timing
- [ ] Độ phân giải quay màn hình: **1920×1080 (1080p)**, **30 fps** hoặc **60 fps**, tỉ lệ 16:9.
- [ ] Kiểm tra mức âm lượng mic của cả 3 thành viên đồng đều (test record 30s nghe lại không rè, không echo, không tạp âm quạt).
- [ ] Chạy rehearsal toàn bài (dry-run) có bấm giờ:
  - Part 1: `~04:45` (nằm trong `4–6 min`)
  - Part 2: `~07:30` (nằm trong `6–9 min`)
  - Part 3: `~07:15` (nằm trong `6–9 min`)
  - Part 4: `~05:00` (nằm trong `4–6 min`)
  - Tổng video: `~24:30` (nằm gọn trong `20–30 min`)

### F. Backup Recordings & Post-upload
- [ ] Quay trước 1 bản **backup full demo** trên Colab T4 (`pano_v0.png`, `pano_v7.png`, `v0.json`, `v7.json`, terminal log) phòng trường hợp Colab mất GPU đúng lúc ghi hình chính.
- [ ] Sau khi dựng xong video cuối, kiểm tra nghe lại toàn bộ 24:30 để chắc chắn không lệch tiếng/hình, không cắt mất câu chuyển.
- [ ] Upload lên YouTube chế độ **Unlisted** và cập nhật link vào `README.md` + `Group09_Final.ipynb` Cell `[0]` (nếu còn bước nộp repo sau quay video).

---

## 2. Bảng tự kiểm chất lượng kịch bản Video

| # | Tiêu chí kiểm tra | Trạng thái trong Kịch bản | Ghi chú xác minh |
|---:|---|---|---|
| 1 | Tổng thời lượng nằm trong 20–30 phút? | **PASS** (`24:30`) | Có đệm an toàn ±3 phút ở cả hai đầu. |
| 2 | Bốn phần bắt buộc đúng time allocation? | **PASS** (`4:45 / 7:30 / 7:15 / 5:00`) | Đều nằm đúng tâm của các khoảng `4–6 / 6–9 / 6–9 / 4–6` phút. |
| 3 | Mỗi Scene có lời thoại đầy đủ? | **PASS** | Cả 24 Scenes đều có Full Narration chi tiết. |
| 4 | Phân chia công việc theo đóng góp thực tế? | **PENDING** *(Chưa gán người)* | Kịch bản đang tách theo **4 Parts** (`01_part_1`..`04_part_4`); khi chia người cần đối chiếu bảng đóng góp trong `README.md`. |
| 5 | Số liệu benchmark nhất quán với Notebook? | **PASS** | Mọi con số (`1073.30 / 2247.44 / 8642.15 ms`, V6 `15.11` / V7 `16.19 / 15.46 / 40.35 ms`, `71.0× [V6] / 145.4× / 214.2× [V7]`) khớp trực tiếp `Group09_Final.ipynb` (`v-final @ 5b5be0c`). |
| 6 | Phân biệt rõ E2E và Kernel Time? | **PASS** | Làm rõ ở Scene 14, Scene 16, Scene 18. |
| 7 | Trình bày 4K upscale một cách trung thực? | **PASS** | Nêu rõ ngay tại Scene 3 và nhắc lại ở Scene 22 (`3 cặp standard 4K là LANCZOS upscaled`). |
| 8 | Có đưa Failure Case vào không? | **PASS** | Dành trọn Scene 22 (`1:00`) phân tích định lượng `night_challenging`. |
| 9 | Có khẳng định sai về CUDA Streams, Occupancy hay Shared Memory? | **PASS** | Nói rõ P1–P3 chạy nối tiếp trên default stream; không dùng `ncu`/occupancy; chỉ V7 dùng Shared Memory. |
| 10 | Phân biệt tối ưu đã triển khai và hướng tương lai? | **PASS** | Tách rõ tại Scene 23 (pinned H2D, shared-mem blur, 2 streams, parallel `countFeatures` là tương lai). |
| 11 | Đủ nguồn để truy vết mọi phát biểu quan trọng? | **PASS** | Cột Source/Evidence ở mọi scene ghi rõ file, line và Notebook cell. |
| 12 | Đủ thời gian Live Demo? | **PASS** (`07:30`) | Dành trọn `04:45–12:15` với runbook chi tiết từng bước. |
| 13 | Ba thành viên có thời lượng trình bày hợp lý? | **PENDING** *(Chưa gán người)* | Nhóm tự gán người cho `01_part_1`..`04_part_4` hoặc từng Scene trước khi thu âm. |
