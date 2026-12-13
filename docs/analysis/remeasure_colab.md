# Đo lại V0–V7 trên Colab T4 (giao thức 120 warm-up)

Nhánh `remeasure/v0-v7` giữ nguyên thuật toán và `src/params.h` của bản nộp (tag `final`, cùng commit với tag `submitted-2026-12-06`); chỉ đổi giao thức đo:

- V1–V7 chạy 120 warm-up (`WARMUPS_GPU`) rồi 10 lượt đo trong cùng tiến trình; V0 giữ 1 warm-up. Lý do nằm trong `docs/analysis/p2_p4_offset.md`, Mục 5–6, với dữ liệu ở `docs/analysis/step5/` và `docs/analysis/interleaved/`.
- Nsight cũng chạy 120 warm-up. CLI gọi `cudaProfilerStart`/`cudaProfilerStop` quanh vòng đo và nsys chạy với `--capture-range=cudaProfilerApi`, nên trace chỉ có 10 lượt đo và cột "theo lượt" bằng tổng chia 10. Bản nộp chia cho 11 vì trace có 1 warm-up và 10 lượt đo.
- nvidia-smi ghi xung SM, nhiệt độ, công suất và cờ lý do hạ xung mỗi 100 ms suốt notebook, vào `output/final/gpu_log.csv`. Cell `clock_check` (mục 7) ghép từng lượt đo với mẫu gần nhất.
- Mỗi cấu hình (version, cặp, mức) ghi kết quả ngay khi xong. Run all lần nữa sẽ bỏ qua các cấu hình đã có kết quả hợp lệ cùng source.

## 1. Chạy

1. Mở Colab: **File → Open notebook → GitHub**, repo `TruongQuangPhat/cuda-image-stitching`, nhánh `remeasure/v0-v7`, file `Group09_Final.ipynb`.
2. Chọn GPU T4: **Runtime → Change runtime type → T4 GPU**. Mọi phiên của một lần đo phải chạy trên cùng loại GPU.
3. Trong cell **Thiết lập**, kiểm tra dòng `SOURCE_REF = "remeasure/v0-v7"`. Giá trị mặc định của bản nộp là `"final"`.
4. Nên chạy cell **(Tuỳ chọn) Google Drive** (cell code đầu tiên) và cho phép truy cập Drive. Kết quả được backup vào `MyDrive/Group09_remeasure` mỗi 5 phút, bỏ các PNG lớn hơn 10 MB; panorama của dataset đều nhỏ hơn 5 MB.
5. Chọn **Runtime → Run all**.
6. Kiểm tra output của cell Thiết lập:
   - `Source: remeasure/v0-v7 → commit <hash>`
   - GPU `Tesla T4`
   - dòng `V0 1 warm-up, V1–V7 120 warm-up, rồi 10 lượt đo`

Trong lúc đo, **không push commit mới lên nhánh `remeasure/v0-v7`**. Nếu phải chạy tiếp, phiên sau clone lại nhánh; source khác thì notebook từ chối dùng kết quả đã đo.

## 2. Thời gian dự kiến (T4)

Cách ước lượng:

- Mỗi tiến trình ≈ `cold_e2e` + (warm-up − 1 + 10) × E2E + phần ngoài pipeline (khởi tạo CUDA, đọc ảnh, lưu PNG panorama).
- E2E lấy từ số đo T4 của bản nộp. Riêng phần ngoài pipeline (khoảng 1 s ở 720p, 2 s ở 1080p, 5 s ở 4K) đo trên GTX 1650 bằng binary của nhánh này.
- Mỗi mức có 3 cặp `standard`. `night_challenging` thất bại ngay ở lần chạy đầu nên chỉ mất vài giây.

| Version | 720p | 1080p | 4K | Nsight | Tổng |
|---|---|---|---|---|---|
| V0 (1 warm-up) | ~0.7 phút | ~1.4 phút | ~5 phút | — | ~7 phút |
| V1 | ~0.3 | ~0.5 | ~1.4 | ~1 (4K) | ~3.2 phút |
| V2 | ~0.3 | ~0.4 | ~1.0 | ~0.7 (4K) | ~2.4 phút |
| V3 | ~0.2 | ~0.3 | ~0.8 | ~0.6 (4K) | ~1.9 phút |
| V4 | ~0.2 | ~0.3 | ~0.7 | ~0.6 (4K) | ~1.8 phút |
| V5 | ~0.2 | ~0.2 | ~0.6 | ~1 (4K + 720p) | ~2 phút |
| V6 | ~0.2 | ~0.2 | ~0.5 | ~1 (4K + 720p) | ~1.9 phút |
| V7 | ~0.2 | ~0.2 | ~0.5 | ~1 (4K + 720p) | ~1.9 phút |

- Đo và Nsight: khoảng 22 phút. Lâu nhất là V0 4K (khoảng 100 s mỗi cặp) và V1 4K (120 warm-up × 170 ms ≈ 27 s mỗi cặp, cộng trace Nsight).
- Các cell khác: build khoảng 2 phút, dataset khoảng 1 phút, kiểm tra tính đúng khoảng 1 phút, gallery khoảng 1 phút, xuất PDF/HTML khoảng 3 phút.
- Run all tổng cộng **khoảng 30–45 phút**. Cận trên tính cho CPU của Colab chậm hơn máy đo phần ngoài pipeline.

## 3. Chạy tiếp sau khi mất runtime

Điều kiện: cell Google Drive đã chạy ở phiên trước.

1. Kết nối lại runtime T4 (**Runtime → Change runtime type → T4 GPU** nếu Colab đổi loại máy).
2. Chọn **Runtime → Run all**. Cell Drive mount lại Drive. Cell Thiết lập chép `MyDrive/Group09_remeasure` về `output/final/` rồi kiểm tra:
   - source (hash mọi file trong `src/`) giống phiên đầu;
   - cùng tên GPU;
   - cùng múi giờ máy, để ghép được `gpu_log.csv`;
   - cùng số lượt và số warm-up.

   Nếu khác, cell dừng với thông báo "không chạy tiếp".
3. Khi chạy tiếp được:
   - cell Thiết lập in `Chạy tiếp sau phiên 1: …`;
   - mỗi cell đo in `n cấu hình dùng lại kết quả đã đo (cùng source)` và chỉ đo cấu hình còn thiếu;
   - Nsight dùng lại trace đã có;
   - cấu hình bị ngắt giữa chừng (chưa có `measurement.json`, hoặc output không khớp hash) được đo lại từ đầu.
4. Các phiên được ghi trong `output/final/environment.json` → `sessions`. Mỗi lượt đo ghi phiên của nó trong cột `session` của `timings_v*.csv`.

Bị từ chối mà vẫn muốn đo lại từ đầu: xoá thư mục `MyDrive/Group09_remeasure`, ngắt runtime (**Runtime → Disconnect and delete runtime**), rồi Run all.

## 4. File gửi lại

Cell cuối (`export`) lưu notebook có outputs cùng HTML/PDF và tự tải về. Sau đó chạy cell sau để đóng gói kết quả đo, bỏ PNG vì hash panorama đã nằm trong `measurement.json`:

```python
!cd /content/cuda-image-stitching && rm -f /content/remeasure_results.zip && zip -qr /content/remeasure_results.zip Group09_Final.ipynb Group09_Final.html output/final -x "*.png" && ls -lh /content/remeasure_results.zip
from google.colab import files
files.download("/content/remeasure_results.zip")
```

`remeasure_results.zip` cần có:

- `Group09_Final.ipynb`: notebook đã chạy, gồm output của mọi cell;
- `output/final/*.csv`: `timings_v0..7.csv`, `inputs.csv`, `comparison.csv`, `correctness.csv`, `clock_check.csv`;
- `output/final/gpu_log.csv`;
- `output/final/environment.json`, `readiness.json`, `checks_v*.json`, `failures_v*.json`;
- `output/final/<cặp>/<mức>/v*/{metrics,measurement,trace}.json`;
- `output/final/profiling/*.nsys-rep`, `*_stats.txt`, `commands.json`.

Nếu runtime mất sau khi đã đo xong mà chưa kịp tải: kết quả vẫn còn trong `MyDrive/Group09_remeasure`. Run all lần nữa sẽ dùng lại mọi cấu hình rồi xuất notebook.
