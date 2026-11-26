# Kiểm tra bản Final

Ngày **20/11/2026**, Asia/Saigon. Kiểm tra source hiện tại trên **NVIDIA GeForce RTX 3060 Laptop GPU 6 GB**, WSL Ubuntu-24.04, CUDA Toolkit **12.6** và g++ **13.3.0**.

## Source hiện tại

- Bộ kiểm tra độc lập dùng màu cơ sở, impulse blur, biên ảnh, lưới tâm pixel, descriptor ở octave gốc, match tương hỗ và SVD NumPy cho DLT. Các ca hình học gồm H có hệ số rất nhỏ, singular, horizon, canvas lớn hợp lệ, vượt ngân sách, giữ H gốc khi refinement hỏng canvas và làm tròn biên gần pixel nguyên.
- Probe WSL trên cặp CMU0 challenging 4K tạo canvas **8853×4518**, **175/243** inliers trên cả V0–V3. Đường mái nối liền ở ảnh xem thử. Phần bên phải vẫn kéo giãn vì chiếu vào mặt phẳng ảnh A, để lại vùng đen quanh biên.
- Mỗi đối chiếu của source mới xác thực input, tham số, phiên đo, binary và hash đầu ra trước khi kiểm tra từng stage. Mode development báo các điều kiện nộp còn thiếu.

Bằng chứng mới gồm [kiểm tra primitive và CLI](output/check_final_v2/), [probe 4K](output/review/canvas-fix-probe/) và [benchmark cục bộ](output/review/pipeline-v2-validation/).

## Colab Tesla T4 đã lưu

Bản `output/review/Colab_T4_before_quality_fixes.ipynb` có 15 code cells đã chạy, gồm 12 so sánh synthetic, 33 kiểm tra CPU–GPU trên các cấu hình thực đã render và Nsight V1/V2. Lượt này dùng source cũ và CMU tạm. Bảng bottleneck V2 ghi P5 chiếm khoảng 2,3% E2E ở 4K. V3 tập trung vào scoring trong P5 nên mức tác động lên E2E bị giới hạn bởi tỷ trọng đó. Source hiện tại bổ sung thu Nsight V3 trong phiên Colab kế tiếp. Xem [notebook T4 đã lưu](output/review/Colab_T4_before_quality_fixes.ipynb) và [hướng dẫn đọc số liệu Nsight](https://docs.nvidia.com/nsight-systems/AnalysisGuide/).

## Lượt Run all WSL lịch sử

| Kiểm tra | Kết quả |
|---|---|
| CPU-only canonical build, C++17, -Wall -Wextra -Wpedantic -Werror | PASS |
| CUDA canonical build, mọi stage GPU | PASS |
| Tịnh tiến, xoay, đổi tỷ lệ, phối cảnh; V1/V2/V3 so V0 | 12 đối chiếu PASS |
| Input phẳng/không có feature, flag/runs/threshold sai | Bị từ chối đúng, không tạo panorama hợp lệ |
| Recheck 4K sau sửa GPU E2E sang steady_clock | V1–V3 PASS; timing dương |
| Notebook standalone từ thư mục sạch, không upload source ZIP | Run all PASS, 15 code cells, 0 error cell |
| Benchmark kiểm thử, bốn version × bốn cặp × ba kích thước | 48 kết quả cấu hình được ghi nhận |
| Cấu hình thành công | 11 mỗi version; năm timed runs/cấu hình, tổng 220 lượt |
| Correctness GPU/V0 trên các cấu hình ảnh thực thành công | 33 đối chiếu PASS |
| Failure cùng xuất hiện ở V0–V3 | CMU0 challenging, 4K: homography/canvas guard từ chối output |
| Xuất báo cáo và kiểm tra bố cục | Notebook có outputs, PDF 21 trang, HTML, ZIP |
| Source snapshot | Schema notebook, AST code cells, ZIP CRC, SHA-256 và bytes source canonical được kiểm tra |
| Thay dataset khi còn cache CMU | ZIP thay thế được ưu tiên; tạo đủ 12 cấu hình đúng kích thước; từ chối ảnh gắn cờ không tạm mà thiếu độ phân giải |

Các cấu hình lỗi để trống timing. Lượt WSL này dùng per-stage timing vì môi trường thiếu `nsys`.

## Bằng chứng

- [Tổng hợp máy đọc được](output/review/final-validation.json).
- [Notebook WSL có outputs](output/review/standalone-run/cuda-image-stitching-final/Group09_Final.ipynb).
- [PDF WSL](output/review/standalone-run/cuda-image-stitching-final/Group09_Final.pdf).
- [Raw metrics, correctness, charts và gallery](output/review/standalone-run/cuda-image-stitching-final/output/final/).
- [Kiểm tra failure/CLI](output/check_final/checks.json).

Snapshot WSL giữ nguyên source, hashes và bộ kết quả tại thời điểm đo. Thử nghiệm hợp đồng thay dataset dùng fixture thử nghiệm. Panorama đầy đủ nằm trong thư mục output của từng lượt.

## Giới hạn trước khi nộp

CMU là dữ liệu tạm, không phải ảnh tự chụp; có resize phóng lên 4K. Nhóm cần thay dataset, Run all Colab, đọc/hoàn thiện phân tích failure và đóng góp cá nhân, rà soát PDF/slides, quay video Unlisted và kiểm tra quy định nộp của lớp. Xem `FINAL_STATUS.md`.

## Chốt kiểm tra source hiện tại

Lượt WSL mới đã ghi đủ 48/48 cấu hình thành công, 240 timed runs (5/cấu hình), không có cấu hình thất bại trên bộ CMU tạm. Cả 36 đối chiếu GPU/V0 và 12 đối chiếu synthetic đạt cổng kiểm tra mới. Bằng chứng nằm trong `output/review/pipeline-v2-validation/`; `readiness.json` vẫn báo chưa đủ điều kiện nộp vì dataset tạm, source chưa phát hành ở URL và WSL chưa có Nsight. Kết quả này không thay cho lần chạy Colab mới.
