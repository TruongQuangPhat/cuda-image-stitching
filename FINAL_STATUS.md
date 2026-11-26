# Trạng thái Final Project

## Đã có

- V0–V5 trong một CLI (`--version 0..5`). V4 render P6 bằng FP32; V5 cộng Harris bằng int32 chính xác. Cả hai nhắm hai kernel lớn nhất trong trace Nsight của V3 (trên T4: `harrisNms` ≈47%, `render` ≈23%).
- Dataset `Group09_Dataset.zip`: hai cảnh tự chụp (bờ sông, toà nhà), một cặp khó (trời ít texture), cặp CMU1 làm site 3 theo quyết định của nhóm. Toạ độ cắt nằm trong `dataset/CROPS.txt`.
- Lượt Run all trên Colab T4 (26/11/2026): `Group09_Final.ipynb` có outputs, `Group09_Final.pdf`, `Group09_Final_Development.zip`, dữ liệu đo trong `output/final/`.
- Slide Beamer `slides/main.pdf` (27 trang) dựng từ `output/final` bằng `slides/make_figures.py`.

## Kết quả T4

- E2E 4K: V0 9 354 ms → V1 182,6 ms (51×) → V5 82,2 ms (114×).
- Correctness 75/75 PASS so với V0; MAE lớn nhất của V4/V5 là 0,098 mức xám.
- V3 chỉ nhắm P5 (3,4% E2E) nên E2E 4K không cải thiện (0,94×); V4 giảm P6 từ 26,5 xuống 1,7 ms; V5 giảm P2 từ 40,2 xuống 15,3 ms.
- Cặp khó: 720p mọi version từ chối; 1080p/4K tạo được H nhưng méo (inlier dồn ở cột tàu).
- Sau lượt chạy, hai câu trong notebook được sửa cho khớp số T4 (thứ hạng kernel ở mục V4, lý do failure 720p) và PDF được xuất lại. Code và số đo không đổi.

## Còn phải làm

- [ ] Gắn URL HTTPS + SHA-256 của `Group09_Final_Source.zip` trong cell setup (blocker tự động duy nhất; khi đó ZIP xuất ra sẽ tên `Group09_Final.zip`).
- [ ] Xác nhận bảng đóng góp, quay video 20–30 phút (YouTube Unlisted), thêm link vào README và notebook.
