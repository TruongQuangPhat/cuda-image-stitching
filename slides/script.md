# Kịch bản thuyết trình — Nhóm 09, CSC14120

Slide: `slides/Group09_Slides.pdf` (18 slide). Tổng thời lượng mục tiêu 10:00, sau đó 5 phút hỏi đáp.
Mọi số trong lời nói lấy từ output cell của `Group09_Final.ipynb` (Tesla T4, 1 warm-up + 10 lượt đo mỗi cấu hình) hoặc từ `output/final/`.

## Slide 1 — Trang bìa

**Người nói:** Phước · **Thời lượng:** 0:10

Kính chào thầy và các bạn. Nhóm 09 trình bày đề tài ghép ảnh panorama song song bằng CUDA, gồm bản tuần tự V0 và bảy phiên bản GPU từ V1 đến V7.

## Slide 2 — Bài toán và pipeline

**Người nói:** Phước · **Thời lượng:** 0:40

Bài toán nhận hai ảnh có vùng chồng lấp và tạo một panorama; ảnh B được warp vào hệ toạ độ của ảnh A. Pipeline gồm sáu stage. P1 chuyển ảnh sang mức xám và làm mờ. P2 tìm keypoint bằng FAST-9 và xếp hạng bằng Harris. P3 tạo descriptor rBRIEF 256 bit; ba stage đầu chạy riêng cho từng ảnh. P4 ghép descriptor bằng khoảng cách Hamming. P5 ước lượng homography bằng DLT trong RANSAC. P6 warp ảnh B và trộn feather.

## Slide 3 — Các phiên bản

**Người nói:** Phước · **Thời lượng:** 0:20

V0 chạy tuần tự trên CPU và là mẫu số của mọi speedup; V1 đưa sáu stage lên GPU. Từ V2 đến V7, mỗi bản thêm đúng một ý, nhắm vào thành phần lớn nhất mà Nsight đo được ở bản trước. Cột cuối là stage chịu ảnh hưởng.

## Slide 4 — Dữ liệu

**Người nói:** Phúc · **Thời lượng:** 0:30

Dataset gồm bốn cặp ảnh: tòa F cơ sở 2 của trường, VNG Campus, cầu Phú Mỹ và ký túc xá ĐHQG khu B. Ba cặp đầu là cặp chuẩn; cặp KTX là cặp challenge. Mỗi cặp chạy ở 720p, 1080p và 4K. Mỗi bản GPU được so với V0 trên cùng input: keypoint, match, sai lệch chiếu của H không quá 1 px, kích thước canvas và MAE panorama. V1 đến V7 đạt mọi tiêu chí ở 9 trên 9 cấu hình chuẩn.

## Slide 5 — V0 — Tuần tự trên CPU

**Người nói:** Phát · **Thời lượng:** 0:35

V0 là bản tuần tự: mỗi stage là một vòng lặp trên một luồng CPU. P1, P2 và P6 duyệt từng pixel; P3 và P4 duyệt từng keypoint; P5 thử lần lượt 2.000 hypothesis RANSAC. Vì vậy chi phí các stage theo pixel tăng theo diện tích ảnh. Biểu đồ cho thấy P2 chiếm 55.5% E2E ở 720p, 63.8% ở 1080p và 69.4% ở 4K, nơi E2E là 8642.15 ms. P2 là mục tiêu đầu tiên.

## Slide 6 — V1 — Sáu stage trên GPU

**Người nói:** Phát · **Thời lượng:** 0:35

V1 đưa cả sáu stage lên GPU bằng kernel cơ bản. P1, P2 và P6 giao mỗi pixel cho một thread; P3 và P4 giao mỗi keypoint cho một thread; P5 giao mỗi hypothesis cho một thread. Hai điểm còn tuần tự: P2 sort mọi pixel của mỗi octave bằng Thrust, và một thread duy nhất chọn model. E2E ở 4K còn 170.16 ms, nhanh ×50.8 so với V0.

## Slide 7 — V2 — Gom corner trước sort

**Người nói:** Phúc · **Thời lượng:** 0:40

Nsight của V1 ở 4K xếp Thrust sort hạng nhất với 35.1% thời gian kernel. V2 đổi cách chuẩn bị dữ liệu cho sort theo ba bước. FAST và NMS đánh dấu corner trên ảnh. Một bộ đếm atomic gom các corner đó thành mảng liên tục. Sau đó chỉ sort mảng corner và chọn top keypoint như V1, nên lượng dữ liệu cần sort giảm mạnh. P2 nhanh ×2.1 ở 4K, từ 91.39 xuống 43.55 ms.

## Slide 8 — V3 — Harris bằng tổng số nguyên

**Người nói:** Phúc · **Thời lượng:** 0:40

Sau V2, kernel Harris + NMS chiếm 45.5% thời gian kernel ở 4K, vì Harris cộng bằng FP64, vốn chậm trên Tesla T4. Harris cần ba tổng có trọng số trên cửa sổ 7×7: tổng có trọng số của bình phương gradient theo x, của bình phương gradient theo y, và của tích hai gradient. Gradient là hiệu hai byte và trọng số binomial là số nguyên, nên V3 cộng ba tổng này chính xác bằng int32, rồi chỉ chia một lần cho hằng chuẩn hoá để tính response Harris. P2 nhanh ×3.4 ở 4K; response trùng V0.

## Slide 9 — V4 — Render FP32

**Người nói:** Phước · **Thời lượng:** 0:40

Sau V3, kernel render của P6 chiếm 48.5% thời gian kernel ở 4K. Mỗi thread xử lý một pixel output: chiếu ngược pixel đó qua H về ảnh nguồn, nội suy bilinear và tính trọng số feather. V4 giữ nguyên thuật toán này, chỉ đổi kiểu số từ FP64 sang FP32. P6 nhanh ×15.5 ở 4K, từ 23.79 xuống 1.54 ms, và output vẫn đạt mọi tiêu chí so với V0. Lúc này cấp phát và output chiếm 44.3% E2E.

## Slide 10 — V5 — Workspace bền

**Người nói:** Phước · **Thời lượng:** 0:45

V5 nhắm vào cấp phát và output. Ở lần gọi đầu, V5 cấp phát vùng nhớ GPU và vùng tạm cho Thrust một lần. Output dùng bộ nhớ host pinned đã cấp phát sẵn, nên D2H chép thẳng vào đó. Các lần gọi sau tái sử dụng toàn bộ, không cấp phát lại. Ở 4K, thành phần cấp phát và output giảm từ 31.55 xuống 3.45 ms, tức nhanh ×9.1. Output giống V4 từng byte.

## Slide 11 — V6 — Một warp mỗi keypoint

**Người nói:** Phát · **Thời lượng:** 0:40

Ở 720p sau V5, kernel descriptor chiếm 31.0% thời gian kernel, vì mỗi thread tự tính cả descriptor. V6 giao mỗi keypoint cho một warp 32 thread. Mỗi thread cộng moment trên một cột của patch, rồi warp gộp lại để tính góc. Sau đó, mỗi vòng 32 thread làm 32 phép so sánh và ghép thành 32 bit; tám vòng cho đủ 256 bit. P3 nhanh ×3.8 ở 720p, từ 5.97 xuống 1.56 ms. Output giống V5 từng byte.

## Slide 12 — V7 — RANSAC hợp tác

**Người nói:** Phát · **Thời lượng:** 0:45

Sau V6, kernel chọn model trên một thread chiếm 19.5% thời gian kernel ở 720p. V7 chia P5 cho warp và block. Mỗi warp chấm điểm một hypothesis trên mọi match. Một block 256 thread chọn model tốt nhất bằng reduction, gom inlier và cộng ma trận refine song song; một thread giải hệ 9×9. P5 nhanh ×1.2 đến ×1.4. E2E 720p bằng ×0.9 so với V6, nhưng phần chậm hơn nằm ở P2 đến P4, các stage V7 không sửa; đó là độ lệch giữa hai lần đo, slide sau phân tích kỹ.

## Slide 13 — Tổng hợp hiệu năng

**Người nói:** Phúc · **Thời lượng:** 0:40

Biểu đồ bên trái cho speedup E2E tích luỹ so với V0; bảng bên phải ghi bản nhanh nhất ở mỗi mức. Ở 1080p, V7 đạt 15.46 ms, tức ×145.4. Ở 4K, V7 đạt 40.35 ms, tức ×214.2 so với V0. Ở 720p, bảng ghi V6 xấp xỉ V7: V6 đạt 15.11 ms và V7 đạt 16.19 ms. Mỗi bản chạy 10 lượt liền nhau trong một lần đo riêng nên chịu chung trạng thái của máy đo; trung bình khử nhiễu giữa các lượt nhưng giữ độ lệch của cả lần đo. P2 đến P4 của V6 và V7 dùng chung code và cho cùng keypoint, cùng match, vậy mà tổng thời gian lệch 1.694 ms, lớn hơn mức P5 của V7 giảm, từ 5.00 xuống 4.34 ms. Nsight trên cùng một cặp ảnh cho thấy chính các kernel này lệch tới 23.5% giữa hai lần đo, theo cả hai chiều: chậm hơn khoảng 4% ở 720p và nhanh hơn 18 đến 23.5% ở 4K. Vì vậy chênh lệch ở 720p đến từ lần đo, không từ V7.

## Slide 14 — Pipeline trên một cặp ảnh

**Người nói:** Phúc · **Thời lượng:** 0:40

Tăng tốc như vậy nhưng kết quả ghép không đổi. Đây là cặp tòa F ở 1080p. Chấm xanh là keypoint: P2 giữ đủ 2.000 điểm trên mỗi ảnh. Vòng cam là keypoint có match: sau ratio test và kiểm tra tương hỗ còn 107 cặp. Dấu × hồng là inlier RANSAC giữ lại: 43 cặp, tức 40.2% số match; các đường xanh lục nối một mẫu cặp inlier, và từ đó P6 tạo panorama 3329 × 1284. V1 đến V7 chỉ đổi cách chia việc cho GPU, nên so với V0 cho cùng keypoint và match, H lệch không quá 1 px và MAE không quá 0.003293.

## Slide 15 — Kết quả ghép

**Người nói:** Phước · **Thời lượng:** 0:20

Đây là panorama của V7 ở 1080p cho ba cặp chuẩn: tòa F, VNG Campus và cầu Phú Mỹ. Cả ba khớp V0, MAE lớn nhất chỉ 0.003293 mức xám.

## Slide 16 — Failure case: cặp challenge

**Người nói:** Phúc · **Thời lượng:** 0:40

Cặp challenge chụp trong điều kiện thiếu sáng; ảnh trên slide được tăng sáng bốn lần chỉ để hiển thị. So với cặp tòa F ở slide 14, khác biệt nằm ngay từ keypoint: ảnh tối và ít cạnh nên chỉ đạt 2.7 đến 12.3% quota 2.000. Ở 1080p chỉ còn 5 inlier, phủ 2.7% ảnh A, trong khi cặp tòa F có 43 inlier phủ 29.8%; các cặp chuẩn phủ 14.4 đến 33.6%. Homography ước lượng từ vùng nhỏ như vậy bị suy biến, và V0 đến V7 cùng từ chối H thay vì xuất panorama sai.

## Slide 17 — Kết luận

**Người nói:** Phát · **Thời lượng:** 0:35

Kết luận gồm bốn ý. Kết quả: ảnh 4K giảm từ 8642.15 ms xuống 40.35 ms, tức ×214.2 trên T4. Tính đúng: V1 đến V7 cho cùng keypoint và match như V0, H lệch không quá 1 px. Hiệu quả nhất là bỏ FP64, P6 nhanh ×15.5, và cắt chi phí cấp phát, ×9.1. Giới hạn: ảnh thiếu sáng làm H suy biến, và ở 4K transfer chiếm 35.8% E2E. Nhóm rút ra ba bài học: tối ưu theo profiling, FP64 đắt trên T4, và phải đo cả chi phí ngoài kernel.

## Slide 18 — Cảm ơn

**Người nói:** Phát · **Thời lượng:** 0:05

Cảm ơn thầy và các bạn đã lắng nghe.

## Tổng thời lượng theo người

| Người trình bày | Slide | Thời lượng |
|---|---|---|
| Huỳnh Tấn Phước | 1, 2, 3, 9, 10, 15 | 0:10 + 0:40 + 0:20 + 0:40 + 0:45 + 0:20 = 2:55 |
| Châu Huỳnh Phúc | 4, 7, 8, 13, 14, 16 | 0:30 + 0:40 + 0:40 + 0:40 + 0:40 + 0:40 = 3:50 |
| Trương Quang Phát | 5, 6, 11, 12, 17, 18 | 0:35 + 0:35 + 0:40 + 0:45 + 0:35 + 0:05 = 3:15 |
| **Tổng** | 18 slide | **10:00** |
