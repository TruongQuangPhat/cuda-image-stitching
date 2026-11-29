"""Regenerate the Final report shell in the Midterm's Vietnamese Markdown style.

Use --archive-only to update the ZIP template while preserving the executed notebook.
"""
import json
import sys
from pathlib import Path
import final_support as support

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)})


def code(cell_id, text):
    cells.append({"cell_type": "code", "id": cell_id, "metadata": {"cellView": "form"},
                  "execution_count": None, "outputs": [], "source": text.strip().splitlines(keepends=True)})


md("""
# Ghép ảnh panorama
**Nhóm 09 — Lập trình song song — Báo cáo cuối kỳ**

Nhóm xây dựng pipeline ghép hai ảnh có vùng chồng lấp bằng C++17/CUDA. V0 chạy một luồng CPU; V1 đưa mọi stage lên GPU; V2–V5 là bốn bản tối ưu, mỗi bản một ý chính và kế thừa bản trước: gom corner trước sort (V2), warp chấm inlier RANSAC (V3), render FP32 (V4) và Harris bằng tổng số nguyên chính xác (V5). Các phiên bản dùng cùng phương pháp, tham số và ảnh đầu vào.

## 1. Thành viên và cách chạy

| Thành viên | Phụ trách dự kiến theo stage | Phần theo version cần xác nhận |
|---|---|---|
| 23120318 — TRƯƠNG QUANG PHÁT | P1–P3: preprocessing, detection, description | V0/V1; V2 compaction; V5 Harris số nguyên |
| 23120329 — CHÂU HUỲNH PHÚC | P4–P5: matching, homography | V0/V1; V3 warp scoring, cùng kiểm tra V2/V5 |
| 23120334 — HUỲNH TẤN PHƯỚC | P6: warping/blending, tích hợp | V4 render FP32; CLI/build, benchmark, notebook, slides |

Đây là phân công đề xuất từ bản giữa kỳ; nhóm xác nhận đóng góp thực tế trước khi nộp. Mọi thành viên cần hiểu toàn pipeline, kể cả code ngoài phần mình phụ trách.

Trên Colab, chọn **GPU** rồi **Runtime → Run all**; không cần upload file nào. Ô setup tự tải `Group09_Final_Source.zip` từ [GitHub Release `final`](https://github.com/TruongQuangPhat/cuda-image-stitching/releases/tag/final) và kiểm tra SHA-256 đã ghim; ô dataset tự tải `Group09_Dataset.zip` cùng Release (muốn dùng dataset khác thì upload ZIP cùng tên vào **Files** trước khi chạy). Ô cuối lưu notebook có outputs, PDF/HTML và ZIP kết quả.

**Video thuyết trình:** nhóm bổ sung link YouTube Unlisted 20–30 phút sau khi quay. Chưa có video tại thời điểm tạo notebook này.
""")
code("setup", """# @title Thiết lập
from pathlib import Path
import hashlib
import sys
from urllib.request import urlopen

source_url, source_sha256 = "", ""
root = Path.cwd().resolve()
archive = root / "Group09_Final_Source.zip"
if source_url:
    if not source_url.startswith("https://"):
        raise ValueError("Source URL phải dùng HTTPS")
    with urlopen(source_url, timeout=60) as response:
        data = response.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != source_sha256:
        raise ValueError("Source ZIP vượt giới hạn hoặc sai SHA-256")
    archive.write_bytes(data)
source = archive if source_url or not (root / "src/final_setup.py").is_file() else root
sys.path.insert(0, str(source / "src"))
for name in ("final_setup", "final_support"):
    sys.modules.pop(name, None)  # Run all on a reused runtime must load the code just downloaded
from final_setup import start
report = start(root, (source_url, source_sha256) if source_url else None)
report.run("setup", report.setup)
""")

md("""
## 2. Bài toán và dữ liệu

Hai ảnh RGB A và B chụp cùng cảnh có vùng chung. Pipeline tìm điểm đặc trưng, ghép các descriptor, ước lượng homography B→A rồi biến đổi và trộn ảnh trên canvas chung. Homography phù hợp khi cảnh gần phẳng hoặc máy ảnh xoay quanh cùng vị trí; dịch chuyển ngang dễ gây parallax.

| Stage | Công việc | Đầu ra |
|---|---|---|
| P1 | RGB→gray, binomial blur 5×5 | Ảnh xám giảm nhiễu |
| P2 | Tháp ảnh, FAST-9, NMS, Harris, quota/top-K | Keypoints hai ảnh |
| P3 | Intensity-centroid, rotated BRIEF | Descriptor 256 bit |
| P4 | Hamming 2-NN, ratio test, kiểm tra tương hỗ | Các cặp khớp |
| P5 | Normalized DLT, RANSAC và refinement | H B→A, inliers |
| P6 | Canvas, inverse bilinear warp, feather | Panorama RGB |

| Cặp | Site | Loại | Nội dung |
|---|---|---|---|
| `school_standard` | Giảng đường | Chuẩn | Hai ảnh chụp thường từ hai vị trí gần nhau; B chụp xa hơn nên H có phối cảnh rõ; overlap khoảng 40–50% |
| `building_standard` | Toà nhà | Chuẩn | A, B cắt từ hai lần quét panorama khác nhau; mặt tiền phủ cây, đài phun, người đi lại; overlap 40% |
| `river_standard` | Bờ sông | Chuẩn | A, B cắt từ hai lần quét panorama khác nhau; tàu, cầu dây văng, cây; overlap 40% |
| `facade_challenging` | Giảng đường | Khó | Đứng yên, xoay máy; mặt tiền gồm các ô cột/ban công gần như giống hệt nhau |

`src/make_crops.py` cắt các cặp 16:9 từ ảnh gốc (`dataset/raw/originals/`) và ghi toạ độ vào `dataset/CROPS.txt`; với hai site panorama, khung B được đặt bằng homography giữa hai lần quét để overlap khoảng 40%. Ảnh panorama điện thoại đã được chiếu trụ nên quan hệ A–B ở hai site này gần tịnh tiến; cặp giảng đường có phối cảnh và parallax thật. Mỗi cặp được tạo ở 720p, 1080p và 4K từ cùng khung; ảnh gốc nhỏ hơn 4K nên mức lớn được phóng LANCZOS (cột `upscaled`).
""")
code("dataset", '# @title Chuẩn bị dữ liệu\nreport.run("dataset", report.prepare_dataset)')
md("""
## 3. Phương pháp và tham số

| Phần | Lựa chọn | Tham số chung V0–V5 |
|---|---|---|
| Gray/blur | BT.601 fixed point; binomial 5×5 | Luma 77/150/29, border clamp, làm tròn sau tổng trọng số |
| Detection | FAST-9, NMS 3×3, Harris 7×7 | FAST 20; Harris k=0,04; border 31 px |
| Pyramid/keypoints | 8 octave, quota theo tỷ lệ | Scale 1,2; tối đa 2.000 điểm/ảnh; đổi tọa độ theo tâm pixel và kích thước đã làm tròn mỗi trục |
| Description | Intensity-centroid, steered BRIEF | Patch 31; pattern cố định của nhóm, 256 bit |
| Matching | Brute-force Hamming, 2-NN | Ratio 0,8 và kiểm tra nearest neighbor tương hỗ; tie chọn chỉ số nhỏ nhất |
| Homography | Hartley normalized DLT, Jacobi, RANSAC | 2.000 hypotheses, seed 0xC5C14120, xorshift độc lập theo hypothesis |
| Inlier/refinement | Sai số chiếu B→A; fit lại inliers | Ngưỡng 3 px × input_width/800; refinement phải đạt tiêu chí inliers/sai số và canvas hợp lệ |
| Warping/blending | Inverse mapping, bilinear, feather giải tích | Weight theo khoảng cách nhỏ nhất tới bốn biên ảnh nguồn; canvas tối đa min(64 Mi pixel, 8 × diện tích ảnh đầu vào lớn hơn) |

Descriptor nhị phân giúp matching rẻ và hợp với `__popc`. DLT chuẩn hoá giảm vấn đề tỷ lệ toạ độ. RANSAC dùng cùng công thức sampling ở CPU và GPU nên so được các phiên bản mà không phụ thuộc lịch chạy thread.

So với Midterm, V0 Final thêm blur, sampling RANSAC theo hypothesis và feather giải tích (thay distance-map chamfer). Các thay đổi áp dụng cho mọi phiên bản Final, nên V0 được đo lại làm mẫu số speedup. Pattern BRIEF không tương thích từng bit với OpenCV ORB.

### Kiểm tra tính đúng

Hash grayscale và từng octave, tọa độ/octave keypoint, chỉ số cặp khớp và các count phải bằng nhau. Ngưỡng chênh response là 10<sup>-7</sup> và góc là 10<sup>-5</sup> rad. Descriptor bit khác ≤0,1%, projection CPU–GPU ≤1 px, kích thước canvas bằng nhau và MAE RGB ≤1 mức trong [0,255]. Với synthetic, cả CPU và GPU phải đạt sai số holdout <6 px so H chuẩn. Mỗi lượt ghi phiên đo, source, binary, input và hash đầu ra để khóa các cặp đối chiếu.
""")
code("correctness", '# @title Kiểm tra hình học và CPU–GPU\nreport.run("correctness", report.correctness)')
md("""
## 4. V0 — Tuần tự

`src/pipeline.cpp::sequential()` gọi các module C++ của nhóm và các primitive trong `geometry.h`. Hai ảnh được xử lý lần lượt trên một luồng CPU. P2 bao gồm xây pyramid; P3 bao gồm blur cho descriptor; P5 kiểm tra canvas khi chọn refinement; P6 thực hiện warping và blending.

Mỗi cấu hình gồm một warm-up và năm lượt đo trong cùng tiến trình. CPU đo bằng `std::chrono::high_resolution_clock`, GPU bằng CUDA events cho từng stage và transfer. E2E tính từ RGB đã decode đến khi output về host (gồm cấp phát workspace), không gồm đọc/ghi file. `kernel_ms` là tổng thời gian các stage theo CUDA events, còn gồm khoảng trống dispatch/Thrust; Nsight cho thời gian thuần của từng kernel. V0 và các bản GPU chạy trên cùng máy, cùng phiên.
""")
code("v0", '# @title Mã chính và đo V0\nreport.run("v0", lambda: report.version(0))')
md("""
## 5. V1 — CUDA cơ bản

Tất cả stage thuật toán chạy GPU. CPU điều phối allocation/launch và file I/O, nhận metadata để chọn kích thước output; không chạy homography/detection thay GPU.

| Stage | Thread/block mapping cơ bản |
|---|---|
| P1 | Một thread/pixel cho grayscale và blur, 256 threads/block |
| P2 | FAST/Harris/NMS theo pixel, 256 threads/block; Thrust sort trên device; quota và chọn feature trên device |
| P3 | Một thread/keypoint mỗi octave, 128 threads/block |
| P4 | Mỗi hướng dùng một thread/descriptor để duyệt ảnh còn lại với `__popc`, 128 threads/block; một thread gom matches tương hỗ |
| P5 | Một thread/hypothesis tính DLT và duyệt inliers, 32 threads/block; một thread chọn/refine best model trên GPU |
| P6 | Một thread/output pixel, inverse warp và feather, 256 threads/block |

V1 chỉ dùng global memory và kernel đơn giản để làm mốc GPU; lọc và xếp hạng keypoint đều trên GPU, sort dùng Thrust (CUDA Toolkit).
""")
code("v1", '# @title Mã chính, đo và kiểm chứng V1\nreport.run("v1", lambda: report.version(1))')
md("""
## 6. Các phiên bản tối ưu

### 6.1. V2 — Gom corner trước khi sort

**Bottleneck cần kiểm tra.** V1 sort toàn bộ chỉ số pixel của mỗi octave, kể cả pixel không qua FAST/NMS. Bảng dưới cho thời gian P2 và tỷ trọng của nó trong E2E của V1.
""")
code("bottleneck_v1", '# @title Bằng chứng trước V2\nreport.run("bottleneck_v1", lambda: report.bottleneck(1, "p2_ms"))')
md("""
**Ý tưởng và cài đặt.** Kernel `compactCorners()` dùng atomic counter để gom các pixel còn hợp lệ; chỉ sort tập đó. Comparator vẫn tie-break bằng chỉ số pixel nên thứ tự atomic không thay kết quả. Truyền một scalar count về host để chọn độ dài sort, không đưa keypoint hay phép lọc/ranking về CPU. V2 giữ nguyên mọi bước còn lại của V1.

**Kết quả và phân tích.** Compaction giảm dữ liệu cần sort nhưng thêm atomic, kernel launch và một lần chép scalar về host, nên ở ảnh nhỏ có thể không nhanh hơn. Hai cell dưới kiểm tra với V0 rồi so P2/E2E với V1.
""")
code("v2", '# @title Đo và kiểm chứng V2\nreport.run("v2", lambda: report.version(2))')
code("analysis_v2", '# @title Tác động của compaction\nreport.run("analysis_v2", lambda: report.optimization_analysis(2))')
md("""
### 6.2. V3 — Một warp chấm inlier cho mỗi hypothesis

**Bottleneck cần kiểm tra.** V2 vẫn chấm mọi correspondence của một hypothesis bằng một thread, dù các sai số chiếu độc lập. Bảng sau chỉ ra P5 và tỷ trọng E2E của V2. P5 còn bao gồm DLT/Jacobi và refinement; không quy toàn bộ thời gian P5 cho scoring.
""")
code("bottleneck_v2", '# @title Bằng chứng trước V3\nreport.run("bottleneck_v2", lambda: report.bottleneck(2, "p5_ms"))')
md("""
**Ý tưởng và cài đặt.** V3 giữ compaction của V2, tách hypothesis generation và scoring. Trong `scoreWarps()`, lane xử lý các correspondence stride 32, rồi `__shfl_down_sync` gộp inlier count và tổng error. DLT/refinement giữ cùng phương pháp và tham số. Warp reduction đổi thứ tự cộng số thực nên correctness được kiểm theo tolerance.

**Kết quả và phân tích.** Scoring thêm một kernel launch nhưng song song theo correspondence; khi ít match hoặc DLT chi phối P5, lợi ích nhỏ. Cell phân tích báo speedup của P5 và của E2E.
""")
code("v3", '# @title Đo và kiểm chứng V3\nreport.run("v3", lambda: report.version(3))')
code("analysis_v3", '# @title Tác động của warp scoring\nreport.run("analysis_v3", lambda: report.optimization_analysis(3))')
md("""
### 6.3. V4 — Render panorama bằng FP32

**Bottleneck.** Sau V3, bảng dưới cho thấy P6 (warping + blending) là stage lớn thứ hai và tăng theo diện tích canvas; trace Nsight của V3 (cell profiling) xếp `render` thứ hai, sau `harrisNms`, trong tổng thời gian kernel ở 4K. V4 xử lý `render` trước vì chỉ cần đổi kiểu số; `harrisNms` để dành cho V5. `renderPixel()` dùng FP64 cho phép chiếu, bilinear và feather. GPU phổ thông (T4, RTX 30xx) chạy FP64 chậm hơn FP32 32–64 lần.
""")
code("bottleneck_v3", '# @title Bằng chứng trước V4\nreport.run("bottleneck_v3", lambda: report.bottleneck(3, "p6_ms"))')
md("""
**Ý tưởng và cài đặt.** `renderFp32()` giữ nguyên thuật toán: inverse warp, bilinear, làm tròn màu và feather theo khoảng cách tới biên, nhưng tính bằng `float`. Sai số FP32 ở toạ độ ≤10⁴ px cỡ 10<sup>-3</sup> px, nhỏ hơn nhiều so với một mức xám; chỉ vài pixel ở ngưỡng làm tròn có thể lệch ±1. Đây là tối ưu "reduced precision where quality allows" và được kiểm bằng MAE ≤1 so với V0. Mọi stage P1–P5 giữ nguyên V3.

**Kết quả và phân tích.** Kỳ vọng P6 giảm mạnh; E2E giảm theo tỷ trọng P6 trong bản trước (Amdahl).
""")
code("v4", '# @title Đo và kiểm chứng V4\nreport.run("v4", lambda: report.version(4))')
code("analysis_v4", '# @title Tác động của render FP32\nreport.run("analysis_v4", lambda: report.optimization_analysis(4))')
md("""
### 6.4. V5 — Harris bằng tổng số nguyên chính xác

**Bottleneck.** Khi P6 đã nhỏ, P2 chiếm phần lớn thời gian kernel của V4; Nsight của V4 cho thấy `harrisNms` là kernel đắt nhất. Mỗi corner sau NMS cộng 49 số hạng FP64. Corner phân tán nên hầu hết warp đều có ít nhất một lane phải chạy vòng FP64 (warp divergence), các lane còn lại chờ.
""")
code("bottleneck_v4", '# @title Bằng chứng trước V5\nreport.run("bottleneck_v4", lambda: report.bottleneck(4, "p2_ms"))')
md("""
**Ý tưởng và cài đặt.** Gradient là hiệu hai byte, trọng số binomial là số nguyên, nên Σw·g² ≤ 4096·255² vừa `int32` và **chính xác tuyệt đối**. V5 cộng bằng số nguyên rồi chia một lần cho 4096·510², sau đó tính response như cũ. Kết quả đúng bằng giá trị toán học mà V0 xấp xỉ; response sau khi ép `float` trùng V0 nên keypoint, descriptor và matches không đổi. Các tối ưu V2–V4 được giữ.

**Kết quả và phân tích.** Kỳ vọng P2 giảm rõ ở mọi độ phân giải. Phần còn lại của E2E chủ yếu là cấp phát workspace, sort của Thrust và transfer.
""")
code("v5", '# @title Đo và kiểm chứng V5\nreport.run("v5", lambda: report.version(5))')
code("analysis_v5", '# @title Tác động của Harris số nguyên\nreport.run("analysis_v5", lambda: report.optimization_analysis(5))')
code("profiler", '# @title Profiling và lệnh tái lập\nreport.run("profiler", report.profiler)')
md("""
## 7. So sánh cuối cùng

Bảng ghi E2E và speedup (so V0 và so bản trước) cho từng cặp và kích thước; ô thiếu là cấu hình thất bại. Chart tổng hợp chỉ dùng các cấu hình thành công ở mọi version. Thời gian từng lượt nằm trong `output/final/timings_v*.csv`.

Cell Nsight (ở cuối mục 6) tóm tắt cho V1–V5, trên cùng cặp chuẩn: 5 kernel tốn thời gian GPU nhất, tổng thời gian transfer, và (ở V5) các CUDA API chiếm nhiều thời gian nhất. Bảng đầy đủ của `nsys stats` nằm trong `output/final/profiling/v*_stats.txt`. Số đo E2E lấy từ các lượt chạy không bật profiler.
""")
code("results", '# @title Bảng speedup, charts và breakdown\nreport.run("results", report.results)')
md("""
## 8. Ảnh trước và sau khi ghép

Mỗi cảnh hiển thị ảnh A, B (1080p), panorama V0 và panorama V5; hai panorama phải trùng nhau. Inlier/reprojection chỉ đo độ khớp của H với các điểm khớp, nên cần nhìn thêm cạnh công trình, bóng đôi và vùng nối.

**Failure case — `facade_challenging`.** Hai ảnh được chụp đúng hướng dẫn của đề (đứng yên, xoay máy), nhưng mặt tiền gồm các ô cột/ban công gần như giống hệt nhau. Descriptor của một góc ở ô này cũng giống góc tương ứng ở ô bên cạnh, nên ratio test loại phần lớn match và các match còn lại thường trỏ sai ô. RANSAC chọn H được nhiều match sai đồng thuận nhất: ảnh B bị đặt lệch so với vị trí thật, panorama có **bóng đôi** cột và lan can, và ở mức có ít inlier thì H còn méo phối cảnh. Inlier và reprojection vẫn trông hợp lý, nên chỉ nhìn số liệu không phát hiện được lỗi — phải nhìn ảnh. Số inlier/match của từng mức nằm trong metrics. Cách khắc phục: ưu tiên đặc trưng không lặp (cây, cột đèn, mép công trình), kiểm tra nhất quán sau warp (ví dụ NCC của vùng chồng lấp hoặc prior về overlap), descriptor ngữ cảnh rộng hơn, hoặc chụp sao cho vùng chồng lấp có vật thể không lặp. Cell cũng chạy đối chứng hai ảnh một màu để xác nhận cơ chế từ chối.
""")
code("gallery", '# @title Các cặp ảnh và kết quả\nreport.run("gallery", report.gallery)')
md("""
## 9. Kết luận và những điểm còn hạn chế

**Bài học.** (1) Mỗi tối ưu chỉ đáng giá theo tỷ trọng của stage nó nhắm tới: V3 tăng tốc phần chấm inlier nhưng P5 vốn nhỏ, nên E2E gần như không đổi; V4 và V5 nhắm đúng hai kernel lớn nhất trong trace nên E2E giảm rõ. (2) Trên GPU phổ thông, FP64 là cái bẫy: chỉ đổi sang FP32 hoặc số nguyên chính xác đã cho lợi lớn hơn mọi thay đổi mapping thread. (3) Kiểm tra chặt với V0 (hash, keypoint, matches, H, MAE) giúp tối ưu mạnh tay mà vẫn chứng minh được tính đúng.

**Hạn chế.** Hai site panorama dùng ảnh đã được điện thoại chiếu trụ nên quan hệ A–B gần tịnh tiến; chỉ cặp giảng đường có phối cảnh và parallax thật, và vì hai ảnh chụp ở hai vị trí nên mặt tiền vẫn có bóng đôi nhẹ khi ảnh B được phóng lên 4K. Ảnh gốc nhỏ hơn 4K nên mức lớn là ảnh phóng. Sau V5, phần lớn E2E không còn nằm trong kernel mà ở cấp phát `cudaMalloc`/`cudaFree` (kể cả bộ nhớ tạm của Thrust), sort và transfer pageable. Feather không xử lý ghosting do vật chuyển động (người đi bộ ở cặp toà nhà).

**Hướng tiếp theo.** Tái sử dụng workspace và caching allocator cho Thrust, pinned memory cho output, CUDA streams xử lý hai ảnh song song ở P1–P3, shared-memory tiling cho blur/FAST, và DLT/Jacobi theo warp. Về chất lượng: multi-band blending, bù phơi sáng và chiếu trụ cho panorama rộng.

## 10. Tài liệu tham khảo và công cụ AI

- Rublee et al. (2011), *ORB: An efficient alternative to SIFT*. FAST/Harris, orientation và rBRIEF trong `orb.cpp`, CUDA counterpart trong `cuda_stitching.cu`.
- Rosten & Drummond (2006), *Machine learning for high-speed corner detection*. FAST-9.
- Lowe (2004), *Distinctive Image Features from Scale-Invariant Keypoints*. Ratio test trong matching.
- Hartley & Zisserman (2004), *Multiple View Geometry in Computer Vision*, Algorithm 4.2. Normalized DLT trong `geometry.h` và module Midterm.
- Fischler & Bolles (1981), *Random Sample Consensus*. RANSAC và đánh giá inliers.
- Golub & Van Loan (2013), *Matrix Computations*, Jacobi eigensolver; dựa trên phần cài đặt của nhóm trong `homography.cpp`.
- Szeliski (2022), *Computer Vision: Algorithms and Applications*, 2nd edition. Warping và blending.
- [NVIDIA CUDA Programming Guide — asynchronous execution/events](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html): cách đo stage/transfer bằng events.
- [NVIDIA CCCL/Thrust](https://nvidia.github.io/cccl/): sort/sequence trên GPU; đây là thư viện CUDA Toolkit được dùng trong P2.
- [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/): trace kernel/API dùng làm bằng chứng bottleneck.
- [Repo nền tảng nhóm](https://github.com/TruongQuangPhat/cuda-image-stitching): baseline CPU và notebook Midterm; bản Final nằm ở nhánh `feature/final`. Source Final cũng đi kèm trong `Group09_Final_Source.zip`.

**Khai báo AI.** Nhóm sử dụng OpenAI Codex và Anthropic Claude (Claude Code) để hỗ trợ đọc yêu cầu, phát triển mã C++/CUDA (gồm V4/V5) và helper, cắt ảnh dataset, thiết kế phép kiểm tra, debugging, soạn notebook và slide LaTeX. Nhóm chịu trách nhiệm kiểm chứng kết quả và giải thích được code khi bảo vệ. Không có số đo GPU hoặc ảnh panorama giả được điền trước trong notebook này; mọi bảng/ảnh được tạo khi chạy.
""")
code("export", '# @title Kiểm tra và lưu báo cáo\nreport.run("export", report.finish)')

notebook = {"cells": cells, "metadata": {"colab": {"name": "Group09_Final.ipynb", "provenance": []},
             "accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
             "language_info": {"name": "python", "version": "3"}}, "nbformat": 4, "nbformat_minor": 5}
for i, cell in enumerate(cells):
    cell.setdefault("id", f"markdown_{i}")
if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "Group09_Final.ipynb"
    if "--pin" in sys.argv:
        # --pin URL SHA256: write only the notebook with the released source pinned; the ZIP stays as released.
        url, sha = sys.argv[sys.argv.index("--pin") + 1:sys.argv.index("--pin") + 3]
        assert url.startswith("https://") and len(sha) == 64, "Cần URL HTTPS và SHA-256 64 ký tự"
        setup = next(c for c in cells if c.get("id") == "setup")
        text = "".join(setup["source"]) if isinstance(setup["source"], list) else setup["source"]
        assert text.count('source_url, source_sha256 = "", ""') == 1
        setup["source"] = text.replace('source_url, source_sha256 = "", ""', f'source_url, source_sha256 = "{url}", "{sha}"')
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
        print(path)
        sys.exit()
    if "--archive-only" not in sys.argv:
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(support.package_sources(path, template=notebook))
