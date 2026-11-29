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

Nhóm xây dựng pipeline ghép hai ảnh có vùng chồng lấp bằng C++17/CUDA. V0 chạy một luồng CPU; V1 đưa mọi stage lên GPU; V2–V6 là năm bản tối ưu, mỗi bản một ý chính và kế thừa bản trước: gom corner trước sort (V2), warp chấm inlier RANSAC (V3), render FP32 (V4), Harris bằng tổng số nguyên chính xác (V5) và gom cấp phát bộ nhớ thiết bị (V6). Các phiên bản dùng cùng phương pháp, tham số và ảnh đầu vào.

> **Dữ liệu:** hai cảnh tự chụp (bờ sông và sân trước toà nhà, chụp panorama bằng điện thoại rồi cắt thành cặp 16:9) cùng một cặp CMU/OpenPano công khai làm site 3 theo quyết định của nhóm. Cặp khó là vùng trời ít texture. Ảnh gốc nhỏ hơn 4K nên các mức lớn được phóng LANCZOS; bảng dữ liệu ghi rõ cột `upscaled`.

## 1. Thành viên và cách chạy

| Thành viên | Phụ trách dự kiến theo stage | Phần theo version cần xác nhận |
|---|---|---|
| 23120318 — TRƯƠNG QUANG PHÁT | P1–P3: preprocessing, detection, description | V0/V1; V2 compaction; V5 Harris số nguyên |
| 23120329 — CHÂU HUỲNH PHÚC | P4–P5: matching, homography | V0/V1; V3 warp scoring, cùng kiểm tra V2/V5 |
| 23120334 — HUỲNH TẤN PHƯỚC | P6: warping/blending, tích hợp | V4 render FP32; CLI/build, benchmark, notebook, slides |

Đây là phân công đề xuất từ bản giữa kỳ; nhóm xác nhận đóng góp thực tế trước khi nộp. Mọi thành viên cần hiểu toàn pipeline, kể cả code ngoài phần mình phụ trách.

Trên Colab, chọn **GPU**, upload `Group09_Final_Source.zip` và `Group09_Dataset.zip` vào **Files**, rồi **Runtime → Run all** (hoặc điền URL HTTPS + SHA-256 của source ZIP trong cell setup). Ô cuối lưu notebook có outputs, PDF/HTML và ZIP kết quả.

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
| `river_standard` | Bờ sông | Chuẩn | Tàu, cầu dây văng, cây; overlap 40% |
| `building_standard` | Toà nhà | Chuẩn | Mặt tiền phủ cây, đài phun, sân đá; overlap 40% |
| `cmu1_standard` | CMU1 | Chuẩn | Cặp công khai [OpenPano 0.1](https://github.com/ppwwyyxx/OpenPano/releases/tag/0.1), `temporary=True` |
| `river_sky_challenging` | Bờ sông | Khó | Gần như chỉ có trời/mây, overlap 35% — ít texture |

Hai ảnh gốc là panorama chụp bằng điện thoại khi **đứng yên và xoay máy**; nhóm cắt hai khung 16:9 chồng lấp 35–40% (`dataset/CROPS.txt` ghi toạ độ). Vì cùng một ảnh panorama, quan hệ giữa hai khung gần như tịnh tiến và không có lệch phơi sáng, nên các cặp chuẩn dễ hơn hai lần chụp riêng — đây là giới hạn của dữ liệu. Mỗi cặp được tạo ở 1280×720, 1920×1080 và 3840×2160 từ cùng khung; cột `upscaled` cho biết mức nào được phóng.
""")
code("dataset", '# @title Chuẩn bị dữ liệu\nreport.run("dataset", report.prepare_dataset)')
md("""
## 3. Phương pháp và tham số

| Phần | Lựa chọn | Tham số chung V0–V6 |
|---|---|---|
| Gray/blur | BT.601 fixed point; binomial 5×5 | Luma 77/150/29, border clamp, làm tròn sau tổng trọng số |
| Detection | FAST-9, NMS 3×3, Harris 7×7 | FAST 20; Harris k=0,04; border 31 px |
| Pyramid/keypoints | 8 octave, quota theo tỷ lệ | Scale 1,2; tối đa 2.000 điểm/ảnh; đổi tọa độ theo tâm pixel và kích thước đã làm tròn mỗi trục |
| Description | Intensity-centroid, steered BRIEF | Patch 31; pattern cố định của nhóm, 256 bit |
| Matching | Brute-force Hamming, 2-NN | Ratio 0,8 và kiểm tra nearest neighbor tương hỗ; tie chọn chỉ số nhỏ nhất |
| Homography | Hartley normalized DLT, Jacobi, RANSAC | 2.000 hypotheses, seed 0xC5C14120, xorshift độc lập theo hypothesis |
| Inlier/refinement | Sai số chiếu B→A; fit lại inliers | Ngưỡng 3 px × input_width/800; refinement phải đạt tiêu chí inliers/sai số và canvas hợp lệ |
| Warping/blending | Inverse mapping, bilinear, feather giải tích | Weight theo khoảng cách nhỏ nhất tới bốn biên ảnh nguồn; canvas tối đa min(64 Mi pixel, 8 × diện tích ảnh đầu vào lớn hơn) |

ORB-style với descriptor nhị phân giảm chi phí matching và phù hợp `__popc`. DLT chuẩn hóa giảm vấn đề tỷ lệ tọa độ; Jacobi vẫn dùng FP64 và có thể là bottleneck trên GPU phổ thông. Sampling RANSAC dùng cùng công thức ở CPU/GPU để so các phiên bản mà không phụ thuộc lịch chạy thread.

So với Midterm, V0 Final thêm blur preprocessing, dùng sampling theo hypothesis và feather giải tích thay cho distance-map chamfer. Các thay đổi này áp dụng cho **mọi** phiên bản Final; số đo V0 Midterm không dùng làm mẫu số speedup. Feather giải tích tránh phụ thuộc giữa các pixel của hai lượt quét chamfer, nhưng không sửa được ghosting do parallax hay lệch phơi sáng. Pattern BRIEF không tương thích từng bit với OpenCV ORB.

### Kiểm tra tính đúng

Hash grayscale và từng octave, tọa độ/octave keypoint, chỉ số cặp khớp và các count phải bằng nhau. Ngưỡng chênh response là 10⁻⁷ và góc là 10⁻⁵ rad. Descriptor bit khác ≤0,1%, projection CPU–GPU ≤1 px, kích thước canvas bằng nhau và MAE RGB ≤1 mức trong [0,255]. Với synthetic, cả CPU và GPU phải đạt sai số holdout <6 px so H chuẩn. Mỗi lượt ghi phiên đo, source, binary, input và hash đầu ra để khóa các cặp đối chiếu.
""")
code("correctness", '# @title Kiểm tra hình học và CPU–GPU\nreport.run("correctness", report.correctness)')
md("""
## 4. V0 — Tuần tự

`src/pipeline.cpp::sequential()` gọi các module C++ của nhóm và các primitive trong `geometry.h`. Hai ảnh được xử lý lần lượt trên một luồng CPU. P2 bao gồm xây pyramid; P3 bao gồm blur cho descriptor; P5 kiểm tra canvas khi chọn refinement; P6 thực hiện warping và blending.

Mỗi cấu hình có một warm-up và ít nhất năm lượt đo trong cùng tiến trình. CPU dùng `std::chrono::high_resolution_clock`; GPU dùng CUDA events cho từng stage và transfer. E2E bắt đầu với RGB đã decode sẵn, gồm allocation workspace và output về host, loại disk load/save và diagnostic trace. Workspace teardown sau khi output đã sẵn sàng không tính vào E2E. `kernel_ms` là tổng khoảng device events của các stage, còn có dispatch/Thrust gaps; trace Nsight mới cho duration từng kernel thuần túy.

Mỗi dòng kết quả ghi tên GPU; V0 cũng được chạy trên cùng host/session với các bản GPU. Notebook giữ raw từng lượt, mean, minimum và standard deviation. Không dùng kết quả ở GPU/session khác trong cùng bảng.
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

V1 dùng global memory và các kernel rõ ràng để làm mốc GPU. Quota là tham số cấu hình, tính trên host; lọc/ranking các keypoint theo dữ liệu thực hiện trên GPU. Phần sort dùng Thrust của CUDA Toolkit và được ghi nguồn trong References.
""")
code("v1", '# @title Mã chính, đo và kiểm chứng V1\nreport.run("v1", lambda: report.version(1))')
md("""
## 6. Các phiên bản tối ưu

### 6.1. V2 — Gom corner trước khi sort

**Bottleneck cần kiểm tra.** V1 sort toàn bộ chỉ số pixel của mỗi octave, kể cả pixel không qua FAST/NMS. Bảng dưới lấy P2 và tỷ trọng E2E từ số đo V1 vừa chạy. Nó cho biết phần công việc này lớn đến đâu ở từng kích thước; nếu P2 không chi phối thì giới hạn cải thiện E2E cũng nhỏ.
""")
code("bottleneck_v1", '# @title Bằng chứng trước V2\nreport.run("bottleneck_v1", lambda: report.bottleneck(1, "p2_ms"))')
md("""
**Ý tưởng và cài đặt.** Kernel `compactCorners()` dùng atomic counter để gom các pixel còn hợp lệ; chỉ sort tập đó. Comparator vẫn tie-break bằng chỉ số pixel nên thứ tự atomic không thay kết quả. Truyền một scalar count về host để chọn độ dài sort, không đưa keypoint hay phép lọc/ranking về CPU. V2 giữ nguyên mọi bước còn lại của V1.

**Kết quả và phân tích.** Các cell tiếp theo so correctness với V0, đo P2/E2E rồi tính tốc độ so V1. Compaction giảm dữ liệu sort nhưng thêm atomics, kernel launch và scalar transfers; ở ảnh nhỏ có thể chậm hơn. Nhận xét phải dựa bảng thực tế, không giả định V2 luôn thắng.
""")
code("v2", '# @title Đo và kiểm chứng V2\nreport.run("v2", lambda: report.version(2))')
code("analysis_v2", '# @title Tác động của compaction\nreport.run("analysis_v2", lambda: report.optimization_analysis(2))')
md("""
### 6.2. V3 — Một warp chấm inlier cho mỗi hypothesis

**Bottleneck cần kiểm tra.** V2 vẫn chấm mọi correspondence của một hypothesis bằng một thread, dù các sai số chiếu độc lập. Bảng sau chỉ ra P5 và tỷ trọng E2E của V2. P5 còn bao gồm DLT/Jacobi và refinement; không quy toàn bộ thời gian P5 cho scoring.
""")
code("bottleneck_v2", '# @title Bằng chứng trước V3\nreport.run("bottleneck_v2", lambda: report.bottleneck(2, "p5_ms"))')
md("""
**Ý tưởng và cài đặt.** V3 giữ compaction của V2, tách hypothesis generation và scoring. Trong `scoreWarps()`, lane xử lý các correspondence stride 32, rồi `__shfl_down_sync` gộp inlier count và tổng error. DLT/refinement giữ cùng phương pháp và tham số. Warp reduction đổi thứ tự cộng số thực, nên correctness phải kiểm tra hình học/ảnh trong tolerance; không mặc định mọi máy đều giống từng bit.

**Kết quả và phân tích.** So với V2, scoring có thêm kernel launch nhưng khai thác song song theo correspondence. Khi ít matches hoặc DLT chi phối P5, tối ưu này có thể ít tác dụng hoặc chậm hơn. Cell phân tích báo cả stage speedup và E2E speedup.
""")
code("v3", '# @title Đo và kiểm chứng V3\nreport.run("v3", lambda: report.version(3))')
code("analysis_v3", '# @title Tác động của warp scoring\nreport.run("analysis_v3", lambda: report.optimization_analysis(3))')
md("""
### 6.3. V4 — Render panorama bằng FP32

**Bottleneck.** Sau V3, bảng dưới cho thấy P6 (warping + blending) là stage lớn thứ hai và tăng theo diện tích canvas; trace Nsight của V3 (cell profiling) xếp `render` thứ hai, sau `harrisNms`, trong tổng thời gian kernel ở 4K (trên T4 lần lượt khoảng 23% và 47%). V4 xử lý `render` trước vì chỉ cần đổi kiểu số; `harrisNms` để dành cho V5. `renderPixel()` dùng FP64 cho phép chiếu, bilinear và feather. GPU phổ thông (T4, RTX 30xx) chạy FP64 chậm hơn FP32 32–64 lần.
""")
code("bottleneck_v3", '# @title Bằng chứng trước V4\nreport.run("bottleneck_v3", lambda: report.bottleneck(3, "p6_ms"))')
md("""
**Ý tưởng và cài đặt.** `renderFp32()` giữ nguyên thuật toán: inverse warp, bilinear, làm tròn màu và feather theo khoảng cách tới biên, nhưng tính bằng `float`. Sai số FP32 ở toạ độ ≤10⁴ px cỡ 10⁻³ px, nhỏ hơn nhiều so với một mức xám; chỉ vài pixel ở ngưỡng làm tròn có thể lệch ±1. Đây là tối ưu "reduced precision where quality allows" và được kiểm bằng MAE ≤1 so với V0. Mọi stage P1–P5 giữ nguyên V3.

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
md("""
### 6.5. V6 — Gom cấp phát bộ nhớ

**Bottleneck.** Sau V5, phần lớn E2E không còn nằm trong kernel. Bảng đầu lấy số đo V5 vừa chạy và tách `overhead_ms = e2e_ms − kernel_ms − h2d_ms − d2h_ms`: thời gian E2E không thuộc stage event hay transfer nào, chủ yếu là cấp phát workspace trước H2D. Mỗi lần gọi `cudaPipeline()` tạo từng `Buffer` bằng một `cudaMalloc` riêng: RGB và từng octave của hai ảnh, candidates/features/descriptors, các buffer P2 và matching/RANSAC. Thêm vào đó, mỗi `thrust::sort` trong P2 (mỗi octave mỗi ảnh, cộng hai sort chọn feature) tự `cudaMalloc`/`cudaFree` bộ nhớ tạm. `cudaFree` đồng bộ ngầm với device nên phần này nằm *trong* khoảng event của P2, không nằm trong `overhead_ms`. Bảng thứ hai là `cuda_api_sum` từ trace Nsight của V5 trên cùng input: tỷ trọng thời gian CUDA API và số lần gọi `cudaMalloc`/`cudaFree`. Teardown sau khi output sẵn sàng không tính vào E2E, nên `cudaFree` của các buffer chỉ ảnh hưởng qua phần nằm trong sort.
""")
code("bottleneck_v5", '# @title Bằng chứng trước V6\nreport.run("bottleneck_v5", lambda: (report.bottleneck(5, "overhead_ms"), report.allocation_bottleneck(5)))')
md("""
**Ý tưởng và cài đặt.** V6 giữ nguyên mọi kernel, tham số và thứ tự phép tính của V5; chỉ đổi nơi lấy bộ nhớ thiết bị.

1. **Arena.** Trước khi cấp phát, `cudaPipeline()` cộng kích thước của mọi buffer đã biết trước (mọi thứ trừ panorama), mỗi buffer làm tròn lên bội 256 byte, rồi gọi `cudaMalloc` đúng một lần. `Arena::take()` chia vùng đó bằng bump pointer; `Buffer` lấy từ arena có `owned=false` nên destructor không `cudaFree`. Nếu kế hoạch và các buffer lệch nhau, `take()` báo lỗi thay vì ghi chồng.
2. **Thrust allocator.** Ba lệnh sort nhận `thrust::cuda::par(allocator)`. `ThrustAllocator` lấy bộ nhớ tạm từ `ThrustScratch`: một vùng ở cuối arena, đủ cho sort lớn nhất theo ước lượng. Vùng chỉ lớn lên, không co lại. Khi Thrust xin nhiều hơn vùng hiện có, scratch cấp phát vùng mới lớn hơn (hoặc một block riêng nếu vùng cũ còn đang dùng), không ghi tràn.
3. **Panorama** vẫn cấp phát riêng sau P5, vì kích thước canvas chỉ biết khi `Status` về host; giữ kiểm tra `cudaMemGetInfo`.
4. **Đo trung thực.** Arena được cấp phát bên trong vùng E2E của từng lần chạy, đúng chỗ V1–V5 gọi `cudaMalloc`, và giải phóng khi hàm trả về. Không giữ bộ nhớ qua các lượt `--runs` và không dồn cấp phát vào warm-up.

Vì không đổi phép tính, output V6 phải **giống hệt V5 từng byte**: cell kiểm chứng so với V0 như mọi bản và thêm cột so với V5 (pixel panorama, H, counts và toàn bộ trace).
""")
code("v6", '# @title Đo và kiểm chứng V6\nreport.run("v6", lambda: report.version(6))')
md("""
**Kết quả và phân tích.** Kỳ vọng `overhead_ms` giảm vì số `cudaMalloc` trước H2D chỉ còn một; P2 giảm vì sort không còn `cudaMalloc`/`cudaFree` đồng bộ; thời gian kernel thuần (Nsight) không đổi. Một `cudaMalloc` lớn vẫn tốn thời gian ánh xạ trang, nên mức giảm phụ thuộc driver và kích thước ảnh, và có thể nhỏ ở 720p. Cell profiling cho số lần gọi `cudaMalloc`/`cudaFree` của V6 để so với bảng V5 ở trên. Nhận xét dựa trên bảng thực tế.
""")
code("analysis_v6", '# @title Tác động của gom cấp phát\nreport.run("analysis_v6", lambda: report.optimization_analysis(6))')
code("profiler", '# @title Profiling và lệnh tái lập\nreport.run("profiler", report.profiler)')
md("""
## 7. So sánh cuối cùng

Bảng ghi từng cặp/kích thước, speedup E2E so V0 và bản trước. Chart tổng hợp dùng **cùng tập cấu hình thành công ở cả V0–V6** và lấy tỷ số của thời gian trung bình; không âm thầm bỏ failure khỏi bảng chi tiết. Các ô thiếu được giữ là thiếu. Thời gian từng lượt nằm trong `output/final/timings_v*.csv`.

Cell Nsight (ở cuối mục 6) báo tổng duration CUDA thuần cho từng kernel, transfer và CUDA API, trên cùng cặp chuẩn ở V1–V6. Báo cáo E2E dùng các lượt đo riêng không bật profiler. Nếu thiếu trace, gói xuất được đánh dấu là bản phát triển.
""")
code("results", '# @title Bảng speedup, charts và breakdown\nreport.run("results", report.results)')
md("""
## 8. Ảnh trước và sau khi ghép

Gallery dùng ảnh đầu vào 1080p và panorama của từng version. Với mỗi cảnh, nhóm cần xem các cạnh công trình, bóng đôi và độ sáng vùng nối. Inlier/reprojection đo độ phù hợp của H với điểm khớp, chưa chứng minh toàn bộ ảnh ghép đẹp.

Mỗi cảnh hiển thị ảnh A, B, panorama V0 và panorama của bản tối ưu cuối; hai panorama phải trùng nhau bằng mắt. Bảng failure liệt kê cấu hình thất bại.

**Failure case — `river_sky_challenging`.** Hai khung gần như chỉ có trời và mây. Mây chuyển sắc mềm nên FAST (ngưỡng 20) tìm được rất ít góc, và BRIEF trên vùng mịn kém phân biệt. Ở 720p không còn đủ 4 điểm khớp tin cậy (V0 báo thiếu match, các bản GPU báo RANSAC không đủ 4 inlier), nên mọi version dừng trước warping (bảng failure). Ở 1080p và 4K, ảnh phóng lớn cho thêm vài match, nhưng các inlier dồn cả vào cột tàu sát mép dưới. Vì vậy H khớp tốt các điểm đó nhưng **sai hình học**: hai khung được cắt từ cùng một panorama nên H đúng chỉ là tịnh tiến ngang, còn H ước lượng có thành phần shear/scale. Dấu hiệu nhìn thấy là viền ảnh B bị nghiêng; vùng trời mịn che đi sai lệch. Số inlier/match của từng mức nằm trong metrics. Cách khắc phục: đòi inlier phân bố đều (ví dụ theo lưới), ngưỡng FAST thích nghi theo độ tương phản, descriptor dựa trên gradient hoặc tăng overlap. Cell cũng chạy đối chứng hai ảnh một màu để xác nhận cơ chế từ chối.
""")
code("gallery", '# @title Các cặp ảnh và kết quả\nreport.run("gallery", report.gallery)')
md("""
## 9. Kết luận và những điểm còn hạn chế

**Bài học.** (1) Mỗi tối ưu chỉ đáng giá theo tỷ trọng của stage nó nhắm tới: V3 tăng tốc phần chấm inlier nhưng P5 vốn nhỏ, nên E2E gần như không đổi; V4 và V5 nhắm đúng hai kernel lớn nhất trong trace nên E2E giảm rõ. (2) Trên GPU phổ thông, FP64 là cái bẫy: chỉ đổi sang FP32 hoặc số nguyên chính xác đã cho lợi lớn hơn mọi thay đổi mapping thread. (3) Kiểm tra chặt với V0 (hash, keypoint, matches, H, MAE) giúp tối ưu mạnh tay mà vẫn chứng minh được tính đúng.

**Hạn chế.** Hai cảnh tự chụp được cắt từ panorama điện thoại nên gần như tịnh tiến, không có parallax/lệch sáng thực tế; site 3 dùng CMU. Ảnh gốc nhỏ hơn 4K nên mức lớn là ảnh phóng. Sau V5, phần lớn E2E không còn nằm trong kernel mà ở cấp phát `cudaMalloc`/`cudaFree` (kể cả bộ nhớ tạm của Thrust), sort và transfer pageable; V6 chỉ gom cấp phát trong một lần ghép, panorama vẫn cấp phát riêng. Feather không xử lý ghosting do vật chuyển động.

**Hướng tiếp theo.** Giữ workspace qua nhiều lần ghép (chuỗi ảnh/video), pinned memory cho output, CUDA streams xử lý hai ảnh song song ở P1–P3, shared-memory tiling cho blur/FAST, và DLT/Jacobi theo warp. Về chất lượng: multi-band blending, bù phơi sáng và chiếu trụ cho panorama rộng.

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
- [OpenPano CMU, release 0.1](https://github.com/ppwwyyxx/OpenPano/releases/tag/0.1): cặp `cmu1_standard` (site 3).
- [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/): trace kernel/API dùng làm bằng chứng bottleneck.
- [Repo nền tảng nhóm](https://github.com/TruongQuangPhat/cuda-image-stitching): baseline CPU và notebook Midterm. Bản Final hiện tại có thể chưa được push lên remote; source Final đi kèm trong `Group09_Final_Source.zip`.

**Khai báo AI.** Nhóm sử dụng OpenAI Codex và Anthropic Claude (Claude Code) để hỗ trợ đọc yêu cầu, phát triển mã C++/CUDA (gồm V4–V6) và helper, cắt ảnh dataset, thiết kế phép kiểm tra, debugging, soạn notebook và slide LaTeX. Nhóm cần kiểm chứng kết quả, chỉnh sửa theo hiểu biết của mình và giải thích được code trong bảo vệ. Không có số đo GPU hoặc ảnh panorama giả được điền trước trong notebook này; mọi bảng/ảnh được tạo khi chạy.
""")
code("export", '# @title Kiểm tra và lưu báo cáo\nreport.run("export", report.finish)')

notebook = {"cells": cells, "metadata": {"colab": {"name": "Group09_Final.ipynb", "provenance": []},
             "accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
             "language_info": {"name": "python", "version": "3"}}, "nbformat": 4, "nbformat_minor": 5}
for i, cell in enumerate(cells):
    cell.setdefault("id", f"markdown_{i}")
if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "Group09_Final.ipynb"
    if "--archive-only" not in sys.argv:
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(support.package_sources(path, template=notebook))
