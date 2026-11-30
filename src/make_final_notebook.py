"""Generate the Final report notebook (Group09_Final.ipynb) in the Midterm's Vietnamese Markdown style.

Every number in the report comes from a code cell; Markdown only states methods and expectations.
"""
import json
from pathlib import Path
from final_support import VERSIONS

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)})


def code(cell_id, text):
    cells.append({"cell_type": "code", "id": cell_id, "metadata": {"cellView": "form"},
                  "execution_count": None, "outputs": [], "source": text.strip().splitlines(keepends=True)})


def run_cell(cell_id, title, call):
    code(cell_id, f'# @title {title}\nreport.run("{cell_id}", lambda: {call})')


md("""
# Ghép ảnh panorama
**Nhóm 09 — Lập trình song song — Báo cáo cuối kỳ**

Nhóm xây dựng pipeline ghép hai ảnh có vùng chồng lấp bằng C++17/CUDA. V0 chạy một luồng CPU; V1 đưa mọi stage lên GPU. V2–V7 là sáu bản tối ưu, mỗi bản một ý chính, giữ mọi tối ưu của bản trước và xuất phát từ bottleneck đo được của bản trước: gom corner trước sort (V2), Harris bằng tổng số nguyên chính xác (V3), render FP32 (V4), gom cấp phát bộ nhớ thiết bị (V5), descriptor một warp mỗi keypoint (V6) và P5 hợp tác theo warp/block (V7). Mọi phiên bản dùng cùng phương pháp, tham số và ảnh đầu vào; mọi con số trong báo cáo do code cell sinh ra.

## 1. Thành viên và cách chạy

| Thành viên | Stage phụ trách | V0 | V1 | V2 | V3 | V4 | V5 | V6 | V7 |
|---|---|---|---|---|---|---|---|---|---|
| 23120318 — TRƯƠNG QUANG PHÁT | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> |
| 23120329 — CHÂU HUỲNH PHÚC | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> |
| 23120334 — HUỲNH TẤN PHƯỚC | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> | <!-- ĐIỀN --> |

Mọi thành viên hiểu toàn pipeline, kể cả code ngoài phần mình phụ trách.

Trên Colab, chọn runtime **GPU** rồi **Runtime → Run all**. Cell Thiết lập clone source tại commit ghim trong biến `SOURCE_REF`, cài thư viện và build bằng nvcc. Cell dữ liệu tải `Group09_Dataset.zip` từ [GitHub Release `final`](https://github.com/TruongQuangPhat/cuda-image-stitching/releases/tag/final) và kiểm SHA-256; muốn dùng dataset khác thì upload ZIP cùng tên vào **Files** trước khi chạy. Ô cuối lưu notebook có outputs, PDF/HTML và ZIP kết quả.

**Video thuyết trình:** <!-- ĐIỀN -->
""")
code("setup", """# @title Thiết lập: clone source đã ghim, cài thư viện, build
SOURCE_REPO = "https://github.com/TruongQuangPhat/cuda-image-stitching"
SOURCE_REF = "feature/v6"  # commit hoặc tag của bản nộp
import subprocess
import sys
from pathlib import Path

root = Path.cwd().resolve()
if not (root / "src/final_setup.py").is_file():
    root = Path("/content/cuda-image-stitching")
    if not (root / ".git").is_dir():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", SOURCE_REPO, str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "fetch", "--tags", "origin"], check=True)
    remote = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "--quiet", f"origin/{SOURCE_REF}"],
                            capture_output=True, text=True)
    target = f"origin/{SOURCE_REF}" if remote.returncode == 0 else SOURCE_REF
    subprocess.run(["git", "-C", str(root), "checkout", "--force", "--detach", target], check=True)
sys.path.insert(0, str(root / "src"))
for name in ("final_setup", "final_support"):
    sys.modules.pop(name, None)  # Run all on a reused runtime must load the code just checked out
from final_setup import start
report = start(root, SOURCE_REF)
report.run("setup", report.setup)
""")

md("""
## 2. Bài toán và dữ liệu

Hai ảnh RGB A và B chụp cùng cảnh có vùng chung. Pipeline tìm điểm đặc trưng, ghép các descriptor, ước lượng homography B→A rồi biến đổi và trộn ảnh trên canvas chung. Homography phù hợp khi cảnh gần phẳng hoặc máy ảnh xoay quanh cùng vị trí; dịch chuyển ngang gây parallax.

| Stage | Công việc | Đầu ra |
|---|---|---|
| P1 | RGB→gray, binomial blur 5×5 | Ảnh xám giảm nhiễu |
| P2 | Tháp ảnh, FAST-9, NMS, Harris, quota/top-K | Keypoints hai ảnh |
| P3 | Intensity-centroid, rotated BRIEF | Descriptor 256 bit |
| P4 | Hamming 2-NN, ratio test, kiểm tra tương hỗ | Các cặp khớp |
| P5 | Normalized DLT, RANSAC và refinement | H B→A, inliers |
| P6 | Canvas, inverse bilinear warp, feather | Panorama RGB |

**Dữ liệu.** Bốn cặp ảnh nhóm tự chụp bằng điện thoại:

| Cặp | Site | Loại | Nội dung |
|---|---|---|---|
| `school_standard` | Giảng đường | Chuẩn | Hai ảnh chụp thường từ hai vị trí gần nhau; B chụp xa hơn nên H có phối cảnh rõ |
| `building_standard` | Toà nhà | Chuẩn | A, B cắt từ hai lần quét panorama khác nhau; mặt tiền phủ cây, đài phun, người đi lại |
| `river_standard` | Bờ sông | Chuẩn | A, B cắt từ hai lần quét panorama khác nhau; tàu, cầu dây văng, cây |
| `facade_challenging` | Giảng đường | Khó | Đứng yên, xoay máy; mặt tiền gồm các ô cột/ban công gần như giống hệt nhau |

`src/make_crops.py` cắt các cặp 16:9 từ ảnh gốc (`dataset/raw/originals/`) và ghi toạ độ vào `dataset/CROPS.txt`; với hai site panorama, khung B được đặt bằng homography giữa hai lần quét. Ảnh panorama điện thoại đã được chiếu trụ nên quan hệ A–B ở hai site này gần tịnh tiến; cặp giảng đường có phối cảnh và parallax thật. Mỗi cặp được cắt giữa và đưa về 1280×720, 1920×1080 và 3840×2160 từ cùng khung; mức nào lớn hơn ảnh gốc thì được phóng LANCZOS và cell dưới đánh dấu bằng cột `upscaled`. Dataset được tải từ GitHub Release `final` và kiểm SHA-256; ZIP `Group09_Dataset.zip` do người chạy upload được ưu tiên.
""")
run_cell("dataset", "Chuẩn bị dữ liệu", "report.prepare_dataset()")
md("""
## 3. Phương pháp và tham số

| Phần | Lựa chọn | Tham số chung V0–V7 |
|---|---|---|
| Gray/blur | BT.601 fixed point; binomial 5×5 | Luma 77/150/29, border clamp, làm tròn sau tổng trọng số |
| Detection | FAST-9, NMS 3×3, Harris 7×7 | FAST 20; Harris k=0,04; border 31 px |
| Pyramid/keypoints | 8 octave, quota theo tỷ lệ | Scale 1,2; tối đa 2.000 điểm/ảnh; đổi tọa độ theo tâm pixel và kích thước đã làm tròn mỗi trục |
| Description | Intensity-centroid, steered BRIEF | Patch 31; pattern cố định của nhóm, 256 bit |
| Matching | Brute-force Hamming, 2-NN | Ratio 0,8 và kiểm tra nearest neighbor tương hỗ; tie chọn chỉ số nhỏ nhất |
| Homography | Hartley normalized DLT, Jacobi, RANSAC | 2.000 hypotheses, seed 0xC5C14120, xorshift độc lập theo hypothesis |
| Inlier/refinement | Sai số chiếu B→A; fit lại inliers | Ngưỡng 3 px × input_width/800; refinement phải đạt tiêu chí inliers/sai số và canvas hợp lệ |
| Warping/blending | Inverse mapping, bilinear, feather giải tích | Weight theo khoảng cách nhỏ nhất tới bốn biên ảnh nguồn; canvas tối đa min(64 Mi pixel, 8 × diện tích ảnh đầu vào lớn hơn) |

ORB-style với descriptor nhị phân giảm chi phí matching và phù hợp `__popc`. DLT chuẩn hóa giảm vấn đề tỷ lệ tọa độ; Jacobi dùng FP64. Sampling RANSAC dùng cùng công thức ở CPU/GPU, nên mọi phiên bản sinh cùng tập hypothesis mà không phụ thuộc lịch chạy thread. DLT được viết thành ba bước dùng chung CPU/GPU (chuẩn hoá, cộng AᵀA, giải Jacobi) trong `geometry.h`.

So với Midterm, V0 Final thêm blur preprocessing, dùng sampling theo hypothesis và feather giải tích thay cho distance-map chamfer. Các thay đổi này áp dụng cho mọi phiên bản Final; số đo V0 Midterm không dùng làm mẫu số speedup. Pattern BRIEF không tương thích từng bit với OpenCV ORB.

### Kiểm tra tính đúng

Mỗi bản GPU được so với V0 trên cùng input, cùng binary và cùng phiên đo. Hash grayscale và từng octave, tọa độ/octave keypoint, chỉ số cặp khớp và các count phải bằng nhau. Chênh response tối đa 10⁻⁷, góc 10⁻⁵ rad, descriptor khác tối đa 0,1% số bit, projection CPU–GPU tối đa 1 px, kích thước canvas bằng nhau và MAE RGB tối đa 1 mức trong [0,255]. Với ảnh synthetic có H chuẩn, cả CPU và GPU phải đạt sai số holdout dưới 6 px. V5 chỉ đổi nơi lấy bộ nhớ và V6 chỉ đổi cách chia việc của describe, nên mỗi bản phải giống hệt bản trước từng byte (pixel panorama, H, counts và toàn bộ trace). Cột `model_equal` (hypothesis RANSAC được chọn trùng V0) là cột thông tin: trên ảnh tổng hợp lý tưởng, khác biệt dấu phẩy động CPU/GPU đổi hypothesis được chọn, kể cả ở V1 dùng `selectModel` tuần tự như V0, trong khi panorama vẫn giống V0.
""")
run_cell("correctness", "Kiểm tra hình học và CPU–GPU", "report.correctness()")
md("""
## 4. V0 — Tuần tự

`src/pipeline.cpp::sequential()` gọi các module C++ của nhóm và các primitive trong `geometry.h`. Hai ảnh được xử lý lần lượt trên một luồng CPU. P2 bao gồm xây pyramid; P3 bao gồm blur cho descriptor; P5 kiểm tra canvas khi chọn refinement; P6 thực hiện warping và blending.

Mỗi cấu hình có một warm-up và nhiều lượt đo trong cùng tiến trình (số lượt in ở cell Thiết lập). CPU dùng `std::chrono::high_resolution_clock`; GPU dùng CUDA events cho từng stage và transfer. E2E bắt đầu với RGB đã decode sẵn và kết thúc khi toàn bộ panorama đã nằm trong bộ nhớ host; gồm cấp phát workspace của lượt đó, loại disk load/save và diagnostic trace. Từ V5, panorama về thẳng buffer pinned của workspace; bản sao sang cấu trúc kết quả để ghi file nằm sau mốc E2E, giống việc ghi đĩa vốn bị loại ở mọi bản. Workspace teardown sau khi output đã sẵn sàng không tính vào E2E. Mỗi cấu hình còn ghi `cold_e2e_ms`, E2E của lần warm-up, để so lần gọi đầu với các lượt đo. `kernel_ms` là tổng khoảng device events của các stage, gồm cả dispatch/Thrust gaps; `overhead_ms = e2e_ms − kernel_ms − h2d_ms − d2h_ms` là phần E2E nằm ngoài mọi stage và transfer, tách thành `device_alloc_ms` (mọi `cudaMalloc` của lượt), `host_output_ms` (chuẩn bị buffer panorama phía host) và phần còn lại. Trace Nsight cho duration thuần của từng kernel và CUDA API.

Mỗi dòng kết quả ghi tên GPU; V0 chạy trên cùng host/session với các bản GPU. Notebook giữ raw từng lượt, mean, minimum và standard deviation.
""")
run_cell("impl_v0", "Mã chính V0", "report.implementation(0)")
run_cell("v0", "Đo V0", "report.measure(0)")
md("""
## 5. V1 — CUDA cơ bản

Tất cả stage thuật toán chạy GPU. CPU điều phối allocation/launch và file I/O, nhận metadata để chọn kích thước output; không chạy detection hay homography thay GPU.

| Stage | Thread/block mapping cơ bản |
|---|---|
| P1 | Một thread/pixel cho grayscale và blur, 256 threads/block |
| P2 | FAST/Harris/NMS theo pixel, 256 threads/block; Thrust sort trên device; quota và chọn feature trên device |
| P3 | Một thread/keypoint mỗi octave, 128 threads/block |
| P4 | Mỗi hướng dùng một thread/descriptor để duyệt ảnh còn lại với `__popc`, 128 threads/block; một thread gom matches tương hỗ |
| P5 | Một thread/hypothesis tính DLT và chấm inliers, 32 threads/block; một thread chọn và refine best model |
| P6 | Một thread/output pixel, inverse warp và feather, 256 threads/block |

Ba kernel chạy `<<<1,1>>>`: `countFeatures` đếm keypoint hợp lệ, `gather` gom các cặp khớp tương hỗ, `selectModel` chọn hypothesis tốt nhất rồi refine. Đây là các bước gom sổ sách tuần tự; chúng ở lại GPU để dữ liệu trung gian không phải truyền về host giữa các stage. V7 song song hoá `selectModel` khi trace cho thấy nó nổi lên trong P5. Quota là tham số cấu hình, tính trên host; lọc và xếp hạng keypoint theo dữ liệu thực hiện trên GPU. Sort dùng Thrust của CUDA Toolkit.
""")
run_cell("impl_v1", "Mã chính V1", "report.implementation(1)")
run_cell("v1", "Đo, kiểm chứng và profile V1", "report.measure(1)")

md("""
## 6. Các phiên bản tối ưu

Mỗi mục gồm năm phần: **Bottleneck** (timing theo stage và trace Nsight của bản trước, kèm câu xếp hạng do code sinh và cảnh báo khi thứ hạng khác giả định), **Ý tưởng**, **Cài đặt** (đoạn code chính), **Kết quả** (đo, kiểm chứng với V0 và profile bản này) và **Phân tích** (speedup stage mục tiêu, speedup E2E so V0 và bản trước, đối chiếu Amdahl).
""")

SECTIONS = {
    2: ("""
**Bottleneck.** V1 sort toàn bộ chỉ số pixel của mỗi octave bằng Thrust merge sort, kể cả các pixel không qua FAST/NMS. Cell dưới in thời gian từng stage của V1, top kernel Nsight của V1 với mọi kernel sort gộp thành một nhóm, và câu xếp hạng nhóm sort tính từ trace.
""", """
**Ý tưởng.** Chỉ sort các pixel còn là corner sau FAST và NMS. Số corner nhỏ hơn số pixel nhiều lần, nên khối lượng sort giảm tương ứng trong khi thứ tự kết quả giữ nguyên.
""", """
**Cài đặt.** `compactCorners()` dùng atomic counter để gom chỉ số pixel có response hợp lệ, rồi chỉ sort đoạn đó. Comparator tie-break bằng chỉ số pixel, nên thứ tự atomic không đổi kết quả. Một scalar count về host để chọn độ dài sort; keypoint và phép lọc/xếp hạng vẫn ở GPU.
"""),
    3: ("""
**Bottleneck.** Sau V2, `harrisNms` cộng 49 số hạng FP64 cho mỗi corner sau NMS. GPU phổ thông chạy FP64 chậm hơn FP32 nhiều lần, và corner phân tán khiến hầu hết warp có lane chạy vòng FP64 trong khi các lane khác chờ. Cell dưới in timing của V2, top kernel Nsight của V2 và thứ hạng của `harrisNms`.
""", """
**Ý tưởng.** Gradient là hiệu hai byte và trọng số binomial là số nguyên, nên Σw·g² nằm gọn trong `int32` và được tính chính xác tuyệt đối. Cộng bằng số nguyên rồi chia một lần cho hằng số chuẩn hoá cho đúng giá trị toán học mà V0 tính bằng FP64.
""", """
**Cài đặt.** Nhánh `integer_sums` của `harrisNms()` cộng `sxx`, `syy`, `sxy` bằng `int` rồi chia cho 4096·510², sau đó tính response như cũ. Response sau khi ép `float` trùng V0 nên keypoint, descriptor và matches không đổi.
"""),
    4: ("""
**Bottleneck.** `renderPixel()` dùng FP64 cho phép chiếu, bilinear và feather ở mọi pixel canvas, nên P6 tăng theo diện tích canvas. Cell dưới in timing của V3, top kernel Nsight của V3 và thứ hạng của `render`.
""", """
**Ý tưởng.** Tọa độ canvas và trọng số feather không cần độ chính xác FP64: sai số FP32 nhỏ hơn nhiều so với một mức xám. Render bằng FP32 giữ nguyên thuật toán và chỉ đổi kiểu số.
""", """
**Cài đặt.** `renderFp32()` và `sampleF()` giữ inverse warp, bilinear, làm tròn màu và feather theo khoảng cách tới biên, tính bằng `float`. Chỉ vài pixel ở ngưỡng làm tròn lệch một mức, được kiểm bằng MAE so với V0.
"""),
    5: ("""
**Bottleneck.** Sau khi các kernel lớn đã nhỏ, đường cấp phát và output phía host nổi lên: mỗi lần gọi `cudaPipeline()` tạo từng `Buffer` bằng một `cudaMalloc` riêng, cấp phát và khởi tạo 0 một vector panorama mới phía host, rồi chép panorama về vùng nhớ pageable đó. Cell dưới in bảng tách E2E của V4 (stage, h2d, d2h, `device_alloc_ms`, `host_output_ms`, phần còn lại), top kernel và `cuda_api_sum` của V4 (số lần gọi `cudaMalloc`/`cudaFree` mỗi lượt), và thứ hạng của tổng `device_alloc + host_output + d2h` so với từng kernel, h2d và từng stage.
""", """
**Ý tưởng.** Cấp phát một lần, tái dùng ở mọi lần gọi sau: workspace bền giữ arena thiết bị, vùng tạm Thrust, buffer panorama trên thiết bị và buffer output phía host bằng bộ nhớ pinned. Các lượt sau không gọi `cudaMalloc`, `cudaMallocHost` hay `cudaFree` nào, không khởi tạo lại vector output, và D2H chép thẳng vào bộ nhớ pinned. Không đổi kernel hay phép tính nào, nên output giống hệt V4 từng byte.
""", """
**Cài đặt.** `Workspace` được tạo lười ở lần gọi đầu (warm-up). `arena()` giữ một `Arena` gồm vùng tạm Thrust ở đầu và các buffer kích thước biết trước carve lại bằng bump pointer ở mỗi lần gọi; `panorama()` và `host()` giữ buffer thiết bị và buffer `cudaMallocHost` theo dung lượng lớn nhất đã gặp. Kích thước bằng hoặc nhỏ hơn thì dùng lại; lớn hơn thì cấp phát lại đúng một lần và metrics ghi số lần cấp phát. E2E kết thúc khi panorama đã nằm trong buffer pinned, cùng mốc với V1–V4; bản sao sang `PipelineResult` để ghi file nằm sau mốc E2E. `releaseCudaWorkspace()` giải phóng workspace sau toàn bộ lượt đo, khi CUDA context còn sống. Ảnh đầu vào vẫn H2D từ bộ nhớ pageable như V4.
"""),
    6: ("""
**Bottleneck.** `describe` dùng một thread cho mỗi keypoint: thread đó cộng moment trên patch tròn bán kính 15 (khoảng 700 pixel) rồi làm 256 phép so sánh BRIEF, mỗi phép bốn `lroundf` và hai lần đọc ảnh. Số keypoint bị chặn bởi quota nên P3 gần như không giảm theo độ phân giải, và với chỉ vài nghìn thread GPU bị lấp rất thưa. Cell dưới in timing của V5, top kernel Nsight của V5 ở 720p và 4K, và thứ hạng của `describe`.
""", """
**Ý tưởng.** Một warp cho mỗi keypoint: 32 lane chia nhau các cột của patch khi tính moment và chia nhau 256 phép so sánh, nên số thread tăng 32 lần và mỗi thread làm ít việc hơn 32 lần. Moment là số nguyên nên tổng theo warp chính xác tuyệt đối; góc và từng bit giống hệt V5.
""", """
**Cài đặt.** Trong `describeWarp()`, lane l xử lý cột dx = l − 15 của mọi hàng trong patch và cộng moment bằng `long long`; `__shfl_down_sync` gộp hai moment, lane 0 tính `atan2f` rồi phát góc cho cả warp bằng `__shfl_sync`. Với từ w = 0..7, lane l tính phép so sánh thứ 32·w + l theo đúng công thức xoay của `describe` và `__ballot_sync` gom 32 kết quả thành từ w, nên bit l của từ w là phép thứ 32·w + l như bản tuần tự. Lane 0 ghi góc và descriptor. Blur làm mượt cho descriptor (một phần của P3) giữ nguyên.
"""),
    7: ("""
**Bottleneck.** Trong P5, `selectModel<<<1,1>>>` dùng một thread để duyệt mọi hypothesis, gom inliers, cộng ma trận AᵀA trên các inlier, giải Jacobi 9×9 bằng FP64 và chấm lại model đã refine; trong lúc đó phần còn lại của GPU đứng yên. Kernel này không phụ thuộc độ phân giải nên nổi lên ở ảnh nhỏ. Cell dưới in timing của V6, top kernel Nsight của V6 ở 720p và 4K, và thứ hạng của `selectModel` trong toàn bộ kernel và trong P5.
""", """
**Ý tưởng.** P5 chạy hợp tác theo warp và block thay vì một thread cho mỗi việc: một warp chấm inlier cho mỗi hypothesis, một block chọn model tốt nhất và refine. Mọi tổng dùng reduction theo thứ tự cố định, nên kết quả tất định giữa các lần chạy; hypothesis được chọn và số inlier trùng V0.
""", """
**Cài đặt.** `hypotheses()` chỉ fit H; `scoreWarps()` cho các lane duyệt correspondence theo bước 32 rồi gộp count và tổng sai số bằng `__shfl_down_sync`. `selectRefineBlock<<<1,256>>>` thực hiện các bước của `finalizeRefinement()`: (1) argmax trên mọi hypothesis bằng block reduction với đúng comparator `better()`, tie-break theo iteration nhỏ hơn; (2) thu inliers giữ thứ tự chỉ số tăng dần bằng `__ballot_sync` và prefix theo warp; (3) thống kê chuẩn hoá và AᵀA cộng theo từng thread rồi gộp bằng cây cố định; (4) Jacobi, kiểm tra residual và khử chuẩn hoá trên thread 0; (5) chấm lại model đã refine bằng reduction; (6) áp dụng quy tắc nhận refinement và kiểm tra canvas. Các bước chuẩn hoá, cộng và giải dùng chung hàm với V0 trong `geometry.h`.
"""),
}
ANALYSIS = {
    2: "Tác động của compaction", 3: "Tác động của Harris số nguyên", 4: "Tác động của render FP32",
    5: "Tác động của gom cấp phát", 6: "Tác động của descriptor theo warp", 7: "Tác động của P5 hợp tác",
}
for k, (bottleneck, idea, install) in SECTIONS.items():
    md(f"### 6.{k - 1}. {VERSIONS[k]}\n" + bottleneck)
    run_cell(f"bottleneck_v{k}", f"Bằng chứng trước V{k} (từ V{k - 1})", f"report.bottleneck({k})")
    md(idea)
    md(install)
    run_cell(f"impl_v{k}", f"Mã chính V{k}", f"report.implementation({k})")
    md(f"**Kết quả.** Cell dưới đo V{k} trên mọi cặp và mức, so từng output với V0"
       + (f" và với V{k - 1} từng byte" if k in (5, 6) else "") + f", rồi chạy Nsight cho V{k} để mục sau dùng làm bằng chứng."
       + (" Bảng tổng hợp có cả E2E của lượt đo (warm) và `cold_e2e_ms` của warm-up." if k == 5 else ""))
    run_cell(f"v{k}", f"Đo, kiểm chứng và profile V{k}", f"report.measure({k})")
    md(f"**Phân tích.** Câu kết luận dưới đây sinh từ số đo: speedup của stage mục tiêu, speedup E2E so V{k - 1} và V0 theo từng độ phân giải, và mức tăng tối đa theo Amdahl tính từ tỷ trọng đã đo.")
    run_cell(f"analysis_v{k}", ANALYSIS[k], f"report.optimization_analysis({k})")
    if k == 5:
        md("Cell dưới so V4 với V5 theo E2E warm (lượt đo) và cold (warm-up) ở từng mức, tách phần tiết kiệm đến từ `host_output_ms`, `d2h_ms` và `device_alloc_ms`, và in số lần `cudaMalloc`/`cudaMallocHost` mỗi lượt theo Nsight. Trace Nsight gồm cả warm-up, nên lần cấp phát duy nhất của V5 xuất hiện ở đó; các lượt đo không cấp phát.")
        run_cell("allocation_v5", "Workspace bền: warm, cold và phần tiết kiệm", "report.allocation_analysis()")

md("""
## 7. So sánh cuối cùng

Bảng ghi từng cặp/mức, speedup E2E so V0 và so bản trước. Chart tổng hợp dùng cùng tập cấu hình thành công ở cả V0–V7 và lấy tỷ số của thời gian trung bình; ô thiếu được giữ là thiếu. Breakdown của bản có E2E thấp nhất tách stage, transfer và overhead. Thời gian từng lượt nằm trong `output/final/timings_v*.csv`.
""")
run_cell("results", "Bảng speedup, charts và breakdown", "report.results()")
md("""
**Nhiễu đo.** Cell dưới liệt kê mọi cấu hình mà bản sau chậm hơn bản trước theo E2E mean, chỉ ra thành phần đổi nhiều nhất và so sánh mean với min. Khi min của bản sau vẫn thấp hơn, chênh lệch mean đến từ dao động giữa các lượt chứ không phải từ tối ưu.
""")
run_cell("noise", "Các trường hợp bản sau chậm hơn", "report.noise()")

md("""
## 8. Ảnh trước và sau khi ghép

Gallery dùng ảnh đầu vào 1080p, panorama V0 và panorama của bản tối ưu cuối; hai panorama trùng nhau bằng mắt. Inlier/reprojection đo độ phù hợp của H với điểm khớp, chưa chứng minh toàn bộ ảnh ghép đẹp, nên nhóm đọc thêm cạnh công trình, bóng đôi và độ sáng vùng nối. Cell cũng chạy đối chứng hai ảnh một màu để xác nhận cơ chế từ chối.
""")
run_cell("gallery", "Các cặp ảnh và kết quả", "report.gallery()")
md("""
**Failure case.** Cell dưới in keypoints, matches, inliers, reprojection và độ phân tán không gian của inliers (bounding box và số ô có inlier trong lưới 4×4 trên ảnh A) cho mọi cặp và mức. Inlier dồn vào một vùng nhỏ cho H khớp tốt các điểm đó nhưng sai hình học ở phần còn lại của ảnh.
""")
run_cell("failure", "Thống kê inlier và độ phân tán", "report.inlier_spread()")
md("""
<!-- ĐIỀN SAU RUN: phân tích failure case theo ảnh thật và bảng phân tán inlier -->
""")

md("""
## 9. Kết luận và những điểm còn hạn chế

**Bài học.**
1. Thứ tự tối ưu theo profiling: mỗi bản nhắm thành phần đứng đầu trong trace của bản trước, và cell xếp hạng ở mỗi mục kiểm tra lại giả định này trên dữ liệu thật.
2. FP64 là cái bẫy trên GPU phổ thông: Harris bằng tổng số nguyên chính xác và render FP32 cho lợi lớn hơn mọi thay đổi mapping thread mà không đổi kết quả.
3. Kernel lấp GPU thưa: `describe` và `selectModel<<<1,1>>>` có số thread cố định, không tăng theo độ phân giải, nên chúng nổi lên ở ảnh nhỏ khi các kernel theo pixel đã nhanh; chia việc theo warp/block giải quyết điều này mà không đổi kết quả.
4. Cấp phát và output: khi kernel đã nhanh, việc cấp phát và khởi tạo output phía host trong mỗi lần gọi chiếm phần lớn E2E; workspace bền với buffer pinned loại phần này khỏi mọi lần gọi sau lần đầu.

Số liệu cho các bài học trên:
""")
run_cell("lessons", "Số liệu kết luận", "report.lessons()")
md("""
**Hạn chế.** Homography chỉ đúng khi cảnh gần phẳng hoặc máy xoay quanh tâm quang học; parallax từ dịch chuyển máy hoặc vật ở nhiều độ sâu gây bóng đôi. Hai site panorama gần tịnh tiến nên dễ hơn hai lần chụp riêng; ảnh gốc nhỏ hơn 4K nên mức 4K là ảnh phóng. Feather không xử lý vật chuyển động giữa hai lần chụp.

**Hướng tiếp theo.** Cell dưới lấy số đo của bản có E2E thấp nhất ở 4K. Ảnh đầu vào vẫn H2D từ bộ nhớ pageable, nên pinned staging cho input nhắm phần transfer còn lại; blur là kernel lớn ở 4K và có mặt ở P1, P2, P3, nên shared-memory tiling cho blur nhắm phần kernel; P1–P3 của hai ảnh độc lập nhau, nên hai CUDA stream chồng được chúng lên nhau.

""")
run_cell("next_steps", "Số liệu cho hướng tiếp theo", "report.next_steps()")
md("""
## 10. Tài liệu tham khảo và công cụ AI

- Rublee et al. (2011), *ORB: An efficient alternative to SIFT*. FAST/Harris, orientation và rBRIEF trong `orb.cpp`, CUDA counterpart trong `cuda_stitching.cu`.
- Rosten & Drummond (2006), *Machine learning for high-speed corner detection*. FAST-9.
- Lowe (2004), *Distinctive Image Features from Scale-Invariant Keypoints*. Ratio test trong matching.
- Hartley & Zisserman (2004), *Multiple View Geometry in Computer Vision*, Algorithm 4.2. Normalized DLT trong `geometry.h` và module Midterm.
- Fischler & Bolles (1981), *Random Sample Consensus*. RANSAC và đánh giá inliers.
- Golub & Van Loan (2013), *Matrix Computations*, Jacobi eigensolver; dựa trên phần cài đặt của nhóm trong `homography.cpp`.
- Szeliski (2022), *Computer Vision: Algorithms and Applications*, 2nd edition. Warping và blending.
- [NVIDIA CUDA Programming Guide — asynchronous execution/events](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html): đo stage/transfer bằng events.
- [NVIDIA CCCL/Thrust](https://nvidia.github.io/cccl/): sort/sequence trên GPU và custom allocator cho bộ nhớ tạm.
- [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/): trace kernel/API dùng làm bằng chứng bottleneck.
- [Repo của nhóm](https://github.com/TruongQuangPhat/cuda-image-stitching): source C++/CUDA, notebook giữa kỳ và notebook này; cell Thiết lập clone đúng commit ghim.

**Khai báo AI.** Nhóm đã dùng OpenAI Codex và Anthropic Claude (Claude Code) để hỗ trợ đọc yêu cầu đề bài, phát triển mã C++/CUDA (V2–V7) và helper Python, thiết kế các phép kiểm tra tính đúng, debugging, soạn notebook và slide LaTeX. Nhóm đã kiểm chứng kết quả và giải thích được toàn bộ code. Không có số đo hoặc ảnh panorama nào được điền tay; mọi bảng, câu có số và ảnh được tạo khi chạy.
""")
run_cell("export", "Kiểm tra và lưu báo cáo", "report.finish()")

notebook = {"cells": cells, "metadata": {"colab": {"name": "Group09_Final.ipynb", "provenance": []},
             "accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
             "language_info": {"name": "python", "version": "3"}}, "nbformat": 4, "nbformat_minor": 5}
for i, cell in enumerate(cells):
    cell.setdefault("id", f"markdown_{i}")
if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "Group09_Final.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path)
