"""Generate the Final report notebook (Group09_Final.ipynb).

Markdown states the method; every measured number, every dataset table and every conclusion with a number is printed
by a code cell at run time.
"""
import json
from pathlib import Path
from final_support import TARGETS, VERSIONS

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)})


def code(cell_id, text):
    cells.append({"cell_type": "code", "id": cell_id, "metadata": {"cellView": "form"},
                  "execution_count": None, "outputs": [], "source": text.strip().splitlines(keepends=True)})


def remark(name):
    """Ô trống cho nhận xét viết tay sau khi chạy."""
    md(f"<!-- NHẬN XÉT: {name} -->")


def run_cell(cell_id, title, call):
    code(cell_id, f'# @title {title}\nreport.run("{cell_id}", lambda: {call})')


md(f"""
# Ghép ảnh panorama trên GPU
**Nhóm 09 — CSC14120 Lập trình song song — Báo cáo cuối kỳ**

Pipeline ghép hai ảnh RGB có vùng chồng lấp thành một panorama, viết bằng C++17/CUDA. V0 chạy một luồng CPU; V1 đưa cả sáu stage lên GPU; V2–V7 là sáu bản tối ưu, mỗi bản một ý chính, giữ mọi tối ưu của bản trước và xuất phát từ bottleneck đo được của bản trước: gom corner trước sort (V2), Harris bằng tổng số nguyên chính xác (V3), render FP32 (V4), workspace bền với output pinned (V5), descriptor một warp mỗi keypoint (V6) và P5 hợp tác theo warp/block (V7).

## 1. Thông tin nhóm

| MSSV | Họ tên |
|---|---|
| 23120318 | Trương Quang Phát |
| 23120329 | Châu Huỳnh Phúc |
| 23120334 | Huỳnh Tấn Phước |

| Thành viên | Stage | Version | Việc khác |
|---|---|---|---|
| 23120318 — Trương Quang Phát | P1 Tiền xử lý, P2 Keypoint, P3 Descriptor | V0/V1 phần P1–P3; V6 descriptor một warp mỗi keypoint; V7 chọn và refine model song song (`selectRefineBlock`) | Tích hợp V6–V7 |
| 23120329 — Châu Huỳnh Phúc | P4 Matching, P5 RANSAC/homography | V0/V1 phần P4–P5; V2 gom corner trước sort; V3 Harris tổng số nguyên; V7 chấm inlier theo warp (`scoreWarps`) | Kiểm tra tính đúng (`check_final`) |
| 23120334 — Huỳnh Tấn Phước | P6 Warp+blend, tích hợp pipeline | V0/V1 phần P6; V4 render FP32; V5 workspace bền và output pinned | CLI và build, benchmark, notebook, slide |

**Video thuyết trình:** <!-- ĐIỀN: link YouTube (Unlisted) -->

**Chạy notebook.** Colab, runtime GPU, **Runtime → Run all**. Cell thiết lập clone mã nguồn tại `SOURCE_REF` (mặc định tag `final` của bản nộp; lần đo lại này dùng nhánh `remeasure/v0-v7`), in commit đang chạy, cài thư viện và build bằng nvcc. Cell Google Drive phía trên là tuỳ chọn: chạy nó thì kết quả đã đo được backup mỗi 5 phút và Run all sau khi mất runtime đo tiếp từ cấu hình còn thiếu (`docs/remeasure_colab.md`). Cell dữ liệu ở mục 2 tải `Group09_Dataset.zip` từ [GitHub Release `final`](https://github.com/TruongQuangPhat/cuda-image-stitching/releases/tag/final) và kiểm SHA-256; ZIP cùng tên upload vào **Files** được ưu tiên. Ô cuối lưu notebook có outputs, PDF/HTML và ZIP kết quả.
""")
code("drive", """# @title (Tuỳ chọn) Google Drive: khôi phục phiên trước và backup output/final/ mỗi 5 phút
# Không cần chạy tiếp sau khi mất runtime thì bỏ qua cell này. Cách chạy tiếp: docs/remeasure_colab.md.
DRIVE_BACKUP = "/content/drive/MyDrive/Group09_remeasure"
from google.colab import drive
drive.mount("/content/drive")
""")
code("setup", """# @title Thiết lập: clone source tại SOURCE_REF, cài thư viện, build
SOURCE_REPO = "https://github.com/TruongQuangPhat/cuda-image-stitching"
SOURCE_REF = "remeasure/v0-v7"  # mặc định "final" (tag của bản nộp); tên nhánh hoặc tag đều được
import subprocess
import sys
from pathlib import Path

root = Path.cwd().resolve()
if not (root / "src/final_setup.py").is_file():
    root = Path("/content/cuda-image-stitching")
    if not (root / ".git").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", SOURCE_REF, SOURCE_REPO, str(root)], check=True)
    else:
        # Runtime đã có repo: lấy lại SOURCE_REF (tag hoặc nhánh) đúng vị trí hiện tại trên remote.
        subprocess.run(["git", "-C", str(root), "fetch", "--depth", "1", "--force", "origin", SOURCE_REF], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "--force", "--detach", "FETCH_HEAD"], check=True)
commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("Source:", SOURCE_REF, "@", commit or "(không phải git checkout)")
sys.path.insert(0, str(root / "src"))
for name in ("final_setup", "final_support"):
    sys.modules.pop(name, None)  # Run all on a reused runtime loads the code just checked out
from final_setup import start
report = start(root, SOURCE_REF)
report.run("setup", lambda: report.setup(backup=globals().get("DRIVE_BACKUP")))
""")

md("""
## 2. Giới thiệu và tổng quan pipeline

Đầu vào là hai ảnh RGB A (trái) và B (phải) chụp cùng cảnh, có vùng chung. Pipeline tìm điểm đặc trưng, ghép descriptor, ước lượng homography B→A, rồi warp ảnh B vào hệ toạ độ của A và trộn hai ảnh trên canvas chung. Homography mô tả đúng quan hệ hai ảnh khi cảnh gần phẳng hoặc máy xoay quanh tâm quang học.

| Stage | Công việc | Đầu ra |
|---|---|---|
| P1 | RGB→gray, binomial blur 5×5 | Ảnh xám giảm nhiễu |
| P2 | Tháp ảnh, FAST-9, NMS, Harris, quota/top-K | Keypoints hai ảnh |
| P3 | Intensity-centroid, rotated BRIEF | Descriptor 256 bit |
| P4 | Hamming 2-NN, ratio test, kiểm tra tương hỗ | Các cặp khớp |
| P5 | Normalized DLT, RANSAC và refinement | H B→A, inliers |
| P6 | Canvas, inverse bilinear warp, feather | Panorama RGB |

**Dữ liệu.** Nhóm tự chụp bốn cặp ảnh; cặp `standard` là cảnh thông thường, cặp `challenging` thử giới hạn của phương pháp.

| Cặp | Địa điểm |
|---|---|
| `school_standard` | Tòa F, Trường ĐH Khoa học Tự nhiên – ĐHQG-HCM, cơ sở 2 |
| `building_standard` | VNG Campus |
| `river_standard` | Cầu Phú Mỹ nhìn từ VNG Campus |
| `night_challenging` | Ký túc xá ĐHQG-HCM khu B |

A và B của mỗi cặp lấy từ hai lần quét panorama khác nhau; riêng `school_standard` là hai ảnh chụp riêng. Mỗi ảnh được cắt khung 16:9 (`src/make_crops.py`, toạ độ trong `dataset/CROPS.txt`) rồi resize LANCZOS về 1280×720, 1920×1080 và 3840×2160 từ cùng khung. Ảnh panorama đã được điện thoại chiếu lên mặt trụ; quan hệ A–B của các cặp panorama vì vậy gần một phép tịnh tiến. Ảnh gốc của `night_challenging` có kích thước 3840×2160 và không phải phóng ở mức nào. Cell dưới in kích thước ảnh gốc từ `dataset/pairs.csv` và bảng mức phải phóng.
""")
run_cell("dataset", "Chuẩn bị dữ liệu", "report.prepare_dataset()")

md("""
## 3. Phương pháp và tham số

| Stage | Phương pháp | Lý do chất lượng | Lý do hiệu quả song song |
|---|---|---|---|
| P1 | Gray BT.601 fixed point; binomial blur 5×5 | Giảm nhiễu trước FAST và BRIEF | Mỗi pixel độc lập, một thread/pixel |
| P2 | Tháp 8 octave; FAST-9 (Rosten & Drummond, 2006); NMS 3×3; Harris 7×7 để xếp hạng (Rublee et al., 2011); quota theo octave | Bất biến tỷ lệ, giữ góc mạnh và phân bố đều theo octave | Kiểm tra theo pixel độc lập; xếp hạng bằng sort trên GPU |
| P3 | Hướng intensity centroid; steered BRIEF 256 bit (Rublee et al., 2011) | Bất biến xoay | Mỗi keypoint độc lập; so sánh nhị phân rẻ |
| P4 | Hamming 2-NN; ratio test (Lowe, 2004); kiểm tra tương hỗ | Loại match mơ hồ và match một chiều | Mỗi descriptor độc lập; khoảng cách bằng `__popc` |
| P5 | Normalized DLT (Hartley & Zisserman, 2004, Alg. 4.2); Jacobi (Golub & Van Loan, 2013); RANSAC (Fischler & Bolles, 1981) với sampling xorshift theo hypothesis; refinement trên inliers | Chịu outlier; DLT chuẩn hoá ổn định số | Mỗi hypothesis độc lập; sampling không phụ thuộc lịch chạy thread |
| P6 | Inverse bilinear warp; feather theo khoảng cách tới biên (Szeliski, 2022) | Không có lỗ trên canvas; vùng nối mượt | Mỗi pixel output độc lập |

| Tham số | Giá trị chung V0–V7 |
|---|---|
| Luma | 77/150/29, làm tròn sau tổng trọng số; border clamp |
| Tháp ảnh | 8 octave, scale 1,2; toạ độ keypoint theo tâm pixel của mỗi octave |
| FAST / Harris | Ngưỡng 20; k = 0,04; border 31 px |
| Keypoints | Tối đa 2.000 điểm/ảnh, quota theo tỷ lệ octave |
| BRIEF | Patch 31; pattern cố định của nhóm, 256 bit |
| Matching | Ratio 0,8; nearest neighbor tương hỗ; hoà chọn chỉ số nhỏ nhất |
| RANSAC | 2.000 hypotheses, seed 0xC5C14120; ngưỡng 3 px × input_width/800 |
| Canvas | Tối đa min(64 Mi pixel, 8 × diện tích ảnh đầu vào lớn hơn) |

Mọi tham số thuật toán nằm trong `src/params.h`; V0 (`orb.cpp`, `matching.cpp`, `pipeline.cpp`) và V1–V7 (`cuda_stitching.cu`) đọc cùng các hằng này. DLT chia thành ba bước dùng chung CPU/GPU (chuẩn hoá, cộng AᵀA, giải Jacobi) trong `geometry.h`.

| Khác biệt so với giữa kỳ | Lý do |
|---|---|
| Thêm binomial blur 5×5 ở P1 | Stage 1 của đề là tiền xử lý; blur giảm nhiễu trước FAST và BRIEF |
| Kiểm tra tương hỗ ở P4 | Loại match mơ hồ: chỉ giữ cặp mà A và B chọn nhau là láng giềng gần nhất |
| Seed RANSAC theo từng hypothesis | Mỗi hypothesis lấy mẫu độc lập, chạy song song được, và CPU/GPU dùng cùng mẫu |
| Feather giải tích thay distance-map chamfer và seam | Trọng số tính trực tiếp từ toạ độ, song song theo pixel; đổi lại không bù sáng giữa hai ảnh |

V0 Final vì vậy được đo lại và là mẫu số của mọi speedup.

### Cách đo

| Đại lượng | Cách đo |
|---|---|
| V0 | `std::chrono::high_resolution_clock` quanh từng stage |
| V1–V7, stage và transfer | CUDA events quanh từng stage, H2D và D2H; `kernel_ms` là tổng các stage |
| E2E | Đồng hồ host từ RGB đã decode đến khi toàn bộ panorama nằm trong bộ nhớ host; mốc cuối sau khi event D2H đã đồng bộ. Loại đọc/ghi đĩa và trace chẩn đoán |
| Lượt đo | V0: 1 warm-up; V1–V7: `WARMUPS_GPU` = 120 warm-up; sau đó `RUNS` lượt đo trong cùng tiến trình (in ở cell Thiết lập); báo mean, min và std |
| Ngoài kernel | `overhead_ms` = E2E − stage − H2D − D2H, tách thành `device_alloc_ms` (mọi `cudaMalloc` của lượt), `host_output_ms` (chuẩn bị buffer panorama phía host) và phần còn lại |
| Warm-up | `cold_e2e_ms` là E2E của lần chạy đầu tiên (warm-up đầu), đặt cạnh E2E các lượt đo |
| Xung GPU | nvidia-smi ghi xung SM, nhiệt độ, công suất và cờ lý do hạ xung mỗi 100 ms suốt notebook (`output/final/gpu_log.csv`) |
| Profiling | Nsight Systems cho mỗi bản GPU ngay sau khi đo (cặp chuẩn đầu tiên, 4K; thêm 720p cho V5–V7), cùng 120 warm-up; trace chỉ ghi `RUNS` lượt đo nên cột "theo lượt" là tổng chia `RUNS` |

Mỗi dòng kết quả ghi tên GPU và phiên đo; mọi version chạy trên cùng loại GPU từ cùng source.

**Giao thức đo lại.** Bản nộp đo mọi version với 1 warm-up. Thí nghiệm warm-up ở 720p (`docs/analysis/step5/`) và phiên đo xen kẽ V6/V7 ở cả ba mức (`docs/analysis/interleaved/`, tổng hợp ở `docs/analysis/p2_p4_offset.md`, Mục 5–6) cho thấy với 1 warm-up một phần tiến trình GPU đo khi xung SM chưa lên tối đa, còn với 120 warm-up không còn tiến trình nào như vậy; số liệu in ở cell đo xen kẽ, mục 7. Lần đo này vì vậy chạy 120 warm-up cho V1–V7; V0 chạy CPU nên giữ 1 warm-up. Thuật toán và tham số trong `src/params.h` không đổi. Nsight cũng chạy 120 warm-up; CLI gọi `cudaProfilerStart`/`cudaProfilerStop` quanh vòng đo và Nsight chạy với `--capture-range=cudaProfilerApi`, nên trace chỉ chứa các lượt đo. Cell kiểm tra xung ở mục 7 ghép từng lượt đo của V1–V7 với mẫu nvidia-smi gần nhất và tách lượt dưới xung tối đa thành chưa tăng xung (không cờ hoặc chỉ cờ idle 0x1) và power cap (cờ 0x4). Mỗi cấu hình (version, cặp, mức) ghi kết quả ngay khi đo xong; chạy lại notebook bỏ qua cấu hình đã có kết quả hợp lệ cùng source, và cell Thiết lập từ chối chạy tiếp khi source, GPU hoặc giao thức khác phiên trước.

### Kiểm tra tính đúng

Mỗi bản GPU được so với V0 trên cùng input, binary và phiên đo:

| Tiêu chí | Ngưỡng |
|---|---|
| Hash grayscale và từng octave; toạ độ/octave keypoint; chỉ số cặp khớp; các count | Bằng nhau |
| Response; góc keypoint | ≤ 10⁻⁷; ≤ 10⁻⁵ rad |
| Bit descriptor khác nhau | ≤ 0,1% |
| Projection của H trên lưới điểm | ≤ 1 px |
| Kích thước canvas; MAE RGB | Bằng nhau; ≤ 1 mức trên [0, 255] |
| Ảnh tổng hợp có H chuẩn | Sai số holdout < 6 px ở cả CPU và GPU |
| V5 so V4, V6 so V5 | Giống từng byte: pixel panorama, H, counts và toàn bộ trace |

Cột `model_equal` (hypothesis RANSAC được chọn trùng V0) là cột thông tin: trên ảnh tổng hợp lý tưởng, khác biệt dấu phẩy động CPU/GPU đổi hypothesis được chọn, kể cả ở V1 dùng `selectModel` tuần tự như V0, trong khi panorama giống V0.
""")
run_cell("correctness", "Kiểm tra hình học và CPU–GPU", "report.correctness()")

md("""
## 4. V0 — Tuần tự

`src/pipeline.cpp::sequential()` chạy sáu stage trên một luồng CPU bằng các module C++ của nhóm (`orb.cpp`, `matching.cpp`) và các primitive trong `geometry.h`. Hai ảnh được xử lý lần lượt. P2 gồm xây tháp ảnh; P3 gồm blur cho descriptor; P5 kiểm tra canvas khi nhận refinement; P6 warp và trộn. Cell số đo mở bằng stage chi phối ở từng mức, sau đó là bảng thời gian và panorama V0.
""")
run_cell("impl_v0", "Mã chính V0", "report.implementation(0)")
run_cell("v0", "Đo V0", "report.measure(0)")
run_cell("stages_v0", "Thời gian từng stage, stage chi phối và panorama V0", "report.stage_summary(0)")
remark("V0")

md("""
## 5. V1 — CUDA cơ bản

Cả sáu stage chạy trên GPU bằng kernel đơn giản trên global memory. CPU chỉ cấp phát, launch, đọc/ghi file và nhận kích thước canvas để cấp phát output.

| Stage | Kernel | Ánh xạ thread/block |
|---|---|---|
| P1 | `grayscale`, `blur` | Một thread/pixel, 256 threads/block |
| P2 | `blur` + `resize` (tháp ảnh), `fast`, `harrisNms`, `candidates`, `countFeatures`; Thrust `sequence`/`sort` | Một thread/pixel, 256 threads/block; sort trên device; quota và chọn feature trên device |
| P3 | `blur` (làm mượt), `describe` | Một thread/keypoint mỗi octave, 128 threads/block |
| P4 | `matchBasic`, `reverseNearest`, `gather` | Một thread/descriptor mỗi hướng, 128 threads/block |
| P5 | `hypotheses`, `selectModel` | Một thread/hypothesis, 32 threads/block |
| P6 | `render` | Một thread/pixel output, 256 threads/block |

Ba kernel `<<<1,1>>>` (`countFeatures`, `gather`, `selectModel`) là các bước gom kết quả tuần tự; chúng ở lại GPU để dữ liệu trung gian không phải về host giữa các stage. Quota là tham số cấu hình tính trên host; lọc và xếp hạng keypoint chạy trên GPU. Sort dùng Thrust của CUDA Toolkit (NVIDIA CCCL).
""")
run_cell("impl_v1", "Mã chính V1", "report.implementation(1)")
run_cell("v1", "Đo, kiểm chứng với V0 và profile V1", "report.measure(1)")
run_cell("speedup_v1", "Speedup V1 so V0", "report.speedup(1)")
remark("V1")

md("""
## 6. Các phiên bản tối ưu

Mỗi mục có năm phần theo cùng khuôn: **(a) Bottleneck** — thứ hạng của thành phần mục tiêu trong số đo và trace Nsight của bản trước; **(b) Ý tưởng**; **(c) Cài đặt** — đoạn code chính; **(d) Kết quả** — đo, kiểm chứng với V0 và profile bản này; **(e) Phân tích** — speedup của stage mục tiêu và của E2E so bản trước và so V0 ở mọi mức, đối chiếu Amdahl.
""")

SECTIONS = {
    2: ("""
**(a) Bottleneck.** V1 sort toàn bộ chỉ số pixel của mỗi octave bằng Thrust merge sort, kể cả pixel không qua FAST/NMS.
""", """
**(b) Ý tưởng.** Chỉ sort các pixel còn là corner sau FAST và NMS. Số corner nhỏ hơn số pixel nhiều lần; khối lượng sort giảm tương ứng và thứ tự kết quả giữ nguyên.
""", """
**(c) Cài đặt.** `compactCorners()` gom chỉ số pixel có response hợp lệ bằng atomic counter, rồi chỉ sort đoạn đó. Comparator hoà theo chỉ số pixel, vì vậy thứ tự atomic không đổi kết quả. Một scalar count về host để chọn độ dài sort; lọc và xếp hạng keypoint vẫn trên GPU.
"""),
    3: ("""
**(a) Bottleneck.** `harrisNms` cộng 49 số hạng FP64 cho mỗi corner sau NMS. GPU phổ thông chạy FP64 chậm hơn FP32 nhiều lần, và corner phân tán làm hầu hết warp có lane chạy vòng FP64 trong khi các lane khác chờ.
""", """
**(b) Ý tưởng.** Gradient là hiệu hai byte và trọng số binomial là số nguyên; Σw·g² nằm gọn trong `int32` và được tính chính xác. Cộng bằng số nguyên rồi chia một lần cho hằng số chuẩn hoá cho đúng giá trị mà V0 tính bằng FP64.
""", """
**(c) Cài đặt.** Nhánh `integer_sums` của `harrisNms()` cộng `sxx`, `syy`, `sxy` bằng `int` rồi chia cho 4096·510² và tính response như V0. Response sau khi ép `float` trùng V0; keypoint, descriptor và matches không đổi.
"""),
    4: ("""
**(a) Bottleneck.** `render` tính phép chiếu, bilinear và feather bằng FP64 ở mọi pixel canvas; P6 tăng theo diện tích canvas.
""", """
**(b) Ý tưởng.** Toạ độ canvas và trọng số feather không cần độ chính xác FP64: sai số FP32 nhỏ hơn nhiều so với một mức xám. Render bằng FP32 giữ nguyên thuật toán và chỉ đổi kiểu số.
""", """
**(c) Cài đặt.** `renderFp32()` và `sampleF()` giữ inverse warp, bilinear, làm tròn màu và feather theo khoảng cách tới biên, tính bằng `float`. Vài pixel ở ngưỡng làm tròn lệch một mức; MAE so với V0 kiểm điều này.
"""),
    5: ("""
**(a) Bottleneck.** Khi các kernel lớn đã nhỏ, đường cấp phát và output phía host nổi lên: mỗi lần gọi `cudaPipeline()` tạo từng buffer bằng một `cudaMalloc` riêng, cấp phát và khởi tạo 0 một vector panorama mới phía host, rồi chép panorama về vùng nhớ pageable đó.
""", """
**(b) Ý tưởng.** Cấp phát một lần, tái dùng ở mọi lần gọi sau: workspace bền giữ arena thiết bị, vùng tạm Thrust, buffer panorama trên thiết bị và buffer output phía host bằng bộ nhớ pinned. Các lượt sau không gọi `cudaMalloc`, `cudaMallocHost` hay `cudaFree`, không khởi tạo lại vector output, và D2H chép thẳng vào bộ nhớ pinned. Kernel và phép tính giữ nguyên; output giống V4 từng byte.
""", """
**(c) Cài đặt.** `Workspace` được tạo ở lần gọi đầu (warm-up). `arena()` giữ một `Arena`: vùng tạm Thrust ở đầu, các buffer kích thước biết trước được chia lại bằng bump pointer ở mỗi lần gọi; ba lệnh sort nhận `thrust::cuda::par(allocator)`. `panorama()` và `host()` giữ buffer thiết bị và buffer `cudaMallocHost` theo dung lượng lớn nhất đã gặp. Kích thước bằng hoặc nhỏ hơn thì dùng lại; lớn hơn thì cấp phát lại một lần và metrics ghi số lần cấp phát. E2E kết thúc khi panorama nằm trong buffer pinned, cùng mốc với V1–V4; bản sao sang `PipelineResult` để ghi file nằm sau mốc E2E, như việc ghi đĩa. `releaseCudaWorkspace()` giải phóng workspace sau mọi lượt đo, khi CUDA context còn sống. Ảnh đầu vào vẫn H2D từ bộ nhớ pageable như V4.
"""),
    6: ("""
**(a) Bottleneck.** `describe` dùng một thread cho mỗi keypoint: thread đó cộng moment trên patch tròn bán kính 15 rồi làm 256 phép so sánh BRIEF, mỗi phép bốn `lroundf` và hai lần đọc ảnh. Số keypoint bị chặn bởi quota; P3 không giảm theo độ phân giải và GPU chỉ có vài nghìn thread cho kernel này.
""", """
**(b) Ý tưởng.** Một warp cho mỗi keypoint: 32 lane chia nhau các cột của patch khi tính moment và chia nhau 256 phép so sánh; số thread tăng 32 lần, mỗi thread làm ít việc hơn 32 lần. Moment là số nguyên, tổng theo warp chính xác; góc và từng bit giống V5.
""", """
**(c) Cài đặt.** Trong `describeWarp()`, lane l xử lý cột dx = l − 15 của mọi hàng trong patch và cộng moment bằng `long long`; `__shfl_down_sync` gộp hai moment, lane 0 tính `atan2f` rồi phát góc cho cả warp bằng `__shfl_sync`. Với từ w = 0..7, lane l tính phép so sánh thứ 32·w + l theo đúng công thức xoay của `describe`, và `__ballot_sync` gom 32 kết quả thành từ w: bit l của từ w là phép thứ 32·w + l như bản tuần tự. Lane 0 ghi góc và descriptor. Blur làm mượt cho descriptor (thuộc P3) giữ nguyên.
"""),
    7: ("""
**(a) Bottleneck.** Trong P5, `selectModel<<<1,1>>>` dùng một thread để duyệt mọi hypothesis, gom inliers, cộng AᵀA trên các inlier, giải Jacobi 9×9 bằng FP64 và chấm lại model đã refine; phần còn lại của GPU đứng yên. Kernel này không phụ thuộc độ phân giải và nổi lên ở ảnh nhỏ.
""", """
**(b) Ý tưởng.** P5 chạy hợp tác theo warp và block: một warp chấm inlier cho mỗi hypothesis, một block chọn model tốt nhất và refine. Mọi tổng dùng reduction theo thứ tự cố định; kết quả tất định giữa các lần chạy.
""", """
**(c) Cài đặt.** `hypotheses()` chỉ fit H; `scoreWarps()` cho các lane duyệt correspondence theo bước 32 rồi gộp count và tổng sai số bằng `__shfl_down_sync`. `selectRefineBlock<<<1,256>>>` thực hiện các bước của `finalizeRefinement()`: (1) argmax trên mọi hypothesis bằng block reduction với comparator `better()`, hoà theo iteration nhỏ hơn; (2) thu inliers theo thứ tự chỉ số tăng dần bằng `__ballot_sync` và prefix theo warp; (3) thống kê chuẩn hoá và AᵀA cộng theo từng thread rồi gộp bằng cây cố định; (4) Jacobi, kiểm tra residual và khử chuẩn hoá trên thread 0; (5) chấm lại model đã refine bằng reduction; (6) quy tắc nhận refinement và kiểm tra canvas. Chuẩn hoá, cộng và giải dùng chung hàm với V0 trong `geometry.h`.
"""),
}
ANALYSIS = {
    2: "Tác động của compaction", 3: "Tác động của Harris số nguyên", 4: "Tác động của render FP32",
    5: "Tác động của workspace bền", 6: "Tác động của descriptor theo warp", 7: "Tác động của P5 hợp tác",
}
for k, (bottleneck, idea, install) in SECTIONS.items():
    md(f"### 6.{k - 1}. {VERSIONS[k]}\n" + bottleneck.rstrip()
       + f" Cell dưới xếp hạng {TARGETS[k]['what']} theo số đo và trace Nsight của V{k - 1}.")
    run_cell(f"bottleneck_v{k}", f"(a) Bottleneck: số đo và Nsight của V{k - 1}", f"report.bottleneck({k})")
    md(idea)
    md(install)
    run_cell(f"impl_v{k}", f"(c) Mã chính V{k}", f"report.implementation({k})")
    md(f"**(d) Kết quả.** Cell dưới đo V{k} trên mọi cặp và mức, kiểm chứng với V0"
       + (f" và với V{k - 1} từng byte" if k in (5, 6) else "") + f" và profile V{k} bằng Nsight.")
    run_cell(f"v{k}", f"(d) Đo, kiểm chứng và profile V{k}", f"report.measure({k})")
    md(f"**(e) Phân tích.** Cell dưới so stage mục tiêu và E2E của V{k} với V{k - 1} và V0 ở mọi mức và đối chiếu Amdahl."
       + (" Phân tích tách lợi ích ở lượt warm và chi phí ở lần gọi đầu." if k == 5 else "")
       + (" Phân tích đặt speedup của P5 cạnh số match ở từng mức." if k == 7 else ""))
    run_cell(f"analysis_v{k}", f"(e) {ANALYSIS[k]}", f"report.optimization_analysis({k})")
    if k == 5:
        md("Cell dưới tách phần tiết kiệm của V5 theo `host_output_ms`, `d2h_ms` và `device_alloc_ms`, kèm số lần `cudaMalloc`/`cudaMallocHost` mỗi lượt đo theo Nsight. Trace Nsight chỉ gồm các lượt đo; V5 cấp phát workspace ở warm-up đầu, ngoài trace.")
        run_cell("allocation_v5", "(e) Workspace bền: lượt đo, warm-up và phần tiết kiệm", "report.allocation_analysis()")
    remark(f"V{k}")

md("""
## 7. So sánh cuối cùng

Cell dưới mở bằng bản nhanh nhất ở từng mức; khi bản có mean thấp nhất không phải bản cuối và phần chậm hơn của bản cuối nằm trọn trong các stage nó không sửa, dòng tóm tắt ghi hai bản tương đương. Chart tổng hợp dùng các cấu hình thành công ở cả V0–V7 và lấy tỷ số của thời gian trung bình. Breakdown của bản có E2E thấp nhất tách stage, transfer và các phần ngoài kernel. Thời gian từng lượt nằm trong `output/final/timings_v*.csv`.
""")
run_cell("results", "Bảng speedup, charts và breakdown", "report.results()")
md("""
**Nhiễu đo.** Cell dưới liệt kê mọi cấu hình mà bản sau chậm hơn bản trước theo E2E mean, với mean, min, std và thành phần đổi nhiều nhất. Khi min của bản sau vẫn thấp hơn, chênh lệch mean đến từ dao động giữa các lượt; khi output giống bản trước từng byte, chênh lệch không đến từ phép tính. Khi min của bản sau cũng cao hơn và thành phần đổi nhiều nhất là stage bản sau không sửa, chênh lệch là độ lệch giữa hai block đo: mỗi version chạy 10 lượt liền nhau trong một block riêng, nên trung bình không khử được độ lệch chung của block.
""")
run_cell("noise", "Các trường hợp bản sau chậm hơn", "report.noise()")
md("""
**Đo xen kẽ V6/V7 (phiên bổ sung).** Số ở các cell trên đo theo block tuần tự: mỗi version chạy warm-up (120 lượt với V1–V7) rồi 10 lượt liền nhau, xong version này mới tới version sau. Trước lần đo lại này, nhóm đã đo một phiên Colab T4 riêng sau khi nộp để so V6 và V7: 20 vòng × 3 mức × 3 cặp × {V6, V7} × warm-up {1, 120}. Trong mỗi vòng, V6 và V7 chạy xen kẽ với thứ tự đổi kiểu ABBA giữa các vòng; thứ tự ba mức xoay vòng và hai mức warm-up xen kẽ, nên hai bản chịu cùng trạng thái máy. Hiệu V7 − V6 lấy trên median 10 lượt của hai tiến trình cùng vòng, cùng cặp; CI 95% bootstrap 10.000 mẫu trên 60 cặp vòng. Một bản nhanh hơn khi CI nằm hẳn một phía của 0. nvidia-smi ghi xung SM và cờ lý do hạ xung của NVML mỗi 100 ms; xung thấp được tách thành chưa tăng xung (không cờ hoặc chỉ idle) và power cap. Cell dưới chỉ đọc bảng đã lưu trong `docs/analysis/interleaved/` và `docs/analysis/step5/` (thí nghiệm xung ở 720p), không chạy GPU. Phiên bổ sung là một phiên đo khác với các cell trên; chỉ hiệu V7 − V6 của nó được dùng để đối chiếu. Chi tiết và lệnh tái tạo nằm ở `docs/analysis/p2_p4_offset.md`, Mục 5–6.
""")
run_cell("interleaved", "Đo xen kẽ V6/V7 trong phiên bổ sung", "report.interleaved()")
md("""
**Xung GPU trong lần đo này.** Cell dưới ghép từng lượt đo của V1–V7 với mẫu nvidia-smi gần nhất (cách không quá 100 ms) và đếm theo version × mức số tiến trình và số lượt dưới xung SM cao nhất của phiên, tách theo cờ NVML: (i) chưa tăng xung — không cờ, hoặc chỉ cờ idle 0x1; (ii) power cap — cờ 0x4. Với 120 warm-up, loại (i) phải bằng 0 hoặc rất nhỏ; cell in cảnh báo cho mọi lượt loại (i). Loại (ii) so được giữa các version ở cùng mức.
""")
run_cell("clock_check", "Xung SM của các lượt đo V1–V7", "report.clock_check()")
remark("so sánh cuối")

md("""
## 8. Ảnh trước và sau khi ghép

Gallery hiển thị ảnh A, ảnh B (1080p), panorama V0 và panorama của bản tối ưu cuối cho mọi cặp trong `dataset/pairs.csv`. Inlier và reprojection đo độ khớp của H với các điểm khớp; cạnh công trình, bóng đôi và độ sáng vùng nối cho thấy chất lượng ghép trên toàn ảnh. Cell còn chạy đối chứng hai ảnh một màu để xác nhận cơ chế từ chối.
""")
run_cell("gallery", "Các cặp ảnh và panorama", "report.gallery()")
remark("gallery")
md("""
### Failure case: `night_challenging`

Cell dưới so bốn cặp ở ba mức theo ảnh đầu vào và theo từng bước của V0: độ sáng, tỷ lệ pixel có gradient mạnh, keypoints so với quota, matches, inliers và lý do thất bại; bảng thứ hai đo phân tán inlier trên ảnh A. Cell kế tiếp hiển thị hai ảnh đầu vào của cặp ban đêm kèm keypoints V0.
""")
run_cell("failure", "So sánh bốn cặp và phân tán inlier", "report.failure_analysis()")
run_cell("failure_images", "Ảnh đầu vào của cặp ban đêm và keypoints V0", "report.failure_images()")
md("""
**(a) Hiện tượng.** `night_challenging` thất bại ở V0–V7 và ở cả ba mức với cùng một lý do: bước kiểm tra hình học sau RANSAC từ chối homography vì đường chân trời chiếu của H cắt ảnh B, tức H suy biến và không cho canvas hợp lệ. Các bản GPU dừng ở cùng bước với cùng lý do như V0; dòng kết luận của cell trên so lý do và counts của từng bản với V0.

**(b) Nguyên nhân 1 — thiếu sáng, ít texture.** Mặt đường ban đêm tối và gần như không có pixel gradient mạnh. FAST với ngưỡng 20 cần một cung 9 pixel liên tiếp sáng hơn hoặc tối hơn tâm quá 20 mức xám; độ tương phản cục bộ của ảnh tối hiếm khi đạt mức này. Số keypoint của cặp ban đêm vì vậy thấp hơn hẳn quota 2.000 ở mọi mức (bảng trên), và các keypoint còn lại nằm ở đèn và vật thể nền, gần như không có trên mặt đường (hình trên).

**(c) Nguyên nhân 2 — hoa văn lặp.** Vạch kẻ đường là các đoạn cạnh trơn lặp lại cùng hình dạng: FAST không cho góc trên cạnh trơn, và các đoạn vạch giống nhau không phân biệt được bằng descriptor. Ở vùng nền, dãy đèn giống nhau cho nhiều ứng viên có khoảng cách Hamming xấp xỉ nhau. Ratio test và kiểm tra tương hỗ loại phần lớn các match mơ hồ này; số match vì vậy thấp hơn số keypoint nhiều lần (bảng trên), và vài match còn lại chứa match sai, như điểm trên chiếc xe máy chỉ có trong ảnh B.

**(d) Nguyên nhân 3 — hai phép chiếu trụ khác nhau.** A và B cắt từ hai lần quét panorama; mỗi lần quét được điện thoại chiếu lên mặt trụ theo hướng quét riêng. Vạch vàng vì vậy cong theo hai hướng khác nhau trên A và B, và không tồn tại một homography khớp toàn ảnh. RANSAC chọn H từ vài match còn lại; H đó khớp đủ số inlier tối thiểu trên chính các match ấy nhưng suy biến khi áp lên toàn ảnh B. Bảng phân tán cho thấy inlier của H bị từ chối chỉ phủ một phần nhỏ của ảnh A.

**(e) Hướng khắc phục.**
- Đưa vùng có cấu trúc rõ (mép vỉa hè, biển báo, công trình) vào vùng chồng lấp.
- Ngưỡng FAST thích nghi theo độ tương phản cục bộ, hoặc tăng tương phản bằng CLAHE trước P2 cho ảnh tối.
- Mô hình chiếu trụ hoặc chiếu cầu thay homography cho ảnh panorama.
- Kiểm tra số inlier tối thiểu và phân bố inlier trên lưới trước khi warp.
""")
remark("failure case")

md("""
## 9. Kết luận

**Kết quả.**
<!-- NHẬN XÉT: Mục 9 — Kết quả (viết lại từ output của lần đo lại) -->

**Bài học.**
- Profiling quyết định thứ tự tối ưu: mỗi bản nhắm thành phần đứng đầu trong số đo của bản trước.
- FP64 đắt trên GPU phổ thông: Harris bằng tổng số nguyên và render FP32 giảm thời gian kernel mà giữ kết quả.
- Kernel có số thread cố định (`describe`, `selectModel<<<1,1>>>`) không tăng theo độ phân giải và nổi lên ở ảnh nhỏ; chia việc theo warp/block xử lý chúng mà không đổi kết quả.
- Khi kernel đã nhanh, cấp phát và output phía host chiếm phần lớn E2E; workspace bền loại phần này khỏi các lần gọi sau lần đầu.
<!-- NHẬN XÉT: Mục 9 — Bài học về đo (viết lại từ output của lần đo lại) -->
""")
run_cell("lessons", "Số liệu cho bài học", "report.lessons()")
md("""
**Hạn chế.**
- Homography chỉ đúng khi cảnh gần phẳng hoặc máy xoay quanh tâm quang học; parallax gây bóng đôi.
- Ảnh panorama của điện thoại đã chiếu trụ; hai lần quét chiếu khác nhau làm homography không khớp toàn ảnh (mục 8).
- Feather không bù sáng và không xử lý vật chuyển động giữa hai lần chụp.
- Mức lớn hơn ảnh gốc là ảnh phóng (mục 2) và không thêm chi tiết.

**Hướng tiếp theo.** Cell dưới lấy số đo của bản có E2E thấp nhất ở 4K cho từng hướng.
- Pinned staging cho ảnh đầu vào: giảm H2D.
- Shared-memory tiling cho blur, kernel có mặt ở P1, P2 và P3.
- Hai CUDA stream, mỗi ảnh một stream: P1–P3 của hai ảnh chạy chồng lên nhau.
""")
run_cell("next_steps", "Số liệu cho hướng tiếp theo", "report.next_steps()")
md("""
## 10. Tài liệu tham khảo và khai báo AI

- Rublee et al. (2011), *ORB: An efficient alternative to SIFT or SURF*: FAST/Harris, hướng intensity centroid và steered BRIEF trong `orb.cpp` và `cuda_stitching.cu`.
- Rosten & Drummond (2006), *Machine learning for high-speed corner detection*: FAST-9.
- Lowe (2004), *Distinctive Image Features from Scale-Invariant Keypoints*: ratio test trong `matching.cpp` và `matchBasic`.
- Hartley & Zisserman (2004), *Multiple View Geometry in Computer Vision*, Algorithm 4.2: normalized DLT trong `geometry.h`.
- Fischler & Bolles (1981), *Random Sample Consensus*: RANSAC trong `geometry.h`.
- Golub & Van Loan (2013), *Matrix Computations*: Jacobi eigensolver trong `geometry.h`.
- Szeliski (2022), *Computer Vision: Algorithms and Applications*, 2nd ed.: inverse warping và feather blending.
- [NVIDIA CUDA Programming Guide — asynchronous execution và events](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html): đo stage/transfer bằng CUDA events.
- [NVIDIA CCCL/Thrust](https://nvidia.github.io/cccl/): `thrust::sort`, `thrust::sequence` và allocator tuỳ biến cho bộ nhớ tạm (`cuda_stitching.cu`).
- [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/): trace kernel/API làm bằng chứng bottleneck.
- [Sean Barrett, stb_image v2.34 và stb_image_write v1.19](https://github.com/nothings/stb) (public domain/MIT): đọc PNG/JPEG và ghi PNG/JPEG trong `src/third_party/`, dùng bởi `stb_impl.cpp`.
- [Repo của nhóm](https://github.com/TruongQuangPhat/cuda-image-stitching): source C++/CUDA, notebook giữa kỳ và notebook này.

**Khai báo AI.** Nhóm đã dùng OpenAI Codex và Anthropic Claude (Claude Code) để hỗ trợ đọc yêu cầu đề bài, phát triển mã C++/CUDA (V2–V7) và helper Python, thiết kế các phép kiểm tra tính đúng, debugging, soạn notebook và slide LaTeX. Nhóm đã kiểm chứng kết quả và giải thích được toàn bộ code. Mọi bảng, câu có số và ảnh trong notebook được tạo khi chạy.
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
