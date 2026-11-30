# CUDA Image Stitching

**Nhóm 09 — CSC14120 — Final Project**

Ghép hai ảnh RGB thành panorama bằng C++17/CUDA. Một executable chọn V0–V7; notebook giữ cách trình bày tiếng Việt, bảng tham số và gallery như báo cáo Midterm.

## Cách chạy trên Colab

1. Mở [Group09_Final.ipynb](Group09_Final.ipynb) trên Colab, chọn runtime GPU rồi **Runtime → Run all**. Không cần upload file nào.
2. Cell Thiết lập clone repo tại `SOURCE_REF` (commit hoặc tag ghim ở đầu cell), cài thư viện và build bằng nvcc. Chạy lại Run all trên cùng runtime sẽ nạp lại helper vừa checkout.
3. Cell dữ liệu tải `Group09_Dataset.zip` từ [Release `final`](https://github.com/TruongQuangPhat/cuda-image-stitching/releases/tag/final) và kiểm SHA-256 (`DATASET_URL`/`DATASET_HASH` ở đầu `src/final_support.py`). Muốn dùng dataset khác, upload ZIP tên `Group09_Dataset.zip` vào **Files** trước khi chạy; ZIP upload được ưu tiên hơn bản trên Release. Không tải được và không có ZIP thì cell dừng với thông báo lỗi.
4. Ô cuối lưu notebook có outputs, PDF, HTML và ZIP kết quả.

`probe/probe_v1_v6.ipynb` là notebook kiểm tra nhanh V0–V7 trên Colab (build, `check_final.py`, đo một cặp ở ba mức, Nsight).

## Dataset

Dataset không track trong Git. Code đọc `dataset/pairs.csv` (từ thư mục `dataset/` có sẵn, hoặc giải nén `Group09_Dataset.zip` ở thư mục gốc repo/thư mục cha; ZIP chỉ được chứa `dataset/`, `README.txt` và `DATASET_SHA256.json`).

```text
dataset/
├── pairs.csv
└── <ảnh>          # JPEG/PNG; đường dẫn trong pairs.csv tính từ dataset/, phải nằm trong dataset/
```

Cột bắt buộc của `pairs.csv`:

| Cột | Ý nghĩa |
|---|---|
| `pair_id` | Duy nhất, chỉ chữ, số, `_`, `-` |
| `site` | Địa điểm chụp |
| `pair_type` | `standard` hoặc `challenging` |
| `a`, `b` | Đường dẫn ảnh trái/phải trong `dataset/` |
| `temporary` | `true`/`false` (cũng nhận `1/0`, `yes/no`): cặp dữ liệu tạm/công khai |
| `source` | Nguồn ảnh |

Dataset của nhóm (`Group09_Dataset.zip` trong [Release `final`](https://github.com/TruongQuangPhat/cuda-image-stitching/releases/tag/final)):

| pair_id | Site | Loại | Nguồn |
|---|---|---|---|
| `school_standard` | Giảng đường | Chuẩn | Hai ảnh chụp thường từ hai vị trí gần nhau |
| `building_standard` | Toà nhà | Chuẩn | A, B cắt từ hai lần quét panorama khác nhau |
| `river_standard` | Bờ sông | Chuẩn | A, B cắt từ hai lần quét panorama khác nhau |
| `facade_challenging` | Giảng đường | Khó | Đứng yên xoay máy; mặt tiền lặp lại |

Ảnh gốc nằm trong `dataset/raw/originals/`; `python src/make_crops.py` tạo lại các cặp 16:9 và `dataset/CROPS.txt`. Với hai site panorama, khung B được đặt bằng homography giữa hai lần quét để overlap khoảng 40%.

Ràng buộc: ít nhất 4 cặp, cặp `standard` thuộc ít nhất 3 `site` khác nhau, có ít nhất một cặp `challenging`. Helper cắt giữa (center crop) và resize mỗi cặp thành 1280×720, 1920×1080 và 3840×2160 vào `dataset/final/<pair_id>/<mức>/{a,b}.ppm`; ảnh gốc nhỏ hơn mức đích được phóng (cột `upscaled` trong `output/final/inputs.csv`, cell dữ liệu in bảng theo từng mức).

## Phiên bản và phương pháp

| Phiên bản | Nội dung |
|---|---|
| V0 | Một luồng CPU, reference Final |
| V1 | Tất cả sáu stage trên GPU, global-memory kernels và device sort |
| V2 | Giữ V1; compaction corner hợp lệ trước sort |
| V3 | Giữ V2; Harris (P2) cộng dồn bằng int32 chính xác thay FP64 |
| V4 | Giữ V3; render panorama (P6) bằng FP32 thay FP64 |
| V5 | Giữ V4; workspace bền qua các lần gọi: arena thiết bị, vùng tạm Thrust, buffer panorama và buffer output pinned (`cudaMallocHost`) cấp phát một lần ở lần gọi đầu, các lượt sau không cấp phát; output giống V4 từng byte |
| V6 | Giữ V5; descriptor (P3) một warp mỗi keypoint: moment nguyên cộng theo warp, 256 phép so sánh chia cho 32 lane và gom bằng `__ballot_sync`; output giống V5 từng byte |
| V7 | Giữ V6; P5 hợp tác: một warp chấm inlier mỗi hypothesis, một block chọn model và refine (thay `selectModel<<<1,1>>>`) |

Cùng config: FAST-9/Harris/NMS, 8 octave scale 1,2, tối đa 2.000 keypoint/ảnh, rotated BRIEF 256 bit, Hamming ratio 0,8 với kiểm tra tương hỗ, normalized DLT với 2.000 RANSAC hypotheses, inverse bilinear warp và feather theo biên ảnh. Tọa độ keypoint theo tâm pixel thực của mỗi octave. Threshold RANSAC mặc định CLI là 3 px. Notebook scale theo input_width/800.

V0 Final có blur preprocessing, sampling xorshift theo hypothesis và feather giải tích, nên được đo lại độc lập với V0 Midterm. Mọi thay đổi này áp dụng cho cả V0–V7. Source của Midterm và `Group09_Midterm.ipynb` vẫn được giữ để tham khảo.

## Cấu trúc

```text
Group09_Final.ipynb
Group09_Midterm.ipynb
README.md
examples/campus.png                 # Ảnh thử Midterm
slides/                             # Nguồn slide Beamer
probe/probe_v1_v6.ipynb             # Notebook kiểm tra nhanh trên Colab
src/
├── orb.cpp / orb.h                 # FAST, Harris, rBRIEF và baseline Midterm
├── matching.cpp / matching.h       # Hamming, ratio test
├── homography.cpp / homography.h   # DLT/RANSAC Midterm
├── warping.cpp / warping.h         # Warping Midterm
├── blending.cpp / blending.h       # Feather/seam Midterm
├── main.cu                         # Entry point; build chọn Final hoặc Midterm
├── pipeline.cpp / pipeline.h       # V0 Final, CLI, timing và metrics
├── geometry.h                      # DLT (chuẩn hoá / cộng AᵀA / giải), RANSAC, render chung CPU/device
├── cuda_stitching.cu               # V1–V7, mọi stage GPU
├── common.h / cuda_utils.cuh       # I/O và compiler detection
├── versions.h / stb_impl.cpp       # Entry point cũ và PPM RGB8
├── v0_stitching.cpp                # Pipeline Midterm độc lập
├── notebook_setup.py               # Bootstrap Midterm
├── notebook_support.py             # Helper Midterm
├── final_setup.py                  # Cài dependencies, import helper cho notebook
├── final_support.py                # Build/data/benchmark/Nsight/phân tích/export Final
├── make_crops.py                   # Cắt các cặp A/B 16:9 của dataset từ ảnh gốc
├── make_final_notebook.py          # Sinh khung Group09_Final.ipynb
└── check_final.py / check_primitives.cpp # Kiểm tra từng primitive, CPU–GPU và lỗi CLI
```

`build/`, `dataset/`, `output/`, ZIP và Python cache được tạo khi chạy, không track trong Git.

## Build trên Linux/WSL

Yêu cầu Python 3.10+, g++ C++17, NVIDIA GPU và CUDA Toolkit có nvcc/Thrust. Đã chạy trên Tesla T4 16 GB (Colab, driver 580, CUDA 13) và RTX 3060 Laptop 6 GB (WSL Ubuntu 24.04, CUDA Toolkit 12.6, g++ 13.3). Colab cần runtime GPU. Tên GPU và bộ nhớ được lưu cùng kết quả. Canvas tối đa là mức nhỏ hơn giữa 64 Mi pixel và 8 lần diện tích ảnh đầu vào lớn hơn. GPU cấp phát theo canvas thực tế sau khi kiểm tra bộ nhớ khả dụng.

```bash
python -m pip install numpy pandas pillow matplotlib ipython nbconvert weasyprint
python -c "import sys; sys.path.insert(0, 'src'); import final_support as r; r.runner.build()"
```

Có thể đặt `STITCH_NVCC` tới nvcc và `STITCH_NSYS` tới nsys (ví dụ bản Linux trong thư mục `target-linux-x64` của Nsight Systems cho Windows) nếu không nằm trong PATH. Helper lưu lệnh ở `build/final_build.json`, log ở `build/final_build.log` và hashes ở `build/final_build_hashes.json`. Dùng helper build trước khi chạy `check_final.py` để có provenance.

Canonical CUDA build:

```bash
mkdir -p build
nvcc -std=c++17 -O2 --fmad=false -Xcompiler=-Wall,-Wextra,-ffp-contract=off \
  -Isrc -DSTITCHING_FINAL -DSTITCHING_NO_MAIN -DSTITCHING_CUDA \
  src/main.cu src/cuda_stitching.cu src/pipeline.cpp src/stb_impl.cpp \
  src/v0_stitching.cpp src/orb.cpp src/matching.cpp src/homography.cpp \
  src/warping.cpp src/blending.cpp -o build/stitch
```

CPU-only Final để kiểm tra khi thiếu CUDA:

```bash
python -c "import sys; sys.path.insert(0, 'src'); import final_support as r; r.runner.build(gpu=False)"
```

## CLI và kiểm tra

```bash
./build/stitch left.ppm right.ppm panorama.ppm --version 0 --runs 5
./build/stitch left.ppm right.ppm panorama.ppm --version 7 --runs 10 --metrics result.json
python src/check_final.py
```

CLI dùng binary P6 RGB8, maxval=255. Helper tự giải mã JPEG/PNG của dataset và chuyển thành PPM trước timing. `--runs` mặc định 5, có một warm-up trong cùng tiến trình. `--trace trace.json` xuất fingerprint grayscale và pyramid, keypoint, descriptor và matches bên ngoài E2E. Metrics ghi thêm `cold_e2e_ms` (E2E của lần warm-up) và số lần cấp phát của workspace V5+ trong warm-up và trong các lượt đo; workspace được giải phóng sau mọi lượt đo. Cột timing gồm p1–p6, kernel, h2d, d2h, e2e và hai khoảng host trong E2E: `device_alloc_ms` (mọi `cudaMalloc` của lượt) và `host_output_ms` (cấp phát và khởi tạo vector panorama phía host; ở V0 nằm trong P6). Output gồm panorama và JSON chứa raw timings, H B→A, counts, hypothesis RANSAC được chọn (`ransac_iteration`) và GPU/runtime metadata. Helper lưu thêm `measurement.json` để kiểm tra source, binary, phiên đo, input và các đầu ra so sánh.

CPU clock là high_resolution_clock; GPU stage/transfer dùng CUDA events. E2E loại disk I/O, gồm allocation/work/output về host, không gồm teardown sau khi output sẵn sàng. `kernel_ms` là tổng khoảng events stage, gồm dispatch/Thrust gaps; Nsight trace mới tách duration từng kernel. Từ V2, scalar count transfer trong compaction được đo riêng vào d2h. Notebook dùng 10 lượt đo mỗi cấu hình. Bảng báo mean/min/std, speedup so V0 và bản trước; failure được lưu, không gán timing giả.

```text
output/final/
├── environment.json, inputs.csv, correctness.csv
├── timings_v0.csv ... timings_v7.csv
├── checks_v*.json, failures_v*.json
├── summary.csv, comparison.csv, comparison.png, breakdown.png
├── profiling/, readiness.json       # Nsight V1–V7 ở 4K, thêm 720p cho V5–V7 (kernel, transfer, CUDA API)
└── <pair>/<resolution>/v<0..7>/     # Panorama, raw metrics, trace, provenance và run.log
```

## Notebook và xuất báo cáo

`python src/make_final_notebook.py` sinh lại khung `Group09_Final.ipynb` (không có outputs). Mọi con số trong phần chữ do code cell sinh khi Run all. Trước khi nộp, điền commit hoặc tag cuối vào `SOURCE_REF` trong cell Thiết lập; cell cuối báo chưa đạt nếu `SOURCE_REF` chưa ghim.

PDF được xuất từ notebook có outputs bằng nbconvert/WeasyPrint. Trên Linux cần Pango; Colab setup tự cài nếu thiếu. ZIP kết quả gồm notebook/PDF, source, README, CSV/JSON/log, trace Nsight dạng text và charts; không đóng lặp toàn bộ PNG/PPM. PDF, HTML và ZIP không track trong Git.

## Slide

PDF notebook và PDF slide của lần chạy cuối được đính kèm ở [Release `final`](https://github.com/TruongQuangPhat/cuda-image-stitching/releases/tag/final).

`slides/` chứa nguồn slide Beamer: `python slides/make_figures.py` sinh `slides/figures/` (hình/bảng/số liệu) từ `output/final/` của lần chạy mới, rồi `cd slides && latexmk -xelatex main.tex` (không có Perl thì chạy `xelatex main.tex` hai lần).

## Nhóm, video và integrity

| MSSV | Thành viên |
|---|---|
| 23120318 | TRƯƠNG QUANG PHÁT |
| 23120329 | CHÂU HUỲNH PHÚC |
| 23120334 | HUỲNH TẤN PHƯỚC |

**Video:** chưa có; nhóm quay 20–30 phút, upload YouTube Unlisted, thêm link ở đây và trong notebook. Không upload video lên Moodle.

Phần triển khai/tài liệu Final có hỗ trợ OpenAI Codex và Anthropic Claude để phát triển code (gồm V2–V7), debugging, thiết kế kiểm tra, notebook và slide. Nhóm chịu trách nhiệm kiểm chứng, sửa và giải thích được code trong bảo vệ.

Nguồn phương pháp: Rublee et al. (ORB, 2011), Rosten & Drummond (FAST, 2006), Lowe (ratio test, 2004), Hartley & Zisserman (normalized DLT, 2004), Fischler & Bolles (RANSAC, 1981), Golub & Van Loan (Jacobi, 2013), Szeliski (warping/blending, 2022). Xem khai báo tại module và References trong notebook.

Thư viện GPU: [NVIDIA CCCL/Thrust](https://nvidia.github.io/cccl/); timing theo [CUDA asynchronous execution/events](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).
