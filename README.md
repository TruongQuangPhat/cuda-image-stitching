# CUDA Image Stitching

Nhóm 09 — CSC14120 Lập trình song song — Final Project

Ghép hai ảnh RGB thành panorama bằng C++17/CUDA. Một executable chạy V0 (CPU tuần tự) và V1–V7 (CUDA); notebook `Group09_Final.ipynb` đo, kiểm chứng và phân tích mọi version trên Colab.

| MSSV | Thành viên | Stage | Version | Việc khác |
|---|---|---|---|---|
| 23120318 | Trương Quang Phát | P1–P3 | V0/V1 phần P1–P3; V2, V3, V5, V6; V7 chọn và refine model (`selectRefineBlock`) | Cặp `night_challenging`; tích hợp V5–V7 và kiểm tra tính đúng |
| 23120329 | Châu Huỳnh Phúc | P4–P5 | V0/V1 phần P4–P5; V7 chấm inlier theo warp (`scoreWarps`); kiểm tra V2 và V3 | — |
| 23120334 | Huỳnh Tấn Phước | P6, tích hợp pipeline | V0/V1 phần P6; V4 | CLI và build, benchmark, notebook, slide |

**Video thuyết trình:** <!-- ĐIỀN: link YouTube (Unlisted) -->

## 1. Cài đặt

| Thành phần | Phiên bản / ghi chú |
|---|---|
| CUDA Toolkit | nvcc và Thrust (NVIDIA CCCL đi kèm toolkit); đã build với CUDA 12.6 và CUDA 13 |
| Trình biên dịch host | g++ hỗ trợ C++17 (đã dùng g++ 13.3) |
| Python | 3.10+ với `numpy pandas pillow matplotlib ipython nbconvert weasyprint beautifulsoup4` (notebook và helper) |
| Profiler | Nsight Systems (`nsys`) cho phần profiling của notebook |
| Thư viện ảnh | stb_image v2.34 và stb_image_write v1.19 (Sean Barrett, public domain/MIT), kèm sẵn trong `src/third_party/` |

```bash
python -m pip install numpy pandas pillow matplotlib ipython nbconvert weasyprint beautifulsoup4
```

Biến môi trường `STITCH_NVCC` và `STITCH_NSYS` trỏ tới nvcc và nsys khi chúng không nằm trong PATH.

## 2. Biên dịch

CUDA (V0–V7):

```bash
mkdir -p build
nvcc -std=c++17 -O2 --fmad=false -Xcompiler=-Wall,-Wextra,-ffp-contract=off \
  -Isrc -DSTITCHING_FINAL -DSTITCHING_NO_MAIN -DSTITCHING_CUDA \
  src/main.cu src/cuda_stitching.cu src/pipeline.cpp src/stb_impl.cpp src/orb.cpp src/matching.cpp \
  -o build/stitch
```

CPU-only (chỉ V0, biên dịch với `-Wall -Wextra -Wpedantic -Werror`), và build bằng helper (cùng flags, ghi lệnh vào `build/final_build.json` và hash vào `build/final_build_hashes.json` để `check_final.py` kiểm provenance):

```bash
python -c "import sys; sys.path.insert(0, 'src'); import final_support as r; r.runner.build(gpu=False)"
python -c "import sys; sys.path.insert(0, 'src'); import final_support as r; r.runner.build()"
```

`--fmad=false` và `-ffp-contract=off` giữ phép nhân-cộng số thực giống nhau giữa CPU và GPU để so kết quả với V0.

## 3. Cách chạy

CLI:

```text
./build/stitch <left_image> <right_image> <output_image> --version <0..7> [--runs N]
               [--metrics result.json] [--threshold PX] [--trace trace.json]
```

| Đối số | Ý nghĩa |
|---|---|
| `left_image`, `right_image` | Ảnh RGB A (trái) và B (phải): PPM (P6), PNG hoặc JPEG; B được warp vào hệ toạ độ của A. Ảnh JPEG/PNG đọc bằng stb_image, không xoay theo EXIF |
| `output_image` | Panorama; định dạng theo đuôi: `.ppm`, `.png`, `.jpg`/`.jpeg` |
| `--version` | Bắt buộc: 0 = CPU tuần tự, 1..7 = CUDA |
| `--runs` | Số lượt đo sau một warm-up, mặc định 5 |
| `--metrics` | File JSON thời gian và kết quả, mặc định `<output_image>.json` |
| `--threshold` | Ngưỡng inlier RANSAC (px), mặc định 3 |
| `--trace` | JSON chẩn đoán keypoint/descriptor/matches, ghi ngoài vùng đo |

Ví dụ:

```bash
./build/stitch left.png right.png panorama.png --version 0
./build/stitch left.png right.png panorama.png --version 7 --runs 10 --metrics result.json
python src/check_final.py        # primitive, V0–V7 so với V0 trên ảnh tổng hợp, lỗi CLI
python src/check_final.py --cpu-only
```

Notebook: mở [Group09_Final.ipynb trên Colab](https://colab.research.google.com/github/TruongQuangPhat/cuda-image-stitching/blob/v-final/Group09_Final.ipynb), chọn runtime GPU, **Runtime → Run all**. Notebook clone mã nguồn tại tag `v-final` (`SOURCE_REF` ở đầu cell Thiết lập), in commit đang chạy và build. Cell dữ liệu tải `Group09_Dataset.zip` từ [Release `final`](https://github.com/TruongQuangPhat/cuda-image-stitching/releases/tag/final) và kiểm SHA-256 (`DATASET_URL`/`DATASET_HASH` ở đầu `src/final_support.py`); `Group09_Dataset.zip` upload vào **Files** được ưu tiên hơn bản trên Release.

`python src/make_final_notebook.py` sinh lại khung `Group09_Final.ipynb` (không có outputs).

## 4. Phần cứng

| Máy | GPU | Bộ nhớ GPU | Môi trường |
|---|---|---|---|
| Google Colab | Tesla T4 | 16 GB | Driver 580, CUDA 13 |
| Laptop | RTX 3060 Laptop | 6 GB | WSL Ubuntu 24.04, CUDA Toolkit 12.6, g++ 13.3 |

Tên GPU, driver và bộ nhớ được ghi vào metrics và `output/final/environment.json` của mỗi lần chạy. Canvas tối đa là min(64 Mi pixel, 8 × diện tích ảnh đầu vào lớn hơn); GPU cấp phát panorama theo canvas thực tế sau khi kiểm tra bộ nhớ khả dụng.

## 5. Output

CLI ghi panorama vào `<output_image>` và một file JSON gồm: thời gian từng lượt (p1–p6, `kernel_ms`, `h2d_ms`, `d2h_ms`, `e2e_ms`, `device_alloc_ms`, `host_output_ms`), `e2e_mean_ms`, `e2e_min_ms`, `cold_e2e_ms` (E2E của warm-up), số lần cấp phát của workspace V5+ ở warm-up và trong các lượt đo, H B→A, số keypoint/match/inlier, hypothesis RANSAC được chọn và thông tin GPU. Dòng tóm tắt in ra stdout có kích thước panorama, số inlier, E2E mean/min và tên GPU.

Notebook ghi vào `output/final/`:

```text
output/final/
├── environment.json, inputs.csv, correctness.csv
├── timings_v0.csv ... timings_v7.csv      # mọi lượt đo, kèm tên GPU và phiên đo
├── checks_v*.json, failures_v*.json
├── summary.csv, comparison.csv, comparison.png, breakdown.png
├── profiling/, readiness.json             # Nsight V1–V7 ở 4K, thêm 720p cho V5–V7
└── <pair>/<resolution>/v<0..7>/           # panorama.png, metrics.json, trace.json, measurement.json, run.log
```

Ô cuối của notebook xuất notebook có outputs, PDF/HTML và ZIP kết quả. PDF, HTML và ZIP không track trong Git.

## Dataset

Dataset không track trong Git. `prepare_dataset()` đọc `dataset/pairs.csv` từ ZIP người dùng upload, hoặc từ Release (kiểm SHA-256), hoặc từ `dataset/` có sẵn. `Group09_Dataset.zip` trên Release chứa `dataset/pairs.csv`, `dataset/CROPS.txt` và `dataset/raw/` (ảnh gốc trong `raw/originals/` và cặp A/B đã cắt của 4 cặp).

| `pair_id` | Loại | Địa điểm | Ảnh A / B | Phóng LANCZOS (720p / 1080p / 4K) |
|---|---|---|---|---|
| `school_standard` | standard | Tòa F, Trường ĐH Khoa học Tự nhiên – ĐHQG-HCM, cơ sở 2 | 1920×1080 / 1429×804 | không / có / có |
| `building_standard` | standard | VNG Campus | 1244×700 / 1296×729 | có / có / có |
| `river_standard` | standard | Cầu Phú Mỹ nhìn từ VNG Campus | 1920×1080 / 1934×1088 | không / không / có |
| `night_challenging` | challenging | Ký túc xá ĐHQG-HCM khu B | 3840×2160 / 3840×2160 | không / không / không |

Nhóm tự chụp cả bốn cặp. A và B lấy từ hai lần quét panorama khác nhau; riêng `school_standard` là hai ảnh chụp riêng. Ảnh panorama đã được điện thoại chiếu lên mặt trụ, vì vậy quan hệ A–B của các cặp panorama gần một phép tịnh tiến.

| Cột bắt buộc của `pairs.csv` | Ý nghĩa |
|---|---|
| `pair_id` | Duy nhất; chữ, số, `_`, `-` |
| `site` | Nhãn nhóm cảnh, dùng cho ràng buộc số site |
| `pair_type` | `standard` hoặc `challenging` |
| `a`, `b` | Đường dẫn ảnh trái/phải, tính từ `dataset/` |
| `source` | Nguồn ảnh |

Ràng buộc: ít nhất 4 cặp; cặp `standard` thuộc ít nhất 3 `site`; ít nhất một cặp `challenging`. `src/make_crops.py` cắt ảnh gốc trong `dataset/raw/originals/` thành các cặp 16:9 và ghi `dataset/CROPS.txt`; cặp `night` đã được cắt sẵn 3840×2160 và dùng toàn ảnh làm khung. Helper cắt giữa và resize mỗi cặp về 1280×720, 1920×1080 và 3840×2160 trong `dataset/final/<pair_id>/<mức>/{a,b}.ppm`; mức lớn hơn ảnh gốc được phóng và đánh dấu `upscaled`. Notebook in bảng cặp ảnh và bảng `upscaled` từ `pairs.csv`.

## Phiên bản

| Version | Nội dung (mỗi bản giữ mọi tối ưu của bản trước) |
|---|---|
| V0 | Một luồng CPU, mẫu số speedup |
| V1 | Cả sáu stage trên GPU, kernel global memory, sort bằng Thrust |
| V2 | Gom corner hợp lệ trước sort |
| V3 | Harris (P2) cộng bằng int32 chính xác thay FP64 |
| V4 | Render panorama (P6) bằng FP32 thay FP64 |
| V5 | Workspace bền qua các lần gọi: arena thiết bị, vùng tạm Thrust, panorama thiết bị và output pinned (`cudaMallocHost`); các lượt sau lần đầu không cấp phát; output giống V4 từng byte |
| V6 | Descriptor (P3) một warp mỗi keypoint: moment nguyên cộng theo warp, 256 phép so sánh gom bằng `__ballot_sync`; output giống V5 từng byte |
| V7 | P5 hợp tác: một warp chấm mỗi hypothesis, một block chọn model và refine thay `selectModel<<<1,1>>>` |

Mọi tham số thuật toán nằm trong `src/params.h` và dùng chung cho V0–V7: FAST 20, Harris k = 0,04, border 31, 8 octave scale 1,2, tối đa 2.000 keypoint/ảnh, rBRIEF 256 bit, ratio 0,8 với kiểm tra tương hỗ, 2.000 hypothesis RANSAC, ngưỡng mặc định 3 px (notebook dùng 3 px × width/800).

## Cấu trúc

```text
Group09_Final.ipynb                 # Báo cáo Final (sinh bằng src/make_final_notebook.py)
Group09_Midterm.ipynb               # Báo cáo Midterm
slides/                             # Slide Beamer
examples/campus.png                 # Ảnh thử của Midterm
src/
├── params.h                        # Final: tham số thuật toán dùng chung V0–V7
├── main.cu                         # Final + Midterm: entry point (STITCHING_FINAL chọn CLI Final)
├── pipeline.cpp / pipeline.h       # Final: CLI, V0 tuần tự, timing và metrics
├── cuda_stitching.cu               # Final: V1–V7
├── geometry.h                      # Final: DLT (chuẩn hoá / cộng AᵀA / giải), RANSAC, render chung CPU/GPU
├── orb.cpp / orb.h                 # Final + Midterm: grayscale, blur, FAST, Harris, rBRIEF
├── matching.cpp / matching.h       # Final + Midterm: Hamming 2-NN, ratio test, kiểm tra tương hỗ
├── stb_impl.cpp / common.h         # Final + Midterm: đọc/ghi PPM, PNG, JPEG
├── third_party/                    # stb_image.h, stb_image_write.h
├── final_setup.py / final_support.py # Final: bootstrap notebook; build, dữ liệu, đo, Nsight, phân tích, export
├── make_final_notebook.py          # Final: sinh Group09_Final.ipynb
├── make_crops.py                   # Final: cắt cặp ảnh 16:9 từ ảnh gốc
├── check_final.py / check_primitives.cpp # Final: kiểm tra primitive, V0–V7 so V0, lỗi CLI
├── homography.cpp/.h, warping.cpp/.h, blending.cpp/.h, v0_stitching.cpp, versions.h # Midterm
├── notebook_setup.py               # Midterm: bootstrap notebook
├── notebook_support.py             # Midterm helper; Final dùng show_images và synthetic
└── cuda_utils.cuh                  # Phát hiện nvcc lúc biên dịch
```

Build Final chỉ biên dịch `main.cu`, `cuda_stitching.cu`, `pipeline.cpp`, `stb_impl.cpp`, `orb.cpp` và `matching.cpp`. Pipeline Final chỉ dùng kiểu `warping::RgbImage` khai báo trong header; `homography`, `warping`, `blending` và `v0_stitching` thuộc build Midterm. `build/`, `dataset/`, `output/`, ZIP và Python cache được tạo khi chạy và không track trong Git.

## Slide

`slides/` chứa nguồn slide Beamer: `python slides/make_figures.py` sinh `slides/figures/` từ `output/final/`, rồi `cd slides && latexmk -xelatex main.tex`. PDF notebook và PDF slide của lần chạy cuối nằm ở [Release `final`](https://github.com/TruongQuangPhat/cuda-image-stitching/releases/tag/final).

## Tham khảo và khai báo AI

Phương pháp: Rublee et al. (ORB, 2011), Rosten & Drummond (FAST, 2006), Lowe (ratio test, 2004), Hartley & Zisserman (normalized DLT, 2004), Fischler & Bolles (RANSAC, 1981), Golub & Van Loan (Jacobi, 2013), Szeliski (warping/blending, 2022); trích tại module dùng và ở mục References của notebook. Thư viện: [NVIDIA CCCL/Thrust](https://nvidia.github.io/cccl/), [stb](https://github.com/nothings/stb) (Sean Barrett). Đo thời gian theo [CUDA asynchronous execution/events](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).

Nhóm đã dùng OpenAI Codex và Anthropic Claude để hỗ trợ phát triển code (gồm V2–V7), debugging, thiết kế kiểm tra, notebook và slide. Nhóm đã kiểm chứng kết quả và giải thích được toàn bộ code.
