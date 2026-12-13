# Đo xen kẽ V6/V7 ở 720p, 1080p và 4K trên Colab

**Mở notebook trên Colab:** https://colab.research.google.com/github/TruongQuangPhat/cuda-image-stitching/blob/results/v6-v7-interleaved/docs/analysis/interleaved_experiment.ipynb

Dùng cho Mục 6 của `docs/analysis/p2_p4_offset.md`. Notebook `docs/analysis/interleaved_experiment.ipynb` chứa đúng 6 cell dưới đây, chạy bằng *Runtime → Run all*. Nếu không dùng notebook, có thể copy lần lượt từng cell vào một notebook Colab mới.

## Thiết kế

- **720 tiến trình:** 20 vòng × 3 mức (720p, 1080p, 4K) × 3 cặp × 2 bản (V6, V7) × 2 mức warm-up (1, 120). Mỗi tiến trình gồm N lượt warm-up không đo và 10 lượt đo, cùng CLI và cùng Timer của notebook Final.
- **Thứ tự:**
  - Mức độ phân giải xoay vòng theo vòng: vòng 1 chạy 720p → 1080p → 4K, vòng 2 chạy 1080p → 4K → 720p, vòng 3 chạy 4K → 720p → 1080p, rồi lặp lại. Không mức nào luôn chạy đầu hay cuối phiên.
  - Trong mỗi mức, với từng cặp, warm-up 1 và 120 chạy xen kẽ. V6/V7 đổi thứ tự kiểu ABBA giữa các vòng.
- **Ghi log:** nvidia-smi được ghi mỗi 100 ms (clocks.sm, clocks.mem, temperature.gpu, power.draw, pstate, utilization.gpu, lý do hạ xung). Độ lệch UTC của máy được ghi vào `summary.json`, nên đọc log trên máy khác múi giờ vẫn đúng.
- **Kiểm output:** output của mỗi tiến trình (keypoint, match, inlier, số vòng RANSAC, H, canvas, SHA-256 panorama) được so với bản nộp, lưu ở `docs/analysis/interleaved/reference_outputs.json`.

## Trước khi bắt đầu

- **Dùng một runtime vừa mở mới, GPU Tesla T4:** *Runtime → Disconnect and delete runtime*, rồi *Runtime → Change runtime type → T4 GPU* và kết nối lại.
- **Không chạy gì khác trên GPU trước cell (5).** Cell (1)–(4) không dùng GPU: cell (1) chỉ đọc thông tin qua `nvidia-smi`, cell (4) chỉ biên dịch bằng nvcc.
- Nhánh `results/v6-v7-interleaved` phải đã được push lên GitHub, vì cell (2) clone từ đó.
- Giữ tab Colab mở trong suốt cell (5), khoảng một giờ, để runtime không bị ngắt vì nhàn rỗi.

## Thời gian ước tính

[SUY LUẬN, chưa đo trên Colab] Cách tính cho cell (5):

- **Phần cố định mỗi tiến trình** (khởi tạo CUDA, đọc ảnh, đổi panorama PPM → PNG, kiểm hash):
  - 720p: ~1.0 s, suy từ thí nghiệm bước 5. Khi đó 360 tiến trình 720p mất 9.49 phút, tức 1.58 s mỗi tiến trình, với trung bình 47 warm-up × ~10.5 ms.
  - 1080p: ~1.9 s; 4K: ~5–5.5 s. Hai số này cộng thêm thời gian lưu PNG panorama: đo trên máy dev là 1.06 s cho canvas 3329×1284 và 3.33 s cho 6658×2568, rồi nhân ×1.3 cho CPU Colab.
- **Mỗi lượt chạy** (warm-up hoặc đo): E2E median của bản nộp là ~15, ~15 và ~40 ms ở 720p, 1080p và 4K. Đây là cận trên, vì ở bước 5 GPU chạy nhanh hơn: 10.5 so với 15.2 ms ở 720p.
- **Theo mức:** 720p ≈ 7 phút, 1080p ≈ 12 phút, 4K ≈ 30–35 phút. Tổng cell (5) ≈ **49–54 phút**, dưới 60 phút, nên 4K giữ đủ 20 vòng.
- Nếu muốn rút ngắn, `--rounds-large 10` chỉ chạy 4K ở 10 vòng rải đều trong phiên (tối thiểu là 10). Khi đó cell (5) còn khoảng 33–37 phút.

| Cell | Việc | Thời gian |
|---|---|---|
| (1) | Kiểm tra GPU | < 10 s |
| (2) | Clone và checkout | 10–30 s |
| (3) | Cài thư viện, tải và chuẩn bị dataset | 2–4 phút |
| (4) | Build nvcc | 1–3 phút |
| (5) | 720 tiến trình | 49–54 phút |
| (6) | Nén và tải về | < 1 phút |
| | **Tổng** | **khoảng 55–65 phút** |

Cell (5) in ra tiến độ sau mỗi tiến trình, kèm thời gian còn lại ước tính theo tốc độ thực tế.

---

### (1) Kiểm tra GPU, dừng nếu không phải Tesla T4

```python
# (1) Chỉ đọc thông tin GPU qua nvidia-smi, không tạo CUDA context.
import subprocess
query = "name,driver_version,pstate,clocks.sm,clocks.max.sm,temperature.gpu,power.draw"
gpu = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv"], capture_output=True, text=True)
print(gpu.stdout or gpu.stderr)
if gpu.returncode != 0 or "Tesla T4" not in gpu.stdout:
    raise RuntimeError("Cần runtime GPU Tesla T4 (Runtime → Change runtime type → T4 GPU). Dừng tại đây.")
```

### (2) Clone repo và checkout nhánh results/v6-v7-interleaved

```python
# (2) Clone repo và checkout nhánh kết quả.
import subprocess
from pathlib import Path
REPO = "https://github.com/TruongQuangPhat/cuda-image-stitching"
BRANCH = "results/v6-v7-interleaved"
root = Path("/content/cuda-image-stitching")
if not (root / ".git").is_dir():
    subprocess.run(["git", "clone", "--branch", BRANCH, "--single-branch", REPO, str(root)], check=True)
else:
    subprocess.run(["git", "-C", str(root), "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", str(root), "checkout", "--force", "-B", BRANCH, "FETCH_HEAD"], check=True)
%cd /content/cuda-image-stitching
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("Nhánh", BRANCH, "@", commit)
```

### (3) Chuẩn bị dataset giống notebook Final

Cell này dùng đúng các hàm của notebook Final: `final_setup.start` cài thư viện và nạp `final_support`; `prepare_dataset` tải `Group09_Dataset.zip` từ Release `final`, kiểm SHA-256, rồi cắt và resize ra 720p, 1080p và 4K. Nếu đã upload `Group09_Dataset.zip` vào `/content`, file đó được ưu tiên.

```python
# (3) Thư viện và dataset, cùng hàm với notebook Final.
import sys
import pandas as pd
sys.path.insert(0, str(root / "src"))
for name in ("final_setup", "final_support"):
    sys.modules.pop(name, None)
from final_setup import start
report = start(root, BRANCH)
# prepare_dataset() bổ sung hash input vào output/final/environment.json.
# Trong notebook, file này do cell setup (có build) tạo ra; ở đây build để sang cell (4), nên tạo file rỗng trước.
env = report.OUT / "environment.json"
if not env.is_file():
    env.write_text("{}", encoding="utf-8")
report.prepare_dataset()
inputs = pd.read_csv(report.OUT / "inputs.csv")
print(inputs[inputs.resolution == "small"][["pair_id", "width", "height", "a", "b"]].to_string(index=False))
```

### (4) Build

Cell này gọi `Runner.build()`, đúng hàm mà cờ `--build` của `src/offset_experiment.py` gọi, nên kết quả giống nhau. Build tách riêng để cell (5) chỉ còn phần đo. Build dùng nvcc và không chạy gì trên GPU.

```python
# (4) Build nvcc (tương đương: python3 src/offset_experiment.py --build ...).
command = report.runner.build()
print(" ".join(command))
print(open("build/final_build_hashes.json").read()[:400])
```

### (5) Đo xen kẽ, in tiến độ

Một lệnh chạy cả 720 tiến trình theo thứ tự ở mục Thiết kế. Kết quả nằm trong `output/offset_experiment/default_small-medium-large_w1-120/`. Khi chạy xong, script in:

- hiệu V7 − V6 gộp ba cặp cho P2–P6 và E2E, ở từng mức và từng mức warm-up (median, CI 95% bootstrap, IQR);
- median từng stage của V6 và V7;
- số tiến trình đo ở xung thấp;
- kết quả so output với bản nộp.

```python
# (5) 20 vòng × {720p, 1080p, 4K} × 3 cặp × {V6, V7} × warm-up {1, 120} = 720 tiến trình, mỗi tiến trình 10 lượt đo.
!python3 src/offset_experiment.py --resolutions small medium large --warmups 1 120 --rounds 20
# Rút ngắn (4K chỉ ở 10 vòng rải đều), thay cho lệnh trên:
# !python3 src/offset_experiment.py --resolutions small medium large --warmups 1 120 --rounds 20 --rounds-large 10
```

### (6) Nén kết quả thành results_interleaved.zip và tải về

ZIP gồm toàn bộ `output/offset_experiment/` trừ ảnh `panorama.png` (720 ảnh, quá nặng; hash của chúng đã nằm trong `outputs.csv` và `measurement.json`):

- `runs.csv`: timings từng lượt kèm mẫu GPU và tải CPU.
- `outputs.csv`: output từng tiến trình và kết quả so với bản nộp.
- `gpu_samples.csv`: log nvidia-smi. `cpu_samples.csv`.
- Các bảng `paired_diff`, `version_medians`, `low_clock`, `corr_clock_p4`, `run_order`, và `summary.json`.
- Với mỗi tiến trình: `metrics.json`, `measurement.json` và `run.log`.

ZIP còn kèm `inputs.csv`, `environment.json`, thông tin build, `nvidia-smi -q` lúc kết thúc, và commit.

```python
# (6) Nén và tải về.
import subprocess
import zipfile
from google.colab import files
experiment = root / "output/offset_experiment"
(experiment / "nvidia_smi_q.txt").write_text(subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True).stdout)
extra = [root / "output/final/inputs.csv", root / "output/final/environment.json",
         root / "build/final_build.json", root / "build/final_build_hashes.json", root / "build/final_build.log"]
archive = Path("/content/results_interleaved.zip")
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(experiment.rglob("*")):
        if path.is_file() and path.suffix != ".png":
            bundle.write(path, path.relative_to(root))
    for path in extra:
        if path.is_file():
            bundle.write(path, path.relative_to(root))
    bundle.writestr("commit.txt", commit)
print(archive, round(archive.stat().st_size / 1e6, 1), "MB")
files.download(str(archive))
```

Gửi lại `results_interleaved.zip` để phân tích bằng `python3 src/analyze_interleaved.py` và viết Mục 6 của `docs/analysis/p2_p4_offset.md`.
