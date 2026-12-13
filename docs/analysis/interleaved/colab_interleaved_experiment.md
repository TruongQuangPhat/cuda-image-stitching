# Đo xen kẽ V6/V7 ở 720p, 1080p và 4K trên Colab

**Mở notebook trên Colab:** https://colab.research.google.com/github/TruongQuangPhat/cuda-image-stitching/blob/results-interim/docs/analysis/interleaved/interleaved_experiment.ipynb

Dùng cho Mục 6 của `docs/analysis/p2_p4_offset.md`. Notebook `docs/analysis/interleaved/interleaved_experiment.ipynb` chứa đúng 7 cell dưới đây (cell D là tùy chọn), chạy bằng *Runtime → Run all*. Nếu không dùng notebook, có thể copy lần lượt từng cell vào một notebook Colab mới.

## Thiết kế

- **720 tiến trình:** 20 vòng × 3 mức (720p, 1080p, 4K) × 3 cặp × 2 bản (V6, V7) × 2 mức warm-up (1, 120). Mỗi tiến trình gồm N lượt warm-up không đo và 10 lượt đo, cùng CLI và cùng Timer của notebook Final.
- **Thứ tự:**
  - Mức độ phân giải xoay vòng theo vòng: vòng 1 chạy 720p → 1080p → 4K, vòng 2 chạy 1080p → 4K → 720p, vòng 3 chạy 4K → 720p → 1080p, rồi lặp lại. Không mức nào luôn chạy đầu hay cuối phiên.
  - Trong mỗi mức, với từng cặp, warm-up 1 và 120 chạy xen kẽ. V6/V7 đổi thứ tự kiểu ABBA giữa các vòng.
- **Ghi log:** nvidia-smi được ghi mỗi 100 ms (clocks.sm, clocks.mem, temperature.gpu, power.draw, pstate, utilization.gpu, lý do hạ xung). Độ lệch UTC của máy được ghi vào `summary.json`, nên đọc log trên máy khác múi giờ vẫn đúng.
- **Kiểm output:** output của mỗi tiến trình (keypoint, match, inlier, số vòng RANSAC, H, canvas, SHA-256 panorama) được so với bản nộp, lưu ở `docs/analysis/interleaved/reference_outputs.json`.
- **Panorama:** sau mỗi tiến trình, script tính SHA-256 của `panorama.png` rồi xoá file; phép so output dùng hash. Chỉ PNG của tiến trình đầu tiên mỗi (mức, cặp, bản) được giữ, tổng 18 ảnh.
- **Chạy tiếp được:**
  - Mỗi tiến trình xong là ghi ngay `process.json` trong thư mục của nó (ghi file tạm rồi đổi tên, nên không có file dở).
  - Chạy lại cùng lệnh thì script bỏ qua các tiến trình đã có kết quả hợp lệ, và chạy phần còn lại theo đúng thứ tự thiết kế.
  - Log nvidia-smi và log CPU được ghi nối tiếp, không ghi đè. `summary.json` ghi số lần chạy lại và thời điểm từng phiên.

## Trước khi bắt đầu

- **Dùng một runtime vừa mở mới, GPU Tesla T4:** *Runtime → Disconnect and delete runtime*, rồi *Runtime → Change runtime type → T4 GPU* và kết nối lại.
- **Không chạy gì khác trên GPU trước cell (5).** Cell (1)–(4) không dùng GPU: cell (1) chỉ đọc thông tin qua `nvidia-smi`, cell (4) chỉ biên dịch bằng nvcc.
- Tag `results-interim` phải đã được push lên GitHub, vì cell (2) clone từ đó.
- Giữ tab Colab mở trong suốt cell (5), khoảng một giờ, để runtime không bị ngắt vì nhàn rỗi.
- **Nên chạy cell (D)** để sao lưu kết quả lên Google Drive. Với *Run all*, cell (D) hỏi quyền truy cập Drive sau khoảng 5 phút (sau build), nên cần có mặt để bấm cho phép. Không muốn dùng Drive thì đặt `USE_DRIVE = False` trong cell (D).
- Thư mục sao lưu trên Drive là `MyDrive/cuda-image-stitching-backup/offset_experiment/`. Nếu muốn đo lại từ đầu, hãy xoá hoặc đổi tên thư mục đó trước; nếu không, cell (D) sẽ khôi phục và cell (5) sẽ chạy tiếp từ bản cũ.

## Nếu runtime bị ngắt

1. Mở runtime mới (*Runtime → Change runtime type → T4 GPU*).
2. Chạy lại cell (1)–(4).
3. Chạy cell (D) với `USE_DRIVE = True`. Nếu `output/offset_experiment/` trong runtime mới chưa có kết quả, cell này chép bản sao lưu từ Drive về đúng chỗ. Muốn chép tay thì dùng lệnh:
   `!rsync -a --exclude '*.png' /content/drive/MyDrive/cuda-image-stitching-backup/offset_experiment/ /content/cuda-image-stitching/output/offset_experiment/`
4. Chạy lại cell (5). Script bỏ qua các tiến trình đã xong và chạy tiếp theo đúng thứ tự. Phiên mới được ghi vào `sessions.json`.

Lưu ý khi chạy tiếp:

- Bản sao lưu có thể chậm tới 5 phút. Các tiến trình xong sau lần sao lưu cuối sẽ được chạy lại.
- Sau khi chạy tiếp, GPU khởi động lại từ trạng thái nghỉ. Mỗi tiến trình ghi số phiên đã chạy nó (cột `session`), nên lúc phân tích có thể tách các tiến trình ngay sau lần chạy lại.
- Nếu source code đổi giữa hai phiên, script từ chối chạy tiếp vào cùng thư mục.

## Thời gian ước tính

[SUY LUẬN, chưa đo trên Colab] Cách tính cho cell (5):

- **Phần cố định mỗi tiến trình** (khởi tạo CUDA, đọc ảnh, đổi panorama PPM → PNG, kiểm hash):
  - 720p: ~1.0 s, suy từ thí nghiệm bước 5. Khi đó 360 tiến trình 720p mất 9.49 phút, tức 1.58 s mỗi tiến trình, với trung bình 47 warm-up × ~10.5 ms.
  - 1080p: ~1.9 s; 4K: ~5–5.5 s. Hai số này cộng thêm thời gian lưu PNG panorama: đo trên máy dev là 1.06 s cho canvas 3329×1284 và 3.33 s cho 6658×2568, rồi nhân ×1.3 cho CPU Colab.
- **Mỗi lượt chạy** (warm-up hoặc đo): E2E median của bản nộp là ~15, ~15 và ~40 ms ở 720p, 1080p và 4K. Đây là cận trên, vì ở bước 5 GPU chạy nhanh hơn: 10.5 so với 15.2 ms ở 720p.
- **Theo mức:** 720p ≈ 7 phút, 1080p ≈ 12 phút, 4K ≈ 30–35 phút. Tổng cell (5) ≈ **49–54 phút**, dưới 60 phút, nên 4K giữ đủ 20 vòng.
- **Xoá PNG không rút ngắn thời gian:** panorama vẫn phải được mã hoá PNG, vì hash so với bản nộp là hash của file PNG. Xoá file chỉ tiết kiệm đĩa: khoảng 3.6 GB còn khoảng 0.2 GB. Tính SHA-256 thêm dưới 0.1 s mỗi tiến trình (0.03 s cho PNG cỡ 4K trên máy dev).
- **Sao lưu lên Drive** mỗi 5 phút chỉ chép file nhỏ (bỏ PNG), và chạy song song với phép đo.
- Nếu muốn rút ngắn, `--rounds-large 10` chỉ chạy 4K ở 10 vòng rải đều trong phiên (tối thiểu là 10). Khi đó cell (5) còn khoảng 33–37 phút.

| Cell | Việc | Thời gian |
|---|---|---|
| (1) | Kiểm tra GPU | < 10 s |
| (2) | Clone và checkout | 10–30 s |
| (3) | Cài thư viện, tải và chuẩn bị dataset | 2–4 phút |
| (4) | Build nvcc | 1–3 phút |
| (D) | Mount Google Drive (tùy chọn; chờ bấm cho phép) | < 1 phút |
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

### (2) Clone repo và checkout tag results-interim

```python
# (2) Clone repo và checkout tag results-interim.
import subprocess
from pathlib import Path
REPO = "https://github.com/TruongQuangPhat/cuda-image-stitching"
REF = "results-interim"  # tag ghim mã nguồn dùng để tái tạo thí nghiệm
root = Path("/content/cuda-image-stitching")
if not (root / ".git").is_dir():
    subprocess.run(["git", "clone", "--depth", "1", "--branch", REF, REPO, str(root)], check=True)
else:
    subprocess.run(["git", "-C", str(root), "fetch", "--depth", "1", "--force", "origin",
                    f"refs/tags/{REF}:refs/tags/{REF}"], check=True)
    subprocess.run(["git", "-C", str(root), "checkout", "--force", "--detach", f"refs/tags/{REF}"], check=True)
%cd /content/cuda-image-stitching
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("Tag", REF, "@", commit)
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
report = start(root, REF)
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

### (D) Tùy chọn: Google Drive để sao lưu và chạy tiếp

Cell này mount Google Drive. Nếu runtime này chưa có kết quả mà Drive đã có bản sao lưu, cell chép bản đó về `output/offset_experiment/` để cell (5) chạy tiếp. Nó không chép đè khi runtime đã có kết quả.

```python
# (D) Tùy chọn: Google Drive. Đặt USE_DRIVE = False để bỏ qua (cell (5) khi đó không sao lưu).
USE_DRIVE = True
import shutil
import subprocess
RESULTS = root / "output/offset_experiment"
BACKUP = Path("/content/drive/MyDrive/cuda-image-stitching-backup/offset_experiment")
def sync(src, dst):
    """Chép src vào dst, không xoá gì ở dst, bỏ qua PNG."""
    dst.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        subprocess.run(["rsync", "-a", "--exclude", "*.png", f"{src}/", f"{dst}/"], check=True)
    else:
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.png"))
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    local = sum(1 for _ in RESULTS.rglob("process.json")) if RESULTS.is_dir() else 0
    saved = sum(1 for _ in BACKUP.rglob("process.json")) if BACKUP.is_dir() else 0
    if local == 0 and saved > 0:
        sync(BACKUP, RESULTS)
        print("Đã khôi phục", saved, "tiến trình từ", BACKUP, "- cell (5) sẽ chạy tiếp.")
    else:
        print("Runtime có", local, "tiến trình, Drive có", saved, "- không khôi phục. Sao lưu vào", BACKUP)
```

### (5) Đo xen kẽ, sao lưu mỗi 5 phút, in tiến độ

Cell này chạy cả 720 tiến trình theo thứ tự ở mục Thiết kế. Nếu đã chạy cell (D), thư mục kết quả được chép lên Drive mỗi 5 phút và chép lần cuối khi xong. Chạy lại cell này sau khi bị ngắt thì script chạy tiếp từ chỗ dừng.

Kết quả nằm trong `output/offset_experiment/default_small-medium-large_w1-120/`. Khi xong, script in:

- hiệu V7 − V6 gộp ba cặp cho P2–P6 và E2E, ở từng mức và từng mức warm-up (median, CI 95% bootstrap, IQR);
- median từng stage của V6 và V7;
- số tiến trình đo ở xung thấp;
- kết quả so output với bản nộp và số lần chạy lại.

```python
# (5) 20 vòng × {720p, 1080p, 4K} × 3 cặp × {V6, V7} × warm-up {1, 120} = 720 tiến trình, mỗi tiến trình 10 lượt đo.
import subprocess
import threading
USE_DRIVE = globals().get("USE_DRIVE", False)
cmd = ["python3", "-u", "src/offset_experiment.py", "--resolutions", "small", "medium", "large", "--warmups", "1", "120", "--rounds", "20"]
# Rút ngắn (4K chỉ ở 10 vòng rải đều): cmd += ["--rounds-large", "10"]
stop = threading.Event()
def backup_every_5_minutes():
    while not stop.wait(300):
        try:
            sync(RESULTS, BACKUP)
            print("[sao lưu lên Drive]", flush=True)
        except Exception as error:
            print("Sao lưu lỗi:", error, flush=True)
if USE_DRIVE:
    threading.Thread(target=backup_every_5_minutes, daemon=True).start()
proc = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
try:
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
finally:
    if proc.poll() is None:
        proc.terminate()  # bấm dừng cell thì dừng cả tiến trình đo; chạy lại cell này để chạy tiếp
        proc.wait()
    stop.set()
    if USE_DRIVE:
        sync(RESULTS, BACKUP)
        print("Đã chép lần cuối lên", BACKUP)
if proc.returncode:
    raise RuntimeError(f"offset_experiment.py dừng với mã {proc.returncode}; chạy lại cell (5) để chạy tiếp")
```

### (6) Nén kết quả thành results_interleaved.zip và tải về

ZIP gồm toàn bộ `output/offset_experiment/` trừ 18 ảnh `panorama.png` còn giữ (hash của mọi panorama đã nằm trong `outputs.csv` và `process.json`):

- `runs.csv`: timings từng lượt kèm mẫu GPU và tải CPU.
- `outputs.csv`: output từng tiến trình và kết quả so với bản nộp.
- `gpu_samples.csv`: log nvidia-smi. `cpu_samples.csv`.
- Các bảng `paired_diff`, `version_medians`, `low_clock`, `corr_clock_p4`, `run_order`, và `summary.json`.
- `sessions.json`: thời điểm từng phiên chạy.
- Với mỗi tiến trình: `process.json`, `metrics.json`, `measurement.json` và `run.log`.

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
