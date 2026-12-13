# Chạy thí nghiệm bước 5 trên Colab (độ lệch P2–P4 V6/V7)

**Mở notebook trên Colab:** https://colab.research.google.com/github/TruongQuangPhat/cuda-image-stitching/blob/results-interim/docs/analysis/step5/step5_experiment.ipynb

Dùng cho Mục 5 của `docs/analysis/p2_p4_offset.md`. Notebook `docs/analysis/step5/step5_experiment.ipynb` chứa đúng 6 cell dưới đây, chạy bằng *Runtime → Run all*. Nếu không dùng notebook, có thể copy lần lượt từng cell vào một notebook Colab mới.

## Trước khi bắt đầu

- **Dùng một runtime vừa mở mới, GPU Tesla T4:** *Runtime → Disconnect and delete runtime*, rồi *Runtime → Change runtime type → T4 GPU* và kết nối lại.
- **Không chạy gì khác trên GPU trước cell (5).** Thí nghiệm cần ghi được giai đoạn GPU khởi động từ trạng thái nghỉ. Cell (1)–(4) không dùng GPU: cell (1) chỉ đọc thông tin qua `nvidia-smi`, cell (4) chỉ biên dịch bằng nvcc. Đừng chạy notebook Final hay bất kỳ code CUDA nào khác trong runtime này trước cell (5).
- Tag `results-interim` phải đã được push lên GitHub, vì cell (2) clone từ đó.
- Giữ tab Colab mở trong lúc cell (5) chạy, để runtime không bị ngắt vì nhàn rỗi.

## Thời gian ước tính

[SUY LUẬN, chưa đo trên Colab]

| Cell | Việc | Thời gian |
|---|---|---|
| (1) | Kiểm tra GPU | < 10 s |
| (2) | Clone và checkout | 10–30 s |
| (3) | Cài thư viện, tải và chuẩn bị dataset | 2–4 phút |
| (4) | Build nvcc | 1–3 phút |
| (5) | 360 tiến trình (120 cho mỗi mức warm-up 1, 20, 120). Mỗi tiến trình mất 2–4 s cho phần cố định (khởi tạo CUDA, 10 lượt đo, ghi PNG panorama, kiểm hash), cộng thời gian warm-up: khoảng 0.3 s với 20 lượt và 1.8–2.0 s với 120 lượt (mỗi lượt 720p ~15–17 ms) | 17–29 phút |
| (6) | Nén và tải về | < 1 phút |
| | **Tổng** | **khoảng 20–40 phút** |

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

### (5) Chạy biến thể warmups=1, 20 và 120, in tiến độ

Một lệnh chạy cả ba biến thể. Mặc định của script nay là đo xen kẽ ba mức độ phân giải (Mục 6), nên lệnh ghi rõ `--resolutions small`. Trong mỗi vòng, với từng cặp, ba mức warm-up chạy xen kẽ, và V6/V7 đổi thứ tự kiểu ABBA giữa các vòng. Nhờ vậy ba biến thể cùng chịu điều kiện máy như nhau, và vòng đầu tiên ghi được giai đoạn GPU khởi động.

- nvidia-smi được ghi mỗi 100 ms suốt thời gian chạy: clocks.sm, clocks.mem, temperature.gpu, power.draw, pstate, utilization.gpu và lý do hạ xung.
- Kết quả nằm trong `output/offset_experiment/default_w1-20-120/`.
- Khi chạy xong, script in ba bảng: (a) `corr_clock_p4`, (b) `run_order` và (c) `paired_diff`.
- Nếu muốn chạy tuần tự từng mức, dùng các lệnh đang để dạng comment trong cell, thay cho lệnh chính. Khi đó các biến thể sau chạy lúc GPU đã nóng sẵn, nên khác biệt giữa chúng bị lẫn với thời điểm chạy.

```python
# (5) 20 vòng × 3 cặp 720p × warmups {1, 20, 120} × {V6, V7} = 360 tiến trình, mỗi tiến trình 10 lượt đo.
!python3 src/offset_experiment.py --resolutions small --warmups 1 20 120 --rounds 20
# Chạy tuần tự (thay cho lệnh trên; mỗi mức ghi vào thư mục riêng default_w1, default_w20, default_w120):
# !python3 src/offset_experiment.py --resolutions small --warmups 1 --rounds 20
# !python3 src/offset_experiment.py --resolutions small --warmups 20 --rounds 20
# !python3 src/offset_experiment.py --resolutions small --warmups 120 --rounds 20
```

### (6) Nén kết quả thành offset_results.zip và tải về

ZIP gồm toàn bộ `output/offset_experiment/` trừ ảnh `panorama.png` (360 ảnh, quá nặng):

- `runs.csv`: timings từng lượt kèm mẫu GPU và tải CPU.
- `gpu_samples.csv`: log nvidia-smi.
- `cpu_samples.csv`.
- Ba bảng (a), (b), (c) và `summary.json`.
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
archive = Path("/content/offset_results.zip")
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

Gửi lại `offset_results.zip` để điền số vào Mục 5.3 của `docs/analysis/p2_p4_offset.md`.
