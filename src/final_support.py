"""Build, dataset, experiments, profiling and report export for Group09_Final.ipynb.

Numerical algorithms stay in C++/CUDA; this module only runs the CLI, checks outputs and prints tables.

Giao thức đo (đo lại V0–V7): V1–V7 chạy WARMUPS_GPU = 120 lượt không đo rồi RUNS lượt đo trong cùng tiến trình; V0 chạy CPU
nên giữ 1 warm-up. Lý do: với 1 warm-up một phần tiến trình GPU đo khi xung SM chưa lên tối đa, với 120 warm-up không còn
tiến trình nào như vậy (docs/analysis/step5/ — thí nghiệm warm-up 1/20/120 ở 720p; docs/analysis/interleaved/ — đo xen kẽ
V6/V7 ở 720p, 1080p, 4K; tổng hợp ở docs/analysis/p2_p4_offset.md, Mục 5–6). Nsight cũng chạy 120 warm-up và chỉ ghi RUNS
lượt đo (CLI gọi cudaProfilerStart/Stop quanh vòng đo). nvidia-smi ghi xung SM và cờ lý do hạ xung suốt notebook
(gpu_log.csv) để clock_check() ghép với từng lượt đo. Mỗi cấu hình ghi kết quả ngay khi xong; chạy lại bỏ qua cấu hình đã
có kết quả hợp lệ và từ chối chạy tiếp khi source hoặc GPU khác phiên trước.
"""
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from html import escape
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from IPython import get_ipython
from IPython.display import HTML, display
from IPython.display import Image as PngImage

# Bảng màu pastel dùng chung cho mọi biểu đồ của báo cáo.
VERSION_COLORS = {0: "#B0B7C3", 1: "#87CEEB", 2: "#A8D5BA", 3: "#F7C59F",
                  4: "#C3B1E1", 5: "#F4A7B9", 6: "#9AD1D4", 7: "#FFD8A8"}
# Breakdown: P1–P6 dải xanh/xanh lá nhạt sáng dần theo stage; transfer cam/đào nhạt; phần ngoài kernel xám nhạt.
PART_COLORS = {"p1_ms": "#6BAED6", "p2_ms": "#82BFDC", "p3_ms": "#8FCFCB", "p4_ms": "#A3DBBE",
               "p5_ms": "#BDE5B5", "p6_ms": "#D6F0C8", "h2d_ms": "#F9B58A", "d2h_ms": "#FCD5B5",
               "device_alloc_ms": "#C4C8CE", "host_output_ms": "#D5D8DD", "overhead_other_ms": "#E6E8EB"}
PART_LABELS = {"p1_ms": "P1 Tiền xử lý", "p2_ms": "P2 Keypoint", "p3_ms": "P3 Descriptor", "p4_ms": "P4 Matching",
               "p5_ms": "P5 RANSAC", "p6_ms": "P6 Warp+blend", "h2d_ms": "H2D", "d2h_ms": "D2H",
               "device_alloc_ms": "Cấp phát GPU", "host_output_ms": "Output phía host", "overhead_other_ms": "Overhead khác"}
BAR_STYLE = {"edgecolor": "white", "linewidth": 0.6}
MIN_PART_MS = 0.01  # thành phần breakdown nhỏ hơn ngưỡng này ở mọi mức không vẽ
# Mục 8: |∇| theo sai phân trung tâm trên ảnh xám 0–255; tăng sáng chỉ để hiển thị ảnh đêm.
GRADIENT_THRESHOLD = 10
DISPLAY_GAIN = 4.0
KEYPOINT_QUOTA = 2000
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output/final"
SIZES = {"small": (1280, 720), "medium": (1920, 1080), "large": (3840, 2160)}
LABELS = {"small": "720p", "medium": "1080p", "large": "4K"}
# Mỗi bản giữ mọi tối ưu của bản trước và thêm đúng một ý.
VERSIONS = {0: "V0 — Tuần tự", 1: "V1 — CUDA cơ bản", 2: "V2 — Gom corner trước sort",
            3: "V3 — Harris tổng số nguyên", 4: "V4 — Render FP32",
            5: "V5 — Workspace bền (arena, panorama, output pinned)", 6: "V6 — Descriptor một warp mỗi keypoint",
            7: "V7 — P5 hợp tác (warp chấm, block chọn và refine)"}
GPU_VERSIONS = [v for v in VERSIONS if v]
STAGES = [f"p{i}_ms" for i in range(1, 7)]
# overhead_ms = E2E ngoài mọi stage event và transfer, tách thành cudaMalloc (device_alloc_ms),
# cấp phát + khởi tạo vector panorama phía host (host_output_ms) và phần còn lại (overhead_other_ms).
OVERHEAD_PARTS = ["device_alloc_ms", "host_output_ms", "overhead_other_ms"]
PARTS = STAGES + ["h2d_ms", "d2h_ms"] + OVERHEAD_PARTS
# Cột gộp: alloc_path_ms = đường cấp phát và output phía host mà V5 nhắm tới.
COMPOSITE = {"overhead_ms": OVERHEAD_PARTS, "alloc_path_ms": ["device_alloc_ms", "host_output_ms", "d2h_ms"]}
TARGET_STAGE = {2: "p2_ms", 3: "p2_ms", 4: "p6_ms", 5: "alloc_path_ms", 6: "p3_ms", 7: "p5_ms"}
SORT_GROUP = "Thrust sort (mọi kernel sort)"
ALLOC_GROUP = "cudaMalloc/cudaFree"
# Thành phần mỗi bản nhắm tới, kiểm bằng trace Nsight của bản trước ở độ phân giải ASSUME_SIZE.
TARGETS = {2: {"what": "sort Thrust trong P2", "kernel": SORT_GROUP},
           3: {"what": "kernel harrisNms (P2)", "kernel": "harrisNms"},
           4: {"what": "kernel render (P6)", "kernel": "render"},
           5: {"what": "đường cấp phát và output phía host (device_alloc + host_output + d2h)", "composite": "alloc_path_ms"},
           6: {"what": "kernel describe (P3)", "kernel": "describe"},
           7: {"what": "kernel selectModel<<<1,1>>> (P5)", "kernel": "selectModel", "stage_kernels": ("hypotheses", "selectModel")}}
ASSUME_SIZE = {2: "large", 3: "large", 4: "large", 5: "large", 6: "small", 7: "small"}
# Nsight: cặp chuẩn đầu tiên ở 4K cho mọi bản GPU, thêm 720p cho V5–V7.
PROFILE_SIZES = {v: ("large", "small") if v >= 5 else ("large",) for v in GPU_VERSIONS}
# V5 chỉ đổi nơi lấy bộ nhớ (workspace bền, output pinned), V6 chỉ đổi cách chia việc của describe:
# output giống hệt bản trước từng byte.
IDENTICAL_TO = {5: 4, 6: 5}
RUNS = 10
WARMUPS_GPU = 120  # lý do: docstring của module
GPU_LOG = "gpu_log.csv"
BACKUP_EVERY_S = 300
BACKUP_MAX_PNG = 10 * 2**20  # backup bỏ PNG lớn hơn mức này; panorama của dataset nhỏ hơn 5 MB


def warmups_of(version):
    return WARMUPS_GPU if version else 1
# Ngưỡng RANSAC = THRESHOLD_PX × width / REFERENCE_WIDTH (params::kThresholdPx là mặc định của CLI).
THRESHOLD_PX = 3.0
REFERENCE_WIDTH = 800


def threshold(width):
    return THRESHOLD_PX * width / REFERENCE_WIDTH
DATASET_ZIP = "Group09_Dataset.zip"
# Dataset của nhóm trên GitHub Release `final`; đổi dataset thì thay URL và SHA-256 này.
DATASET_URL = "https://github.com/TruongQuangPhat/cuda-image-stitching/releases/download/final/Group09_Dataset.zip"
DATASET_HASH = "67a8c15462727cc7f18e190d541fdba1c7c704534ae9bd5266c4427a52e65cc5"
SESSION = str(uuid.uuid4())
NSYS = os.environ.get("STITCH_NSYS", "nsys")
SOURCE_REF = None
pd.options.display.float_format = lambda value: f"{value:.4g}"
pd.options.display.max_colwidth = None


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def sources(root=None):
    root = Path(root) if root is not None else ROOT
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted((root / "src").glob("*.*")) if p.is_file()}


def extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("ZIP lỗi CRC")
        for entry in bundle.infolist():
            path = (destination / entry.filename).resolve()
            if not path.is_relative_to(destination) or ((entry.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError("ZIP chứa đường dẫn không an toàn")
            if not entry.filename.startswith("dataset/") and entry.filename not in ("README.txt", "DATASET_SHA256.json"):
                raise ValueError("ZIP dataset chỉ được chứa dataset/ và metadata nguồn")
        bundle.extractall(destination, members=[e for e in bundle.infolist() if e.filename.startswith("dataset/")])


class Runner:
    def __init__(self, root=ROOT, distro="Ubuntu-24.04"):
        self.root = Path(root).resolve()
        self.prefix = []
        if os.name == "nt":
            linux = "/mnt/" + self.root.drive[0].lower() + self.root.as_posix()[2:]
            self.prefix = ["wsl", "-d", distro, "--cd", linux, "--"]

    def command(self, args, log=None):
        result = subprocess.run(self.prefix + list(map(str, args)), cwd=self.root, capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            Path(log).write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(result.stdout[-2000:] + result.stderr[-6000:])
        return result.stdout

    def build(self, gpu=True):
        (self.root / "build").mkdir(exist_ok=True)
        # Final translation units only; homography/warping/blending/v0_stitching belong to the Midterm build.
        files = ["main.cu", "pipeline.cpp", "stb_impl.cpp", "orb.cpp", "matching.cpp"]
        flags = ["-std=c++17", "-O2", "-Isrc", "-DSTITCHING_FINAL", "-DSTITCHING_NO_MAIN"]
        if gpu:
            compiler = os.environ.get("STITCH_NVCC", "nvcc")
            flags += ["--fmad=false", "-Xcompiler=-Wall,-Wextra,-ffp-contract=off", "-DSTITCHING_CUDA"]
            if "/" in compiler:
                flags += ["-L" + str(PurePosixPath(compiler).parent.parent / "lib")]
            files.insert(1, "cuda_stitching.cu")
        else:
            compiler = "g++"
            flags += ["-Wall", "-Wextra", "-Wpedantic", "-Werror", "-ffp-contract=off", "-x", "c++"]
        command = [compiler, *flags, *("src/" + name for name in files), "-o", "build/stitch"]
        snapshot = sources(self.root)
        self.command(command, self.root / "build/final_build.log")
        if snapshot != sources(self.root):
            raise RuntimeError("Source thay đổi trong lúc build; cần build lại")
        (self.root / "build/final_build.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        build = {"source_sha256": snapshot, "binary_sha256": digest(self.root / "build/stitch")}
        (self.root / "build/final_build_hashes.json").write_text(json.dumps(build, indent=2), encoding="utf-8")
        return command

    def pair(self, a, b, folder, version, runs=RUNS, threshold=3.0, trace=False, warmups=1):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        relative = lambda p: Path(p).resolve().relative_to(self.root).as_posix()
        metrics = folder / "metrics.json"
        for stale in (metrics, folder / "measurement.json", folder / "trace.json", folder / "panorama.ppm", folder / "panorama.png"):
            stale.unlink(missing_ok=True)
        args = ["./build/stitch", relative(a), relative(b), relative(folder / "panorama.ppm"),
                "--version", version, "--runs", runs, "--metrics", relative(metrics), "--threshold", threshold]
        if trace:
            args += ["--trace", relative(folder / "trace.json")]
        if warmups != 1:  # mặc định giữ nguyên lệnh đã chạy cho số liệu nộp
            args += ["--warmups", warmups]
        build = json.loads((self.root / "build/final_build_hashes.json").read_text(encoding="utf-8"))
        def current_hashes():
            return {"source_sha256": sources(self.root), "binary_sha256": digest(self.root / "build/stitch")}
        inputs = [{"path": relative(path), "sha256": digest(path)} for path in (a, b)]
        if build != current_hashes():
            raise ValueError("Source hoặc binary đã đổi sau build; cần build lại")
        t0 = time.time()
        self.command(args, folder / "run.log")
        t1 = time.time()
        if build != current_hashes() or any(entry["sha256"] != digest(self.root / entry["path"]) for entry in inputs):
            raise ValueError("Source, binary hoặc input đã đổi trong lúc đo")
        result = json.loads(metrics.read_text(encoding="utf-8"))
        expected_columns = [*STAGES, "kernel_ms", "h2d_ms", "d2h_ms", "e2e_ms", "device_alloc_ms", "host_output_ms"]
        if (not result.get("success") or result.get("version") != version or result.get("runs") != runs
                or result.get("warmups") != warmups or len(result.get("timings", [])) != runs
                or result.get("timing_columns") != expected_columns
                or not np.isclose(result.get("threshold_px", np.nan), threshold, rtol=0, atol=1e-12)):
            raise ValueError("Metrics không khớp version/runs/threshold hoặc timing schema của lệnh đã chạy")
        values = np.asarray(result["timings"], dtype=float)
        if values.shape != (runs, len(expected_columns)) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Metrics chứa timing thiếu, âm hoặc không hữu hạn")
        with Image.open(b) as image:
            if (result.get("input_width"), result.get("input_height")) != image.size:
                raise ValueError("Kích thước input trong metrics không khớp ảnh B")
        t_end = (folder / "panorama.ppm").stat().st_mtime  # CLI ghi panorama ngay sau lượt đo cuối
        with Image.open(folder / "panorama.ppm") as image:
            if image.size != (result.get("canvas_width"), result.get("canvas_height")):
                raise ValueError("Kích thước panorama không khớp metrics")
            image.save(folder / "panorama.png")
        (folder / "panorama.ppm").unlink()  # lossless PNG kept; raw 4K PPMs (~80 MB each) would fill the disk
        artifacts = ["metrics.json", "panorama.png", *(["trace.json"] if trace else [])]
        measurement = {"schema": "stitch-measurement-v2", "session": SESSION, "version": version,
                       "runs": runs, "warmups": warmups, "threshold_px": threshold, "gpu": result["environment"]["gpu"],
                       "t0": t0, "t1": t1, "t_end": t_end,
                       "inputs": inputs, **build,
                       "output_sha256": {name: digest(folder / name) for name in artifacts}}
        (folder / "measurement.json").write_text(json.dumps(measurement, ensure_ascii=False, indent=2), encoding="utf-8")
        return result


runner = Runner()


def initialize(root, source_ref=None):
    global ROOT, OUT, runner, report, SOURCE_REF
    ROOT = Path(root).resolve()
    OUT = ROOT / "output/final"
    OUT.mkdir(parents=True, exist_ok=True)
    runner = Runner(ROOT)
    SOURCE_REF = source_ref
    report = json.loads((ROOT / "Group09_Final.ipynb").read_text(encoding="utf-8"))
    for cell in report["cells"]:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)


def run(cell_id, action):
    with capture_output() as captured:
        try:
            action()
        except Exception:
            captured.show()
            raise
    captured.show()
    shell = get_ipython()
    cell = next(c for c in report["cells"] if c.get("id") == cell_id)
    source = shell.history_manager.input_hist_raw[-1]
    if cell_id not in source:
        raise RuntimeError("Không xác định được cell đang chạy")
    outputs = [{"output_type": "stream", "name": name, "text": value}
               for name, value in (("stdout", captured.stdout), ("stderr", captured.stderr)) if value]
    for output in captured.outputs:
        data = {k: v for k, v in output.data.items() if k != "application/vnd.jupyter.widget-view+json"}
        if data:
            outputs.append({"output_type": "display_data", "data": data, "metadata": output.metadata})
    cell.update(source=source, execution_count=shell.execution_count, outputs=outputs)
    if cell_id == "export":
        export()


def source_commit():
    """Commit đang build (HEAD của checkout tại SOURCE_REF)."""
    try:
        return runner.command(["git", "rev-parse", "HEAD"]).strip()
    except RuntimeError:
        return None


GPU_SAMPLER = None
BACKUP = {"folder": None, "copied": {}, "copies": 0, "error": None}


def setup(backup=None):
    """Build, ghi môi trường và bắt đầu ghi nvidia-smi vào output/final/gpu_log.csv.

    backup: thư mục Drive của cell tuỳ chọn. Có kết quả của phiên trước thì chép về output/final/ trước khi kiểm tra;
    sau đó backup output/final/ mỗi BACKUP_EVERY_S giây. Kết quả cũ chỉ được dùng tiếp khi cùng source và cùng GPU."""
    global GPU_SAMPLER
    if backup:
        restored = sync(Path(backup), OUT, restore=True)
        print(f"Khôi phục {restored} file từ {backup}.")
    command = runner.build()
    commit = source_commit()
    gpu = runner.command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]).strip()
    session = {"session": SESSION, "utc": datetime.now(timezone.utc).isoformat(), "source_ref": SOURCE_REF,
               "source_commit": commit, "gpu": gpu, "utc_offset_s": time.localtime().tm_gmtoff,
               "binary_sha256": digest(ROOT / "build/stitch")}
    path = OUT / "environment.json"
    if path.is_file():
        info = json.loads(path.read_text(encoding="utf-8"))
        first = (info.get("sessions") or [{}])[0]
        changed = [name for name, old, new in (
            ("source", info.get("source_sha256"), sources()), ("GPU", str(first.get("gpu")).split(",")[0], gpu.split(",")[0]),
            ("múi giờ", first.get("utc_offset_s"), session["utc_offset_s"]),
            ("giao thức", (info.get("runs"), info.get("warmups_gpu")), (RUNS, WARMUPS_GPU))) if old != new]
        if changed:
            raise RuntimeError(f"output/final/ có kết quả của phiên trước khác phiên này về {', '.join(changed)}; không chạy tiếp. "
                               f"Phiên trước: {first.get('source_ref')} @ {first.get('source_commit')}, GPU {first.get('gpu')}. "
                               "Đo lại từ đầu: xoá output/final/ (và thư mục backup trên Drive).")
        info["sessions"].append(session)
    else:
        info = {"platform": platform.platform(), "python": sys.version, "build_command": command, "source_sha256": sources(),
                "source_ref": SOURCE_REF, "source_commit": commit, "gpu": gpu,
                "compiler": runner.command([os.environ.get("STITCH_NVCC", "nvcc"), "--version"]),
                "runs": RUNS, "warmups_v0": 1, "warmups_gpu": WARMUPS_GPU, "sessions": [session]}
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    start_gpu_log()
    if backup:
        start_backup(Path(backup))
    print("Build thành công. GPU:", gpu)
    print("Source:", SOURCE_REF, "→ commit", commit)
    print("Session:", SESSION)
    for i, s in enumerate(info["sessions"][:-1], 1):
        print(f"Chạy tiếp sau phiên {i}: {s['session']} ({s['utc']}, {s['source_ref']} @ {s['source_commit']}).")
    print(f"Mỗi cấu hình: V0 1 warm-up, V1–V7 {WARMUPS_GPU} warm-up, rồi {RUNS} lượt đo trong cùng tiến trình.")
    print(f"nvidia-smi ghi xung SM và cờ lý do hạ xung mỗi 100 ms vào output/final/{GPU_LOG}.")
    if backup:
        print(f"Backup output/final/ sang {backup} mỗi {BACKUP_EVERY_S // 60} phút (bỏ PNG > {BACKUP_MAX_PNG >> 20} MB).")


def start_gpu_log():
    """Một tiến trình nvidia-smi chạy nền, ghi nối tiếp; Run all lần nữa trong cùng runtime thay tiến trình cũ."""
    global GPU_SAMPLER
    from offset_experiment import GpuSampler
    subprocess.run(["pkill", "-f", "nvidia-smi --query-gpu=timestamp"], capture_output=True)
    GPU_SAMPLER = GpuSampler(OUT / GPU_LOG)


def sync(source, target, restore=False):
    """Chép file mới hoặc đã đổi từ source sang target qua file tạm. Khôi phục chỉ chép file chưa có ở target;
    backup bỏ PNG lớn hơn BACKUP_MAX_PNG. BACKUP["copied"] nhớ (size, mtime) của file local đã có bản ở Drive."""
    copied, count = BACKUP["copied"], 0
    if not source.is_dir():
        return 0
    for path in sorted(p for p in source.rglob("*") if p.is_file() and not p.name.endswith(".part")):
        dest = target / path.relative_to(source)
        local = dest if restore else path
        if restore and dest.exists():
            continue
        if not restore and ((path.suffix == ".png" and path.stat().st_size > BACKUP_MAX_PNG)
                            or copied.get(path) == (path.stat().st_size, path.stat().st_mtime_ns)):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        shutil.copyfile(path, part)
        os.replace(part, dest)
        copied[local] = (local.stat().st_size, local.stat().st_mtime_ns)
        count += 1
    return count


def start_backup(folder):
    for thread in threading.enumerate():  # Run all lần nữa: dừng luồng backup của module cũ
        if thread.name == "group09-backup":
            thread.halt.set()
    BACKUP["folder"] = folder

    def loop():
        while not halt.wait(BACKUP_EVERY_S):
            try:
                BACKUP["copies"] += sync(OUT, folder)
            except Exception as error:  # Drive mất kết nối: thử lại ở chu kỳ sau, báo ở finish()
                BACKUP["error"] = f"{type(error).__name__}: {error}"
    halt = threading.Event()
    thread = threading.Thread(target=loop, name="group09-backup", daemon=True)
    thread.halt = halt
    thread.start()


def download_dataset():
    """Tải Group09_Dataset.zip từ Release và kiểm SHA-256 đã ghim."""
    import urllib.request
    archive = ROOT / "dataset_download.zip"
    try:
        with urllib.request.urlopen(DATASET_URL, timeout=120) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
    except Exception as error:
        archive.unlink(missing_ok=True)
        raise FileNotFoundError(f"Không tải được dataset từ {DATASET_URL} ({error}). "
                                f"Upload {DATASET_ZIP} vào /content hoặc thư mục repo rồi chạy lại.") from None
    if digest(archive) != DATASET_HASH:
        archive.unlink()
        raise ValueError(f"Dataset tải từ Release sai SHA-256 (cần {DATASET_HASH}); kiểm tra DATASET_URL/DATASET_HASH")
    return archive


def prepare_dataset():
    folder = ROOT / "dataset"
    manifest = folder / "pairs.csv"
    # ZIP người dùng upload được ưu tiên hơn bản trên Release và hơn dataset/ đã giải nén từ trước.
    archive = next((p for p in (ROOT / DATASET_ZIP, ROOT.parent / DATASET_ZIP, Path("/content") / DATASET_ZIP) if p.is_file()), None)
    origin = "upload"
    if archive is None and not manifest.is_file():
        archive, origin = download_dataset(), "release"
    if archive is not None:
        if (folder / "final").is_dir():
            shutil.rmtree(folder / "final")  # bỏ bản resize của dataset trước
        extract(archive, ROOT)
    else:
        origin = "dataset/ có sẵn"
    if not manifest.is_file():
        raise FileNotFoundError(f"{archive.name if archive else 'dataset/'} không chứa dataset/pairs.csv")
    dataset_sha256 = digest(archive) if archive is not None else None
    print(f"Dataset: {origin}" + (f" ({archive.name}, SHA-256 {dataset_sha256})" if archive is not None else ""))
    pairs = pd.read_csv(manifest, keep_default_na=False)
    required = {"pair_id", "site", "pair_type", "a", "b", "source"}
    if not required.issubset(pairs.columns):
        raise ValueError("pairs.csv cần các cột: " + ", ".join(sorted(required)))
    assert not pairs.pair_id.duplicated().any() and len(pairs) >= 4
    assert pairs[pairs.pair_type == "standard"].site.nunique() >= 3
    assert (pairs.pair_type == "challenging").any()
    assert set(pairs.pair_type).issubset({"standard", "challenging"})
    records, sources_info = [], []
    for pair in pairs.itertuples():
        if not pair.pair_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in pair.pair_id):
            raise ValueError("pair_id chỉ dùng chữ, số, _ hoặc -")
        images = []
        hashes = []
        for name in (pair.a, pair.b):
            path = (folder / name).resolve()
            if not path.is_relative_to(folder.resolve()):
                raise ValueError("Đường dẫn ảnh phải nằm trong dataset/")
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
            images.append(image)
            hashes.append(digest(path))
        sources_info.append({"pair_id": pair.pair_id, "pair_type": pair.pair_type,
                             "ảnh A": f"{pair.a} ({images[0].width}×{images[0].height})",
                             "ảnh B": f"{pair.b} ({images[1].width}×{images[1].height})"})
        for resolution, size in SIZES.items():
            destination = folder / "final" / pair.pair_id / resolution
            destination.mkdir(parents=True, exist_ok=True)
            upscaled = False
            for side, image in zip(("a", "b"), images):
                # Fixed center crop: all resolutions preserve exactly the same field of view.
                upscaled |= image.width < size[0] or image.height < size[1]
                ImageOps.fit(image, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5)).save(destination / (side + ".ppm"))
            records.append({"pair_id": pair.pair_id, "site": pair.site, "pair_type": pair.pair_type,
                            "resolution": resolution, "width": size[0], "height": size[1],
                            "upscaled": bool(upscaled), "source": pair.source,
                            "source_a_sha256": hashes[0], "source_b_sha256": hashes[1],
                            "a": str((destination / "a.ppm").relative_to(ROOT)),
                            "b": str((destination / "b.ppm").relative_to(ROOT))})
    pd.DataFrame(records).to_csv(OUT / "inputs.csv", index=False)
    environment = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
    environment["input_sha256"] = {r[side]: digest(ROOT / r[side]) for r in records for side in ("a", "b")}
    environment["dataset_origin"], environment["dataset_sha256"] = origin, dataset_sha256
    environment["pairs_sha256"] = digest(manifest)
    (OUT / "environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Các cặp trong dataset/pairs.csv (kích thước ảnh gốc sau khi xoay theo EXIF):")
    display(pd.DataFrame(sources_info))
    levels = pd.DataFrame(records).pivot(index="pair_id", columns="resolution", values="upscaled").reindex(columns=list(SIZES))
    levels.columns = [LABELS[c] for c in levels.columns]
    print("Mức phải phóng LANCZOS vì ảnh gốc nhỏ hơn (upscaled=True):")
    display(levels.loc[[p.pair_id for p in pairs.itertuples()]])


def checked_trace(folder):
    provenance = json.loads((folder / "measurement.json").read_text(encoding="utf-8"))
    if provenance.get("schema") != "stitch-measurement-v2" or provenance.get("session") != SESSION:
        raise ValueError("Kết quả thiếu provenance của phiên đo hiện tại")
    for name in ("metrics.json", "trace.json", "panorama.png"):
        if provenance.get("output_sha256", {}).get(name) != digest(folder / name):
            raise ValueError(f"Kết quả khác hash đã lưu: {folder / name}")
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    trace = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
    if (trace.get("trace_schema") != "stitch-trace-v2"
            or any(metrics[k] != provenance[k] for k in ("version", "runs", "threshold_px"))
            or metrics["environment"]["gpu"] != provenance["gpu"]
            or not np.isfinite(metrics["H_B_to_A"]).all()):
        raise ValueError("Trace/metrics không khớp phiên bản, tham số hoặc schema đã lưu")
    for side in ("a", "b"):
        if len(trace[side]) != metrics["keypoints_" + side] or not trace["pyramid_hashes_" + side]:
            raise ValueError("Trace thiếu keypoints hoặc pyramid")
        for x, y, response, angle, octave, descriptor in trace[side]:
            if (not all(np.isfinite([x, y, response, angle])) or not 0 <= octave < len(trace["pyramid_hashes_" + side])
                    or len(descriptor) != 32 or not all(isinstance(v, int) and 0 <= v <= 255 for v in descriptor)):
                raise ValueError("Trace chứa keypoint hoặc descriptor không hợp lệ")
    matches = trace["matches"]
    if len(matches) != metrics["matches"] or not 4 <= metrics["inliers"] <= len(matches):
        raise ValueError("Trace thiếu matches hoặc số inlier sai")
    seen_a, seen_b = set(), set()
    for i, j, distance, second in matches:
        if (not 0 <= i < len(trace["a"]) or not 0 <= j < len(trace["b"])
                or i in seen_a or j in seen_b or not 0 <= distance < 0.8 * second <= 0.8 * 256):
            raise ValueError("Trace chứa match không hợp lệ hoặc không tương hỗ")
        seen_a.add(i)
        seen_b.add(j)
    return metrics, trace, provenance


def compare(reference_folder, candidate_folder, width, truth=None):
    reference_folder, candidate_folder = Path(reference_folder), Path(candidate_folder)
    ref, a, ref_run = checked_trace(reference_folder)
    cur, b, cur_run = checked_trace(candidate_folder)
    # Số lượt đo không đổi output; không bắt buộc bằng nhau.
    same = ("inputs", "threshold_px", "gpu", "source_sha256", "binary_sha256", "session")
    if (ref["version"] != 0 or cur["version"] not in GPU_VERSIONS
            or any(ref_run[key] != cur_run[key] for key in same)
            or ref["input_width"] != width or cur["input_width"] != width or ref["input_height"] != cur["input_height"]):
        raise ValueError("Không thể đối chiếu CPU/GPU khác input, tham số, binary hoặc phiên đo")
    row = {"version": cur["version"], "count_equal": all(ref[k] == cur[k] for k in ("keypoints_a", "keypoints_b", "matches", "inliers"))}
    row["grayscale_equal"] = all(a["grayscale_hash_" + s] == b["grayscale_hash_" + s] for s in ("a", "b"))
    row["pyramid_equal"] = all(a["pyramid_hashes_" + s] == b["pyramid_hashes_" + s] for s in ("a", "b"))
    row["model_equal"] = ref.get("ransac_iteration") is not None and ref.get("ransac_iteration") == cur.get("ransac_iteration")
    row["keypoint_equal"] = all(len(a[s]) == len(b[s]) and all(x[:2] == y[:2] and x[4] == y[4] for x, y in zip(a[s], b[s])) for s in ("a", "b"))
    features = [pair for s in ("a", "b") for pair in zip(a[s], b[s])]
    row["response_max_difference"] = max((abs(x[2] - y[2]) for x, y in features), default=0)
    row["angle_max_difference_rad"] = max((abs((x[3] - y[3] + np.pi) % (2 * np.pi) - np.pi) for x, y in features), default=0)
    total = sum(len(x[5]) * 8 for s in ("a", "b") for x in a[s])
    different = sum((int(u) ^ int(v)).bit_count() for s in ("a", "b") for x, y in zip(a[s], b[s]) for u, v in zip(x[5], y[5]))
    row["descriptor_bit_difference_fraction"] = different / total if total else 0
    row["match_indices_equal"] = [x[:2] for x in a["matches"]] == [x[:2] for x in b["matches"]]
    row["match_distances_equal"] = a["matches"] == b["matches"]
    h0, h1 = np.asarray(ref["H_B_to_A"]).reshape(3, 3), np.asarray(cur["H_B_to_A"]).reshape(3, 3)
    height = ref.get("input_height", width * 9 / 16)
    grid = np.array([(x, y, 1) for x in np.linspace(0, width - 1, 8) for y in np.linspace(0, height - 1, 6)]).T
    def projected(h):
        p = h @ grid
        if (np.abs(p[2]) < 1e-12).any():
            raise AssertionError("Horizon trong lưới kiểm chứng")
        return p[:2] / p[2]
    row["projection_max_px"] = float(np.linalg.norm(projected(h0) - projected(h1), axis=0).max())
    if truth is not None:
        known = projected(np.asarray(truth).reshape(3, 3))
        row["truth_max_px"] = max(float(np.linalg.norm(projected(h) - known, axis=0).max()) for h in (h0, h1))
    with Image.open(reference_folder / "panorama.png") as image:
        pixels0 = np.asarray(image)
    with Image.open(candidate_folder / "panorama.png") as image:
        pixels1 = np.asarray(image)
    row["canvas_equal"] = pixels0.shape == pixels1.shape
    if row["canvas_equal"]:
        total_error = 0
        for y in range(0, len(pixels0), 128):
            difference = np.subtract(pixels0[y:y+128], pixels1[y:y+128], dtype=np.int16)
            np.abs(difference, out=difference)
            total_error += int(difference.sum())
        row["image_mae"] = total_error / pixels0.size
    else:
        row["image_mae"] = None
    row["pass"] = not failed_criteria(row)
    return row


# Published acceptance policy, independent of measured outcomes.
# model_equal là cột thông tin: trên ảnh tổng hợp lý tưởng, khác biệt dấu phẩy động CPU/GPU đổi giả thuyết được chọn
# (cả V1 dùng selectModel tuần tự như V0), trong khi ảnh ghép vẫn giống V0 (MAE = 0).
EQUAL_KEYS = ("count_equal", "grayscale_equal", "pyramid_equal", "keypoint_equal", "match_indices_equal", "canvas_equal")
LIMITS = {"response_max_difference": 1e-7, "angle_max_difference_rad": 1e-5, "descriptor_bit_difference_fraction": 0.001,
          "projection_max_px": 1.0, "image_mae": 1.0}


def failed_criteria(row):
    """Mọi tiêu chí không đạt của một dòng so sánh, kèm giá trị đo được."""
    bad = {key: row.get(key) for key in EQUAL_KEYS if not row.get(key)}
    bad.update({key: row.get(key) for key, limit in LIMITS.items() if row.get(key) is None or not row[key] <= limit})
    if "truth_max_px" in row and not row["truth_max_px"] < 6.0:
        bad["truth_max_px"] = row["truth_max_px"]
    if "identical" in row and not row["identical"]:
        bad.update({key: row[key] for key in row if key.endswith("_identical") or key == "identical_reason"})
    return bad


def report_failures(rows, label):
    """In đầy đủ từng dòng FAIL: case/cặp, version và mọi cột không đạt (không để pandas cắt cột)."""
    lines = []
    for row in rows:
        bad = failed_criteria(row) if "count_equal" in row else {"reason": row.get("reason")}
        if bad:
            where = row.get("case") or f"{row.get('pair_id')}/{LABELS.get(row.get('resolution'), row.get('resolution'))}"
            lines.append(f"FAIL {label} {where} V{row.get('version')}: " + ", ".join(f"{k}={v}" for k, v in bad.items()))
    for line in lines:
        print(line)
    return lines


def identical(reference_folder, candidate_folder):
    """So output của hai version phải giống hệt: pixel panorama, H/counts trong metrics và toàn bộ trace."""
    reference_folder, candidate_folder = Path(reference_folder), Path(candidate_folder)
    folders = (reference_folder, candidate_folder)
    if not all((f / name).is_file() for f in folders for name in ("metrics.json", "trace.json", "panorama.png")):
        return {"identical": False, "identical_reason": "Thiếu output của bản đối chiếu"}
    ref, cur = (json.loads((f / "metrics.json").read_text(encoding="utf-8")) for f in folders)
    keys = ("keypoints_a", "keypoints_b", "matches", "inliers", "mean_reprojection_px", "canvas_width", "canvas_height", "H_B_to_A")
    row = {"metrics_identical": all(ref[k] == cur[k] for k in keys),
           "trace_identical": (reference_folder / "trace.json").read_bytes() == (candidate_folder / "trace.json").read_bytes()}
    with Image.open(reference_folder / "panorama.png") as a, Image.open(candidate_folder / "panorama.png") as b:
        row["pixels_identical"] = a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes()
    row["identical"] = all(row.values())
    return row


def correctness():
    from notebook_support import synthetic
    fixture = OUT / "correctness"
    # Reuse the Midterm generator; its legacy CLI is not needed to create fixtures.
    class Fixtures:
        def __init__(self):
            self.paths = []
        def pair(self, a, b, folder, truth=None, **kwargs):
            self.paths.append((a, b, folder, truth))
            runner.pair(a, b, Path(folder) / "v0", 0, runs=1, trace=True)
            data = json.loads((Path(folder) / "v0/metrics.json").read_text())
            h = np.loadtxt(truth).reshape(3, 3)
            matrix = np.array(data["H_B_to_A"]).reshape(3, 3)
            grid = np.array([(x, y, 1) for x in np.linspace(0, 399, 8) for y in np.linspace(0, 299, 6)]).T
            p, q = h @ grid, matrix @ grid
            error = np.linalg.norm(p[:2] / p[2] - q[:2] / q[2], axis=0)
            Image.open(Path(folder) / "v0/panorama.png").save(Path(folder) / "panorama.ppm")
            return {"holdout_mean_error_px": float(error.mean()), "holdout_max_error_px": float(error.max())}
    fixtures = Fixtures()
    synthetic(fixtures, fixture)
    rows = []
    for a, b, folder, truth in fixtures.paths:
        for version in GPU_VERSIONS:
            runner.pair(a, b, Path(folder) / f"v{version}", version, runs=1, trace=True)
            row = compare(Path(folder) / "v0", Path(folder) / f"v{version}", 400, np.loadtxt(truth).reshape(3, 3))
            if version in IDENTICAL_TO:
                row.update(identical(Path(folder) / f"v{IDENTICAL_TO[version]}", Path(folder) / f"v{version}"))
                row["pass"] = not failed_criteria(row)
            rows.append({"case": Path(folder).name, **row})
    pd.DataFrame(rows).to_csv(OUT / "correctness.csv", index=False)
    failures = report_failures(rows, "correctness")
    assert not failures, f"Correctness chưa đạt ({len(failures)} dòng); không dùng speedup để kết luận"
    table = pd.DataFrame(rows)
    print(SUMMARY)
    print(f"- V1–V{max(VERSIONS)} đạt mọi tiêu chí: {table.case.nunique()} case, {len(table)} dòng so sánh.")
    print(f"- Holdout lớn nhất {table.truth_max_px.max():.2f} px; MAE lớn nhất so V0 {table.image_mae.max():.2f}.")
    with pd.option_context("display.max_columns", None, "display.width", 250):
        display(table.rename(columns={"descriptor_bit_difference_fraction": "bit_diff", "projection_max_px": "H_max_px"}))


SUMMARY = "Tóm tắt số liệu"


def run_metrics(folder):
    """metrics.json của một lượt chạy (thành công hoặc thất bại), None khi chưa có."""
    path = Path(folder) / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def succeeded(folder):
    metrics = run_metrics(folder)
    return bool(metrics and metrics.get("success"))


def failure_reason(text):
    """Dòng `stitch failed: …` của CLI, bỏ tiền tố GPU để so lý do giữa các version."""
    found = re.findall(r"stitch failed: (.+)", text)
    reason = found[-1].strip() if found else text.strip().splitlines()[-1]
    return reason.removeprefix("GPU: ")


def measured(folder, version, width):
    """metrics.json của cấu hình đã đo xong và còn dùng được: cùng source, warm-up, số lượt, ngưỡng, input không đổi và
    mọi output còn nguyên hash; None nếu phải đo (lại)."""
    folder = Path(folder)
    try:
        m = json.loads((folder / "measurement.json").read_text(encoding="utf-8"))
        ok = (m.get("source_sha256") == sources() and m.get("version") == version and m.get("runs") == RUNS
              and m.get("warmups") == warmups_of(version) and m.get("threshold_px") == threshold(width)
              and all(digest(ROOT / e["path"]) == e["sha256"] for e in m["inputs"])
              and all((folder / name).is_file() and digest(folder / name) == h for name, h in m["output_sha256"].items()))
        return {**json.loads((folder / "metrics.json").read_text(encoding="utf-8")), "measurement": m} if ok else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def measure(version):
    inputs = pd.read_csv(OUT / "inputs.csv")
    records, failures, checks = [], [], []
    reused = 0
    for row in inputs.itertuples():
        folder = OUT / row.pair_id / row.resolution / f"v{version}"
        try:
            result = measured(folder, version, row.width)
            reused += result is not None
            if result is None:
                runner.pair(ROOT / row.a, ROOT / row.b, folder, version, threshold=threshold(row.width), trace=True,
                            warmups=warmups_of(version))
                result = measured(folder, version, row.width)
                assert result, f"measurement.json của {folder} không khớp lệnh vừa chạy"
            m = result["measurement"]
            for i, values in enumerate(result["timings"], 1):
                records.append({"session": m["session"], "pair_id": row.pair_id, "resolution": row.resolution,
                                "version": version, "run": i, "warmups": m["warmups"], "t_end": m["t_end"],
                                "gpu": result["environment"]["gpu"],
                                **dict(zip(result["timing_columns"], values)),
                                # E2E của lần warm-up (cùng tiến trình), giống nhau cho mọi lượt của một cấu hình.
                                "cold_e2e_ms": result.get("cold_e2e_ms"),
                                "timed_workspace_allocations": result.get("timed_workspace_allocations")})
            if version:
                ref = folder.parent / "v0"
                if succeeded(ref):
                    check = {"pair_id": row.pair_id, "resolution": row.resolution, **compare(ref, folder, row.width)}
                    if version in IDENTICAL_TO:
                        check.update(identical(folder.parent / f"v{IDENTICAL_TO[version]}", folder))
                        check["pass"] = not failed_criteria(check)
                    checks.append(check)
                else:
                    checks.append({"pair_id": row.pair_id, "resolution": row.resolution, "version": version, "pass": False,
                                   "reason": "V0 failed: cannot verify this successful GPU output"})
        except RuntimeError as error:
            failures.append({"pair_id": row.pair_id, "resolution": row.resolution, "version": version, "reason": str(error)[-1500:]})
            if version and succeeded(folder.parent / "v0"):
                print(f"V{version} thất bại ở {row.pair_id}/{LABELS[row.resolution]}: {error}")
                raise AssertionError("V0 thành công nhưng GPU thất bại; cần sửa trước khi benchmark") from error
        pd.DataFrame(records).to_csv(OUT / f"timings_v{version}.csv", index=False)
        (OUT / f"failures_v{version}.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUT / f"checks_v{version}.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    if not records:
        raise RuntimeError(f"Không cấu hình nào của V{version} chạy thành công; xem run.log")
    data = with_overhead(pd.DataFrame(records))
    summary = data.groupby(["resolution", "gpu"])[["kernel_ms", *PARTS, "e2e_ms"]].mean()
    e2e = data.groupby("resolution").e2e_ms.mean().reindex(SIZES).dropna()
    successes = data.groupby(["pair_id", "resolution"]).ngroups
    print(SUMMARY)
    print(f"- V{version} thành công {successes}/{len(inputs)} cấu hình trên {data.gpu.iloc[0]}, {warmups_of(version)} warm-up và "
          f"{RUNS} lượt đo mỗi cấu hình" + (f"; {reused} cấu hình dùng lại kết quả đã đo (cùng source)." if reused else "."))
    print("- E2E trung bình: " + ", ".join(f"{value:.2f} ms ở {LABELS[r]}" for r, value in e2e.items()) + ".")
    if checks:
        bad = report_failures(checks, f"V{version}")
        assert not bad, "Có output GPU không nhất quán V0; xem các dòng FAIL ở trên và checks_v*.json"
        same = f" và giống V{IDENTICAL_TO[version]} từng byte" if version in IDENTICAL_TO else ""
        print(f"- Output đạt tiêu chí so V0{same}.")
    for (pair, reason), group in pd.DataFrame(failures or [], columns=["pair_id", "resolution", "version", "reason"]).assign(
            reason=lambda d: d.reason.map(failure_reason)).groupby(["pair_id", "reason"], sort=False):
        print(f"- Thất bại: {pair} (" + ", ".join(LABELS[r] for r in group.resolution) + f"): {reason}.")
    print("Thời gian trung bình (ms) theo mức, mọi cặp thành công:")
    display(summary)
    if checks:
        with pd.option_context("display.max_columns", None, "display.width", 250):
            display(pd.DataFrame(checks).rename(columns={"pair_id": "Cặp", "resolution": "Mức", "version": "V",
                    "count_equal": "Counts =", "model_equal": "Model =", "grayscale_equal": "Gray =", "pyramid_equal": "Pyramid =", "keypoint_equal": "KP =",
                    "response_max_difference": "Response Δ", "angle_max_difference_rad": "Angle Δ rad",
                    "descriptor_bit_difference_fraction": "Bit Δ", "match_indices_equal": "Pair indices =",
                    "match_distances_equal": "Distances =", "projection_max_px": "H Δ px", "canvas_equal": "Canvas =",
                    "image_mae": "MAE", "identical": f"= V{IDENTICAL_TO.get(version, '')} từng byte", "pass": "Pass"}))
    if version:
        profile(version)


def with_overhead(data):
    """Tách phần E2E nằm ngoài mọi stage event và transfer.

    overhead_ms = e2e − tổng stage − h2d − d2h (với GPU tổng stage chính là kernel_ms). device_alloc_ms và
    host_output_ms đo bằng đồng hồ host trong cudaPipeline; overhead_other_ms là phần còn lại (launch, chờ, host work).
    V0 tạo vector panorama bên trong P6; host_output_ms của V0 đã nằm trong p6_ms và không tách lại.
    """
    data = data.copy()
    for column in ("device_alloc_ms", "host_output_ms"):
        if column not in data:
            data[column] = 0.0
    if "version" in data:
        data.loc[data.version == 0, "host_output_ms"] = 0.0
    data["overhead_ms"] = data.e2e_ms - data[STAGES].sum(axis=1) - data.h2d_ms - data.d2h_ms
    data["overhead_other_ms"] = data.overhead_ms - data.device_alloc_ms - data.host_output_ms
    data["alloc_path_ms"] = data[COMPOSITE["alloc_path_ms"]].sum(axis=1)
    if "cold_e2e_ms" not in data:
        data["cold_e2e_ms"] = np.nan
    return data


def mean_by_resolution(version):
    data = with_overhead(pd.read_csv(OUT / f"timings_v{version}.csv"))
    return data.groupby("resolution")[["kernel_ms", *PARTS, "overhead_ms", "alloc_path_ms", "e2e_ms", "cold_e2e_ms"]].mean().reindex(SIZES)


# ---- Nsight Systems -------------------------------------------------------------------------------

def nsys_tool():
    if runner.prefix:
        try:
            return runner.command(["which", NSYS]).strip()
        except RuntimeError:
            return None
    return shutil.which(NSYS) or next(iter(sorted(
        [*Path("/").glob("usr/local/cuda*/bin/nsys"), *Path("/").glob("opt/nvidia/nsight-systems*/*/bin/nsys")])), None)


def profile_row(resolution):
    """Cặp chuẩn đầu tiên của pairs.csv ở một độ phân giải: mọi trace của các version dùng cùng input."""
    inputs = pd.read_csv(OUT / "inputs.csv")
    rows = inputs[(inputs.pair_type == "standard") & (inputs.resolution == resolution)]
    if rows.empty:
        raise RuntimeError("Không có cặp chuẩn để profile")
    return next(rows.itertuples())


def nsys_profile(version, row, tool):
    """Một trace chỉ gồm RUNS lượt đo (WARMUPS_GPU warm-up chạy trước, ngoài vùng capture) và stats kernel/transfer/CUDA API;
    trả về manifest của lần chạy."""
    target = OUT / "profiling"
    target.mkdir(parents=True, exist_ok=True)
    relative = lambda path: Path(path).resolve().relative_to(ROOT).as_posix()
    stem = target / f"v{version}_{row.resolution}"
    # CLI gọi cudaProfilerStart/Stop quanh vòng đo: trace chỉ có RUNS lượt đo, cột "theo lượt" chia đúng cho RUNS.
    command = [NSYS, "profile", "--force-overwrite=true", "--trace=cuda,nvtx,osrt", "--capture-range=cudaProfilerApi",
               "--capture-range-end=stop", "--output",
               relative(stem), "./build/stitch", relative(ROOT / row.a), relative(ROOT / row.b),
               relative(stem.with_suffix(".ppm")), "--version", str(version), "--runs", str(RUNS),
               "--warmups", str(warmups_of(version)), "--threshold", str(threshold(row.width))]
    run = {"version": version, "resolution": row.resolution, "pair_id": row.pair_id, "command": command, "success": False,
           "runs": RUNS, "warmups": warmups_of(version), "source_sha256": sources()}
    stats = target / f"v{version}_{row.resolution}_stats.txt"
    stats.unlink(missing_ok=True)
    if not tool:
        run["reason"] = "Không tìm thấy Nsight Systems"
        print(run["reason"])
        return run
    try:
        runner.command(command, target / f"v{version}_{row.resolution}.log")
        runner.command([NSYS, "stats", "--force-export=true", "--report", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum",
                        relative(stem.with_suffix(".nsys-rep"))], stats)
        stem.with_suffix(".ppm").unlink(missing_ok=True)  # panorama already measured; saves disk
        stem.with_suffix(".sqlite").unlink(missing_ok=True)
        output = stats.read_text(encoding="utf-8")
        expected = ["harrisNms", "hypotheses", "describeWarp" if version >= 6 else "describe(",
                    *(["scoreWarps", "selectRefineBlock"] if version >= 7 else ["selectModel"]),
                    "renderFp32" if version >= 4 else "render("]
        if any(kernel not in output for kernel in expected) or "Total Time (ns)" not in output:
            raise RuntimeError("Nsight chưa thu đủ kernel events")
        renders = [count for _, _, count, name in nsys_tables(output).get("cuda_gpu_kern_sum", []) if kernel_name(name).startswith("render")]
        if renders != [RUNS]:  # render chạy đúng một lần mỗi lượt
            raise RuntimeError(f"Trace có {renders} lần render, cần đúng {RUNS} (chỉ các lượt đo)")
        run.update(success=True, stats_sha256=digest(stats))
    except RuntimeError as error:
        run["reason"] = str(error)
        print("Profiler không chạy được:", error)
    return run


def profile(version):
    """Nsight ngay sau khi đo một version, để mục của bản kế tiếp đọc được trace của bản này."""
    path = OUT / "profiling/commands.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    manifest = {"runs": RUNS, "warmups_gpu": WARMUPS_GPU, "capture": "cudaProfilerApi",
                "profiles": [p for p in manifest.get("profiles", []) if p.get("source_sha256") == sources()]}
    tool = nsys_tool()
    for resolution in PROFILE_SIZES[version]:
        row = profile_row(resolution)
        if not (OUT / row.pair_id / resolution / f"v{version}" / "measurement.json").is_file():
            print(f"Bỏ qua Nsight V{version} {LABELS[resolution]}: {row.pair_id} không chạy thành công ở mức này")
            continue
        run = next((p for p in manifest["profiles"] if profile_done(p, version, resolution)), None)
        if run is None:
            run = nsys_profile(version, row, tool)
        else:
            print(f"Nsight V{version} {LABELS[resolution]}: dùng lại trace của phiên trước (cùng source).")
        manifest["profiles"] = [p for p in manifest["profiles"]
                                if (p["version"], p.get("resolution")) != (version, resolution)] + [run]
        table = kernel_summary(version, resolution) if run["success"] else None
        if table is not None:
            print(f"Nsight V{version} — {row.pair_id}/{LABELS[resolution]}, top 5 kernel "
                  f"(trace chỉ gồm {RUNS} lượt đo, sau {warmups_of(version)} warm-up ngoài vùng capture; cột theo lượt chia cho {RUNS}):")
            display(table.head(5))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def profile_done(p, version, resolution):
    stats = OUT / f"profiling/v{version}_{resolution}_stats.txt"
    return ((p["version"], p.get("resolution")) == (version, resolution) and p["success"] and p.get("runs") == RUNS
            and p.get("warmups") == warmups_of(version) and stats.is_file() and p.get("stats_sha256") == digest(stats))


def nsys_tables(text):
    """Parse `nsys stats` text into {report: [(pct, total_ns, count, name)]}."""
    tables, current = {}, None
    for line in text.splitlines():
        found = re.search(r"\((cuda_\w+)\):", line)
        if line.strip().startswith("** ") and found:
            current = tables.setdefault(found.group(1), [])
            continue
        parts = line.split(None, 8)
        if current is not None and len(parts) == 9 and re.fullmatch(r"[\d.]+", parts[0]):
            current.append((float(parts[0]), int(parts[1].replace(",", "")), int(parts[2].replace(",", "")), parts[8].strip()))
    return tables


def kernel_name(name):
    """`stitching::<unnamed>::harrisNms(const unsigned…` -> `harrisNms`."""
    name = name.removeprefix("void ").replace("<unnamed>::", "").replace("(anonymous namespace)::", "")
    return re.split(r"[<(]", name, maxsplit=1)[0].split("::")[-1]


def nsys_table(version, resolution, report_name):
    """Một bảng của trace đã lưu: % thời gian, tổng ns, số lần (instances/calls), tên."""
    path = OUT / f"profiling/v{version}_{resolution}_stats.txt"
    if not path.is_file():
        return None
    rows = nsys_tables(path.read_text(encoding="utf-8")).get(report_name, [])
    return pd.DataFrame(rows, columns=["time_pct", "total_ns", "count", "name"])


def kernel_label(name):
    """Gộp mọi kernel sort của Thrust/CUB thành một nhóm để so thứ hạng với các kernel của nhóm."""
    if re.search("sort", name, re.I):
        return SORT_GROUP
    if "thrust" in name or "cub::" in name:
        return "Thrust khác"
    return kernel_name(name) or name[:40]


def grouped(table, key, share):
    table = table.assign(group=table.name.map(key))
    out = table.groupby("group").agg(time_pct=("time_pct", "sum"), total_ns=("total_ns", "sum"), count=("count", "sum"))
    out = out.sort_values("time_pct", ascending=False)
    out.index.name = None
    out.insert(0, "hạng", range(1, len(out) + 1))
    out[share] = out.pop("time_pct")
    out["ms / lượt"] = out.pop("total_ns") / 1e6 / RUNS  # trace chỉ có RUNS lượt đo (nsys_profile)
    out["lần gọi / lượt"] = out.pop("count") / RUNS
    return out


def kernel_summary(version, resolution):
    table = nsys_table(version, resolution, "cuda_gpu_kern_sum")
    return None if table is None or table.empty else grouped(table, kernel_label, "% thời gian kernel")


def api_summary(version, resolution):
    table = nsys_table(version, resolution, "cuda_api_sum")
    if table is None or table.empty:
        return None
    label = lambda n: ALLOC_GROUP if re.fullmatch(r"cuda(Malloc|Free)(_v\d+)?", n) else re.sub(r"_v\d+$", "", n)
    return grouped(table, label, "% thời gian CUDA API")


def assumption(k, resolution=None):
    """Thành phần Vk nhắm tới có đúng là lớn nhất trong dữ liệu của V(k-1) không (kèm số liệu)."""
    prev, target = k - 1, TARGETS[k]
    resolution = resolution or ASSUME_SIZE[k]
    row = {"V": f"V{k}", "Mục tiêu": target["what"], "Dữ liệu": f"V{prev} {LABELS[resolution]}"}
    missing = {**row, "Hạng": None, "Tỷ trọng (%)": None, "Lớn nhất": None, "Đúng giả định": None, "Chi tiết": "thiếu trace Nsight"}
    if "kernel" in target:
        table = kernel_summary(prev, resolution)
        if table is None:
            return missing
        name = target["kernel"]
        rank = int(table.loc[name, "hạng"]) if name in table.index else None
        share = float(table.loc[name, "% thời gian kernel"]) if rank else 0.0
        top = table.index[0]
        detail = f"{name}: {share:.1f}% thời gian kernel; lớn nhất: {top} {table.iloc[0]['% thời gian kernel']:.1f}%"
        holds = rank == 1
        if "stage_kernels" in target and rank:
            # V7: selectModel đứng đầu, hoặc thuộc top 2 và lớn nhất trong các kernel của P5.
            stage = table.loc[[n for n in target["stage_kernels"] if n in table.index], "% thời gian kernel"]
            holds = rank == 1 or (rank <= 2 and share >= stage.max())
            detail += "; trong P5: " + ", ".join(f"{n} {v:.1f}%" for n, v in stage.items())
    else:
        # V5: đường cấp phát + output phía host của V4 phải lớn hơn từng thành phần khác của E2E:
        # từng kernel (Nsight, ms mỗi lượt), h2d và từng stage.
        column = target["composite"]
        mean = mean_by_resolution(prev).loc[resolution]
        table = kernel_summary(prev, resolution)
        if table is None:
            return missing
        target_ms = float(mean[column])
        others = {f"kernel {n}": float(v) for n, v in table["ms / lượt"].items()}
        others.update({"h2d_ms": float(mean.h2d_ms), **{st: float(mean[st]) for st in STAGES}})
        ranked = sorted([(column, target_ms), *others.items()], key=lambda item: -item[1])
        rank, top = [n for n, _ in ranked].index(column) + 1, ranked[0][0]
        share = 100 * target_ms / float(mean.e2e_ms)
        parts = ", ".join(f"{p} {mean[p]:.2f}" for p in COMPOSITE[column])
        biggest = ", ".join(f"{n} {v:.2f}" for n, v in ranked[:6] if n != column)
        detail = f"{column} {target_ms:.2f} ms = {parts}; lớn nhất trong phần còn lại: {biggest} (ms)"
        api = api_summary(prev, resolution)
        if api is not None and ALLOC_GROUP in api.index:
            detail += f"; cudaMalloc/cudaFree {api.loc[ALLOC_GROUP, 'lần gọi / lượt']:.0f} lần gọi/lượt"
        holds = rank == 1
    return {**row, "Hạng": rank, "Tỷ trọng (%)": share, "Lớn nhất": top, "Đúng giả định": holds, "Chi tiết": detail}


def assumption_sentence(k, a):
    prev, resolution = k - 1, a["Dữ liệu"].split()[-1]
    head = f"- {a['Mục tiêu']}, V{prev} {resolution}: "
    if a["Chi tiết"] == "thiếu trace Nsight":
        return head + "thiếu trace Nsight."
    if "kernel" in TARGETS[k]:
        if a["Hạng"] is None:
            return head + "không có trong trace kernel."
        return head + f"hạng {a['Hạng']}, {a['Tỷ trọng (%)']:.1f}% thời gian kernel ({a['Chi tiết']})."
    return head + f"hạng {a['Hạng']}, {a['Tỷ trọng (%)']:.1f}% E2E ({a['Chi tiết']})."


def bottleneck(k):
    """Bằng chứng trước Vk: kết luận từ dữ liệu, rồi timing theo stage và top kernel Nsight của V(k-1)."""
    prev, stage = k - 1, TARGET_STAGE[k]
    mean = mean_by_resolution(prev)
    primary = ASSUME_SIZE[k]
    print(SUMMARY)
    for resolution in (primary, *[r for r in PROFILE_SIZES[prev] if r != primary]):
        a = assumption(k, resolution)
        print(assumption_sentence(k, a))
        if resolution == primary and a["Đúng giả định"] is False:
            print(f"- CẢNH BÁO: ở V{prev} ({LABELS[resolution]}) thành phần lớn nhất là {a['Lớn nhất']}, không phải "
                  f"{a['Mục tiêu']}.")
    shares = ", ".join(f"{100 * mean.loc[r, stage] / mean.loc[r, 'e2e_ms']:.1f}% ở {LABELS[r]}" for r in SIZES if r in mean.dropna(subset=["e2e_ms"]).index)
    print(f"- {stage}: {shares} E2E của V{prev}.")
    print(f"Bảng 1 — thời gian trung bình của V{prev} (ms), mọi cặp, {RUNS} lượt; "
          "overhead_ms = E2E − stage − h2d − d2h = device_alloc + host_output + overhead_other.")
    display(mean)
    print(f"Bảng 2 — tỷ trọng trong E2E của V{prev} (%).")
    display(100 * mean[[*PARTS, "overhead_ms"]].div(mean.e2e_ms, axis=0))
    for resolution in PROFILE_SIZES[prev]:
        table = kernel_summary(prev, resolution)
        if table is None:
            print(f"Thiếu trace Nsight V{prev} {LABELS[resolution]}.")
            continue
        print(f"Top 5 kernel Nsight của V{prev}, cặp chuẩn đầu tiên, {LABELS[resolution]}.")
        display(table.head(5))
        if k == 5:
            api = api_summary(prev, resolution)
            if api is not None:
                print(f"Top 8 lời gọi CUDA API của V{prev}, {LABELS[resolution]}.")
                display(api.head(8))


CODE = {0: [("pipeline.cpp", "PipelineResult sequential(")],
        1: [("cuda_stitching.cu", n) for n in ("__global__ void grayscale(", "__global__ void matchBasic(",
                                               "__global__ void hypotheses(", "__global__ void selectModel(",
                                               "__global__ void render(")],
        2: [("cuda_stitching.cu", "__global__ void compactCorners(")],
        3: [("cuda_stitching.cu", "__global__ void harrisNms(")],
        4: [("cuda_stitching.cu", "__device__ bool sampleF("), ("cuda_stitching.cu", "__global__ void renderFp32(")],
        5: [("cuda_stitching.cu", n) for n in ("class Arena", "class ThrustScratch", "struct ThrustAllocator",
                                               "template<class T, class Order> void sortRange(")],
        6: [("cuda_stitching.cu", "__global__ void describeWarp(")],
        7: [("cuda_stitching.cu", "__global__ void scoreWarps("),
            ("cuda_stitching.cu", "template<class T, class Op> __device__ T blockReduce("),
            ("cuda_stitching.cu", "__global__ void selectRefineBlock("), ("geometry.h", "STITCH_HD inline bool dlt(")]}


def implementation(version):
    for file, name in CODE[version]:
        text = (ROOT / "src" / file).read_text(encoding="utf-8")
        start = text.index(name)
        end = text.index("\n}", start) + 2
        display(HTML(f"<p><code>src/{file}</code></p>" + code_html(text[start:end])))


def code_html(source):
    # IPython Code emits global .output_html CSS, breaking Colab's dark theme.
    return ('<pre style="white-space:pre-wrap;overflow-wrap:anywhere;background:transparent;color:inherit">'
            '<code style="background:transparent;color:inherit">' + escape(source) + '</code></pre>')


def ratio(a, b):
    return a / b if b else math.nan


def stage_summary(version=0):
    """Stage chi phối, thời gian từng stage theo độ phân giải và panorama của cặp chuẩn đầu tiên ở 1080p."""
    mean = mean_by_resolution(version)
    print(SUMMARY)
    for resolution in SIZES:
        if resolution not in mean.dropna(subset=["e2e_ms"]).index:
            continue
        row = mean.loc[resolution]
        top = row[STAGES].idxmax()
        print(f"- {LABELS[resolution]}: E2E {row.e2e_ms:.2f} ms; lớn nhất {top} {row[top]:.2f} ms "
              f"({100 * row[top] / row.e2e_ms:.1f}%).")
    display(mean[[*STAGES, "e2e_ms"]])
    from notebook_support import show_images
    inputs = pd.read_csv(OUT / "inputs.csv")
    first = inputs[(inputs.pair_type == "standard") & (inputs.resolution == "medium")]
    if not first.empty:
        row = next(first.itertuples())
        image = OUT / row.pair_id / row.resolution / f"v{version}/panorama.png"
        if image.exists():
            show_images(f"V{version} — {row.pair_id}, {LABELS[row.resolution]}",
                        [("Ảnh A", ROOT / row.a), ("Ảnh B", ROOT / row.b), (f"Panorama V{version}", image)])


def speedup(version):
    """E2E và thời gian từng stage của một version so với V0 và bản trước, ở mọi độ phân giải."""
    current, base, previous = mean_by_resolution(version), mean_by_resolution(0), mean_by_resolution(version - 1)
    table = pd.DataFrame({"E2E V0": base.e2e_ms, f"E2E V{version - 1}": previous.e2e_ms, f"E2E V{version}": current.e2e_ms,
                          "Speedup so V0": base.e2e_ms / current.e2e_ms,
                          f"Speedup so V{version - 1}": previous.e2e_ms / current.e2e_ms})
    table.index = [LABELS[r] for r in table.index]
    stages = (base[STAGES] / current[STAGES]).rename(columns=lambda c: f"{c} ×")
    stages.index = [LABELS[r] for r in stages.index]
    print(SUMMARY)
    for label, row in table.dropna().iterrows():
        print(f"- {label}: E2E {row[f'E2E V{version}']:.2f} ms, ×{row['Speedup so V0']:.1f} so V0.")
    slowest = stages.min()
    print(f"- Speedup stage thấp nhất {slowest.idxmin()[:-2]} ×{slowest.min():.1f}; cao nhất "
          f"{stages.max().idxmax()[:-2]} ×{stages.max().max():.1f}.")
    display(table)
    print(f"Speedup từng stage của V{version} so V0.")
    display(stages)


def mean_matches():
    """Số match trung bình của V0 trên các cặp thành công, theo mức."""
    inputs = pd.read_csv(OUT / "inputs.csv")
    counts = {}
    for row in inputs.itertuples():
        metrics = run_metrics(OUT / row.pair_id / row.resolution / "v0")
        if metrics and metrics.get("success"):
            counts.setdefault(row.resolution, []).append(metrics["matches"])
    return {r: float(np.mean(counts[r])) for r in SIZES if r in counts}


def by_level(values, digits=1, unit="×"):
    """{'small': 1.23, …} → '×1.2 ở 720p, ×1.5 ở 1080p, …'."""
    def text(value):
        return f"×{value:.{digits}f}" if unit == "×" else f"{value:.{digits}f}{unit}"
    return ", ".join(f"{text(v)} ở {LABELS[r]}" for r, v in values.items())


def optimization_analysis(k):
    """Kết luận, bảng Amdahl, rồi một khuôn câu cho mỗi mức: stage mục tiêu, tỷ trọng, Amdahl, E2E đo được."""
    prev, stage = k - 1, TARGET_STAGE[k]
    frames = {v: with_overhead(pd.read_csv(OUT / f"timings_v{v}.csv")).groupby(["pair_id", "resolution"])[[*PARTS, "overhead_ms", "alloc_path_ms", "e2e_ms", "cold_e2e_ms"]].mean()
              for v in (0, prev, k)}
    common = frames[0].index.intersection(frames[prev].index).intersection(frames[k].index)
    rows, notes, stage_speed, e2e_speed = [], [], {}, {}
    for resolution in SIZES:
        keys = [key for key in common if key[1] == resolution]
        if not keys:
            continue
        before, after, base = (frames[v].loc[keys].mean() for v in (prev, k, 0))
        s, f = ratio(before[stage], after[stage]), ratio(before[stage], before.e2e_ms)
        predicted = 1 / ((1 - f) + f / s) if s and not math.isnan(s) else math.nan
        limit = 1 / (1 - f) if f < 1 else math.inf
        measured, versus0 = ratio(before.e2e_ms, after.e2e_ms), ratio(base.e2e_ms, after.e2e_ms)
        stage_speed[resolution], e2e_speed[resolution] = s, measured
        rows.append({"Mức": LABELS[resolution], f"{stage} V{prev}": before[stage], f"{stage} V{k}": after[stage],
                     "Speedup stage": s, f"Tỷ trọng V{prev} (%)": 100 * f, "Amdahl tối đa": limit,
                     "Amdahl dự đoán": predicted, f"E2E V{prev}": before.e2e_ms, f"E2E V{k}": after.e2e_ms,
                     f"Speedup so V{prev}": measured, "Speedup so V0": versus0})
        notes.append(f"- {LABELS[resolution]}: {stage} {before[stage]:.2f} → {after[stage]:.2f} ms (×{s:.1f}); "
                     f"tỷ trọng V{prev} {100 * f:.1f}%; Amdahl tối đa ×{limit:.1f}, dự đoán ×{predicted:.1f}; "
                     f"E2E ×{measured:.1f} so V{prev}, ×{versus0:.1f} so V0.")
        if k == 5 and not math.isnan(after.cold_e2e_ms):
            notes.append(f"- {LABELS[resolution]}: warm −{before.e2e_ms - after.e2e_ms:.2f} ms; cold V5 {after.cold_e2e_ms:.2f} ms "
                         f"(+{after.cold_e2e_ms - after.e2e_ms:.2f} ms so warm).")
    print(SUMMARY)
    print(f"- {stage} so V{prev}: {by_level(stage_speed)}.")
    print(f"- E2E so V{prev}: {by_level(e2e_speed)}.")
    if k == 7:
        matches = mean_matches()
        print(f"- Match trung bình (V0, cặp thành công): {by_level(matches, 0, '')}.")
    display(pd.DataFrame(rows).set_index("Mức"))
    for sentence in notes:
        print(sentence)


def style_axis(ax, title, ylabel):
    ax.set_title(title, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(axis="both", labelsize=10)
    ax.tick_params(axis="x", rotation=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def save_figure(fig, path):
    """Lưu PNG (dpi 160, bbox tight) và hiển thị đúng file đó, để legend đặt ngoài vùng vẽ không bị cắt."""
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    display(PngImage(filename=str(path)))


def grouped_bars(ax, table, log=False, label_best=False):
    """table: index = mức (720p/1080p/4K), cột = version. Một nhóm 8 cột cho mỗi mức."""
    width = 0.8 / len(table.columns)
    positions = np.arange(len(table.index))
    bars = {}
    for i, version in enumerate(table.columns):
        bars[version] = ax.bar(positions + (i - (len(table.columns) - 1) / 2) * width, table[version], width,
                               color=VERSION_COLORS[version], label=f"V{version}", **BAR_STYLE)
    ax.set_xticks(positions, table.index)
    if log:
        ax.set_yscale("log")
    if label_best:
        for j, level in enumerate(table.index):
            version = table.loc[level].idxmax()
            bar = bars[version][j]
            ax.annotate(f"{table.loc[level, version]:.1f}×", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    return bars


def comparison_chart(aggregate, path):
    import matplotlib.pyplot as plt
    speed = aggregate.rdiv(aggregate[0], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    grouped_bars(axes[0], aggregate, log=True)
    style_axis(axes[0], "E2E trung bình, cùng tập cặp thành công ở mọi version", "E2E (ms, thang log)")
    grouped_bars(axes[1], speed, log=True, label_best=True)
    style_axis(axes[1], "Speedup E2E so V0 (tỷ số thời gian trung bình)", "Speedup (×, thang log)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=8, frameon=False,
               title="Phiên bản", fontsize=10, title_fontsize=10)
    fig.tight_layout()
    save_figure(fig, path)
    return speed


def breakdown_chart(selected, e2e, version, path):
    """selected: index = mức, cột = PARTS (ms). Bỏ thành phần < MIN_PART_MS ở mọi mức; trả về danh sách đã bỏ."""
    import matplotlib.pyplot as plt
    dropped = [part for part in PARTS if (selected[part] < MIN_PART_MS).all()]
    kept = [part for part in PARTS if part not in dropped]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    positions = np.arange(len(selected.index))
    bottom = np.zeros(len(selected.index))
    for part in kept:
        ax.bar(positions, selected[part], 0.55, bottom=bottom, color=PART_COLORS[part], label=PART_LABELS[part], **BAR_STYLE)
        bottom += selected[part].to_numpy()
    for x, total in zip(positions, e2e):
        ax.annotate(f"{total:.2f} ms", (x, total), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10)
    ax.set_xticks(positions, selected.index)
    ax.set_ylim(0, 1.12 * float(np.max(e2e)))
    style_axis(ax, f"Breakdown E2E của V{version}, bản có E2E trung bình thấp nhất", "ms")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=10)
    save_figure(fig, path)
    return dropped


def results():
    frames = [pd.read_csv(OUT / f"timings_v{v}.csv") for v in VERSIONS]
    data = with_overhead(pd.concat(frames, ignore_index=True))
    assert data.session.nunique() == 1 and data.gpu.nunique() == 1 and data.session.iloc[0] == SESSION
    counts = data.groupby(["pair_id", "resolution", "version"]).size()
    assert (counts == RUNS).all()
    means = data.groupby(["pair_id", "resolution", "version"]).e2e_ms.agg(["mean", "min", "std"])
    pivot = means["mean"].unstack("version").reindex(columns=VERSIONS)
    comparison = pivot.copy()
    for v in GPU_VERSIONS:
        comparison[f"speedup_v0_v{v}"] = pivot[0] / pivot[v]
        comparison[f"speedup_previous_v{v}"] = pivot[v - 1] / pivot[v]
    comparison.to_csv(OUT / "comparison.csv")
    means.to_csv(OUT / "summary.csv")
    complete = pivot.dropna()
    if complete.empty:
        raise AssertionError("Không có cấu hình thành công chung mọi version")
    aggregate = complete.groupby(level="resolution").mean().reindex(SIZES).dropna()
    aggregate.index = [LABELS[r] for r in aggregate.index]
    speed = aggregate.rdiv(aggregate[0], axis=0)
    best = int(aggregate.mean().idxmin())
    last = max(GPU_VERSIONS)
    level_of = {label: r for r, label in LABELS.items()}
    in_complete = data.set_index(["pair_id", "resolution"]).index.isin(complete.index)
    level_parts = data[in_complete].groupby(["resolution", "version"])[PARTS].mean()
    print(SUMMARY)
    for level in aggregate.index:
        top = int(speed.loc[level].idxmax())
        r = level_of[level]
        if top != last and block_tie(level_parts.loc[(r, top)], level_parts.loc[(r, last)], top, last):
            print(f"- {level}: V{top} và V{last} tương đương ({aggregate.loc[level, top]:.2f} và "
                  f"{aggregate.loc[level, last]:.2f} ms; chênh lệch nhỏ hơn độ lệch giữa hai block đo).")
        else:
            print(f"- {level}: nhanh nhất V{top}, E2E {aggregate.loc[level, top]:.2f} ms, ×{speed.loc[level, top]:.1f} so V0.")
    print(f"- Chart: {len(complete)} cấu hình thành công ở mọi version.")
    comparison_chart(aggregate, OUT / "comparison.png")
    comparable = data.set_index(["pair_id", "resolution"])
    rows = comparable[comparable.version == best].loc[complete.index]
    selected = rows.groupby("resolution")[PARTS].mean().reindex(SIZES).dropna()
    e2e = rows.groupby("resolution").e2e_ms.mean().reindex(selected.index)
    selected.index = [LABELS[r] for r in selected.index]
    dropped = breakdown_chart(selected, e2e.to_numpy(), best, OUT / "breakdown.png")
    if dropped:
        print(f"- Breakdown bỏ thành phần < {MIN_PART_MS} ms: " + ", ".join(PART_LABELS[p] for p in dropped) + ".")
    print("Bảng 1 — E2E mean (ms) của mọi cặp và version, speedup so V0 và so bản trước.")
    display(comparison)
    print(f"Bảng 2 — breakdown của V{best} (ms).")
    display(selected.rename(columns=PART_LABELS).assign(**{"E2E": e2e.to_numpy()}))
    print("Bảng 3 — mean, min và std E2E (ms) trên các lượt đo của cùng cặp, mức và version.")
    display(means)


def modified_parts(first, last):
    """Cột PARTS mà ít nhất một bản trong V{first+1}..V{last} nhắm tới theo TARGET_STAGE (cột gộp mở thành cột con)."""
    parts = set()
    for k in range(first + 1, last + 1):
        target = TARGET_STAGE.get(k)
        if target:
            parts.update(COMPOSITE.get(target, [target]))
    return parts


def block_tie(before, after, first, last):
    """True khi V{last} chậm hơn V{first} theo E2E mean nhưng phần chậm hơn nằm trọn trong độ lệch giữa hai block đo.

    Mỗi version chạy RUNS lượt liền nhau trong một block đo:
    trung bình làm mịn nhiễu giữa các lượt nhưng giữ độ lệch của cả block. Hai version đo ở hai block khác nhau, nên
    Δ E2E = Δ thành phần các bản sau sửa (modified_parts) + Δ thành phần dùng chung. Thành phần dùng chung chạy cùng code
    trên cùng dữ liệu, nên Δ của chúng là độ lệch giữa hai block; đây là tiêu chí noise() dùng cho kết luận
    "lệch giữa hai block đo ở …, thành phần V{k} không sửa", áp lên mean theo mức.

    Ngưỡng tường minh: Δ thành phần dùng chung ≥ Δ E2E > 0, tương đương thành phần được sửa không chậm hơn (Δ ≤ 0).
    Khi đó phép đo không xếp hạng được hai bản. before và after là mean theo mức của các cột PARTS; tổng PARTS bằng E2E
    vì overhead_other_ms là phần còn lại (with_overhead).
    """
    delta = (after - before)[PARTS]
    changed = modified_parts(first, last)
    shared = float(delta[[p for p in PARTS if p not in changed]].sum())
    total = float(delta.sum())
    return 0 < total <= shared


def identical_output(pair, resolution, version):
    """True khi checks_v{version}.json ghi output của cấu hình này giống bản trước từng byte."""
    path = OUT / f"checks_v{version}.json"
    if version not in IDENTICAL_TO or not path.is_file():
        return False
    return any(c.get("pair_id") == pair and c.get("resolution") == resolution and c.get("identical")
               for c in json.loads(path.read_text(encoding="utf-8")))


def noise():
    """Mọi cấu hình mà bản sau chậm hơn bản trước theo E2E mean: thành phần đổi nhiều nhất, min, std và stage mục tiêu."""
    data = with_overhead(pd.concat([pd.read_csv(OUT / f"timings_v{v}.csv") for v in VERSIONS], ignore_index=True))
    keys = ["pair_id", "resolution", "version"]
    stats = data.groupby(keys).e2e_ms.agg(["mean", "min", "std"])
    parts = data.groupby(keys)[[*PARTS, *COMPOSITE]].mean()
    cases, notes = [], []
    for pair, resolution, k in stats.index:
        if k == 0 or (pair, resolution, k - 1) not in stats.index:
            continue
        a, b = stats.loc[(pair, resolution, k - 1)], stats.loc[(pair, resolution, k)]
        if b["mean"] <= a["mean"]:
            continue
        before, after = parts.loc[(pair, resolution, k - 1)], parts.loc[(pair, resolution, k)]
        delta = (after - before)[PARTS]
        moved = delta.abs().idxmax()
        real = b["min"] > a["min"]
        same = identical_output(pair, resolution, k)
        target = TARGET_STAGE.get(k)
        in_target = target is not None and (moved == target or moved in COMPOSITE.get(target, []))
        target_change = f"{target}: {before[target]:.2f} → {after[target]:.2f} ms" if target else "—"
        if not real:
            verdict = "dao động giữa các lượt"
        elif same:
            verdict = "dao động giữa các tiến trình đo"
        elif in_target or target is None:
            verdict = f"chênh lệch thật do V{k}"
        else:
            verdict = f"lệch giữa hai block đo ở {moved}, thành phần V{k} không sửa"
        notes.append(f"- {pair}/{LABELS[resolution]}, V{k} so V{k-1}: mean {b['mean']:.2f} vs {a['mean']:.2f} ms, "
                     f"min {b['min']:.2f} vs {a['min']:.2f} ms; Δ lớn nhất {moved} {delta[moved]:+.2f} ms"
                     + (f"; {target_change}." if target else "."))
        cases.append({"Cặp": pair, "Mức": LABELS[resolution], "So sánh": f"V{k} vs V{k-1}",
                      "mean trước": a["mean"], "mean sau": b["mean"], "min trước": a["min"], "min sau": b["min"],
                      "std trước": a["std"], "std sau": b["std"], "Thành phần đổi nhiều nhất": moved, "Δ (ms)": delta[moved],
                      "Stage mục tiêu trước → sau": target_change, "Min cũng chậm hơn": real,
                      "Output giống bản trước từng byte": same, "Kết luận": verdict})
    print(SUMMARY)
    if not cases:
        print("- Không có cấu hình nào mà bản sau chậm hơn bản trước theo E2E mean.")
        return
    for note in notes:
        print(note)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        display(pd.DataFrame(cases))


def signed(x, digits=3):
    return f"{round(x, digits) + 0.0:+.{digits}f}"  # + 0.0: -0.0004 in ra +0.000, không ra -0.000


def ci_text(row, digits=3):
    return f"{signed(row['median'], digits)} [{signed(row.ci95_lo, digits)}, {signed(row.ci95_hi, digits)}]"


def faster(row):
    """Bản nhanh hơn theo CI 95% của hiệu V7 − V6; CI bao 0 thì không phân biệt được."""
    if row.ci95_hi < 0:
        return "V7 nhanh hơn"
    if row.ci95_lo > 0:
        return "V6 nhanh hơn"
    return "không phân biệt được"


def interleaved():
    """Đo xen kẽ V6/V7 trong phiên bổ sung (docs/analysis/interleaved) và kiểm cơ chế xung ở bước 5 (docs/analysis/step5).
    Chỉ đọc bảng đã lưu, không chạy GPU; số của phiên bổ sung không thay số đo ở các cell trên."""
    folder, step5 = ROOT / "docs/analysis/interleaved", ROOT / "docs/analysis/step5"
    validity = json.loads((folder / "validity.json").read_text(encoding="utf-8"))
    diff = pd.read_csv(folder / "table_paired_diff.csv")
    parts = pd.read_csv(folder / "table_e2e_parts.csv")
    diff = pd.concat([diff, parts[parts.metric == "e2e_minus_p5_ms"]], ignore_index=True)
    diff = diff[diff.pair_id == "ALL"].set_index(["resolution", "warmups", "metric"])
    medians = pd.read_csv(folder / "table_version_medians.csv").set_index(["resolution", "warmups", "version"])
    clock = pd.read_csv(folder / "table_clock.csv").set_index(["resolution", "warmups"])
    corr = pd.read_csv(step5 / "table_a_corr.csv").set_index("warmups")
    levels = [r for r in SIZES if r in clock.index.get_level_values(0)]
    warmups = sorted(clock.index.get_level_values(1).unique(), reverse=True)
    top_mhz = int(clock.clock_top_mhz.max())
    print(SUMMARY)
    print(f"- Phiên bổ sung: {validity['gpu']}, {validity['processes']} tiến trình (20 vòng × 3 mức × 3 cặp × V6/V7 × "
          f"warm-up {' và '.join(map(str, sorted(warmups)))}), {validity['restarts']} lần chạy lại; "
          f"{validity['outputs_match_reference']}/{validity['outputs_checked']} output trùng bản nộp.")
    for w in warmups:
        for r in levels:
            e, rest = diff.loc[(r, w, "e2e_ms")], diff.loc[(r, w, "e2e_minus_p5_ms")]
            p24 = [diff.loc[(r, w, m)]["median"] for m in ("p2_ms", "p3_ms", "p4_ms")]
            print(f"- {LABELS[r]}, warm-up {w}: {faster(e)}; hiệu E2E V7 − V6 {ci_text(e)} ms, V7 thấp hơn ở "
                  f"{int(e.v7_lower)}/{int(e.n)} cặp vòng; P2–P4 {signed(min(p24))}…{signed(max(p24))} ms; "
                  f"P5 {signed(diff.loc[(r, w, 'p5_ms')]['median'])} ms; E2E − P5 {ci_text(rest)} ms.")
    for r in levels:
        for w in warmups:
            c = clock.loc[(r, w)]
            if c.processes_power_cap:
                print(f"- {LABELS[r]}, warm-up {w}: {int(c.processes_power_cap)}/{int(c.processes)} tiến trình có lượt bị "
                      f"power cap (cờ NVML 0x4); xung median V6/V7 {c.clock_median_v6:.0f}/{c.clock_median_v7:.0f} MHz, "
                      f"hiệu xung V7 − V6 theo cặp median {c.dclock_v7_v6_median + 0.0:.0f} MHz; lượt có cờ power cap "
                      f"V6 {100 * c.power_cap_share_v6:.1f}%, V7 {100 * c.power_cap_share_v7:.1f}%.")
    print(f"- Bước 5 (720p): tiến trình có lượt ở xung dưới {top_mhz} MHz: "
          + ", ".join(f"{int(corr.loc[w, 'processes_low_clock'])}/{int(corr.loc[w, 'n_processes'])} với warm-up {w}"
                      for w in corr.index) + ".")
    names = {"p2_ms": "P2", "p3_ms": "P3", "p4_ms": "P4", "p5_ms": "P5", "p6_ms": "P6", "e2e_ms": "E2E",
             "e2e_minus_p5_ms": "E2E − P5"}
    table = pd.DataFrame([{"Mức": LABELS[r], "Warm-up": w, **{n: ci_text(diff.loc[(r, w, m)]) for m, n in names.items()},
                           "V7 thấp hơn (cặp vòng)": f"{int(diff.loc[(r, w, 'e2e_ms')].v7_lower)}/{int(diff.loc[(r, w, 'e2e_ms')].n)}",
                           "Kết luận": faster(diff.loc[(r, w, "e2e_ms")])} for w in warmups for r in levels])
    absolute = pd.DataFrame([{"Mức": LABELS[r], "Warm-up": w, "E2E median V6 (ms)": f"{medians.loc[(r, w, 6), 'e2e_ms']:.3f}",
                              "E2E median V7 (ms)": f"{medians.loc[(r, w, 7), 'e2e_ms']:.3f}"} for w in warmups for r in levels])
    low = pd.DataFrame([{"Mức": LABELS[r], "Warm-up": w,
                         "Chưa tăng xung (tiến trình)": f"{int(c.processes_ramp)}/{int(c.processes)}",
                         "Power cap (tiến trình)": f"{int(c.processes_power_cap)}/{int(c.processes)}",
                         "Xung median / min (MHz)": f"{c.clock_median:.0f} / {c.clock_min:.0f}",
                         "Lượt có cờ power cap V6 / V7": f"{100 * c.power_cap_share_v6:.1f}% / {100 * c.power_cap_share_v7:.1f}%",
                         "Hiệu xung V7 − V6 theo cặp, median (MHz)": f"{c.dclock_v7_v6_median + 0.0:.0f}"}
                        for r in levels for w in sorted(warmups) for c in [clock.loc[(r, w)]]])
    print("Bảng 1 — hiệu V7 − V6 (ms), median [CI 95%] của 60 cặp vòng (3 cặp × 20 vòng); âm là V7 nhanh hơn.")
    display(table)
    print("Bảng 2 — E2E median của từng bản trong phiên bổ sung (ms); không so với số ở các cell trên.")
    display(absolute)
    print(f"Bảng 3 — xung thấp (dưới {top_mhz} MHz) theo cờ NVML: chưa tăng xung (0x0 hoặc chỉ idle 0x1) và power cap (0x4).")
    display(low)
    figures = [(step5 / "fig_step5_p4_vs_clock.png", "Hình 1 — bước 5, 720p: P4 theo xung SM của từng lượt."),
               (folder / "fig_interleaved_diff_box.png", "Hình 2 — hiệu V7 − V6 theo stage và mức."),
               (folder / "fig_interleaved_e2e.png", "Hình 3 — E2E median của V6 và V7 theo mức trong phiên bổ sung.")]
    for path, caption in figures:
        print(caption)
    for path, _ in figures:
        display(PngImage(filename=str(path)))


def clock_runs():
    """Mỗi lượt đo V1–V7 kèm mẫu nvidia-smi gần nhất (cách ≤ 100 ms). Giờ giữa lượt lùi từ t_end (lúc CLI ghi panorama, ngay sau
    lượt cuối) theo E2E của các lượt sau nó, như phiên đo xen kẽ."""
    from offset_experiment import read_gpu
    environment = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
    gpu = read_gpu(OUT / GPU_LOG, environment["sessions"][0]["utc_offset_s"])
    reason = next(c for c in gpu.columns if c.startswith("clocks_") and c.endswith("reasons_active"))
    gpu = gpu.rename(columns={reason: "reasons"})[["t", "clocks_sm", "reasons"]].sort_values("t")
    runs = pd.concat([pd.read_csv(OUT / f"timings_v{v}.csv") for v in GPU_VERSIONS], ignore_index=True)
    key = ["version", "pair_id", "resolution"]
    runs = runs.sort_values([*key, "run"])
    after = runs.groupby(key).e2e_ms.transform(lambda x: x[::-1].cumsum()[::-1]) - runs.e2e_ms
    runs["t_mid"] = runs.t_end - (after + runs.e2e_ms / 2) / 1000
    runs = pd.merge_asof(runs.sort_values("t_mid"), gpu, left_on="t_mid", right_on="t", direction="nearest", tolerance=0.1)
    mask = runs.reasons.astype(str).str.strip().map(lambda s: int(s, 16) if s.startswith("0x") else -1)
    runs["low"] = runs.clocks_sm < gpu.clocks_sm.max()
    runs["ramp"] = runs.low & (mask >= 0) & ((mask & ~0x1) == 0)  # không cờ hoặc chỉ GpuIdle: chưa tăng xung xong
    runs["power_cap"] = runs.low & (mask >= 0) & ((mask & 0x4) > 0)  # SwPowerCap
    return runs.sort_values([*key, "run"]).reset_index(drop=True), gpu


def clock_check():
    """Xung SM của các lượt đo V1–V7 theo version × mức; lượt dưới xung cao nhất của phiên tách theo cờ NVML thành
    (i) chưa tăng xung (không cờ, hoặc chỉ idle 0x1) và (ii) power cap (0x4), như docs/analysis/p2_p4_offset.md Mục 6."""
    runs, gpu = clock_runs()
    top = gpu.clocks_sm.max()
    process = runs.groupby(["version", "resolution", "pair_id"]).agg(low=("low", "any"), ramp=("ramp", "any"), cap=("power_cap", "any"))
    table = runs.groupby(["version", "resolution"]).agg(
        warmups=("warmups", "first"), runs=("run", "size"), matched=("clocks_sm", "count"), runs_low=("low", "sum"),
        runs_ramp=("ramp", "sum"), runs_power_cap=("power_cap", "sum"), clock_median=("clocks_sm", "median"),
        clock_min=("clocks_sm", "min"))
    table = table.join(process.groupby(["version", "resolution"]).agg(
        processes=("low", "size"), processes_low=("low", "sum"), processes_ramp=("ramp", "sum"), processes_power_cap=("cap", "sum")))
    table = table.reset_index()
    table["resolution"] = pd.Categorical(table.resolution, list(SIZES))
    table = table.sort_values(["resolution", "version"])
    table.to_csv(OUT / "clock_check.csv", index=False)
    print(SUMMARY)
    print(f"- {len(gpu)} mẫu nvidia-smi; xung SM cao nhất của phiên {top:.0f} MHz. "
          f"{int(table.matched.sum())}/{int(table.runs.sum())} lượt đo V1–V7 ghép được với mẫu cách ≤ 100 ms.")
    for resolution, t in table.groupby("resolution", observed=True):
        print(f"- {LABELS[resolution]}: {int(t.processes_low.sum())}/{int(t.processes.sum())} tiến trình có lượt dưới {top:.0f} MHz "
              f"({int(t.runs_low.sum())}/{int(t.runs.sum())} lượt); chưa tăng xung {int(t.processes_ramp.sum())} tiến trình "
              f"({int(t.runs_ramp.sum())} lượt), power cap {int(t.processes_power_cap.sum())} tiến trình ({int(t.runs_power_cap.sum())} lượt); "
              f"median xung theo version {t.clock_median.min():.0f}–{t.clock_median.max():.0f} MHz, min {t.clock_min.min():.0f} MHz.")
    ramp = table[(table.warmups >= WARMUPS_GPU) & (table.runs_ramp > 0)]
    for r in ramp.itertuples():
        print(f"CẢNH BÁO: V{r.version} {LABELS[r.resolution]} có {int(r.runs_ramp)} lượt chưa tăng xung dù đã {int(r.warmups)} warm-up.")
    if ramp.empty:
        print(f"- Không lượt nào ở loại chưa tăng xung với {WARMUPS_GPU} warm-up.")
    names = {"version": "V", "resolution": "Mức", "warmups": "Warm-up", "runs": "Lượt", "matched": "Lượt có mẫu",
             "runs_low": "Lượt xung thấp", "runs_ramp": "(i) chưa tăng xung", "runs_power_cap": "(ii) power cap",
             "clock_median": "Xung median (MHz)", "clock_min": "Xung min (MHz)", "processes": "Tiến trình",
             "processes_low": "TT xung thấp", "processes_ramp": "TT (i)", "processes_power_cap": "TT (ii)"}
    display(table.assign(resolution=table.resolution.map(LABELS)).rename(columns=names).set_index(["Mức", "V"]))

def gallery():
    from notebook_support import show_images
    inputs = pd.read_csv(OUT / "inputs.csv")
    for row in inputs[inputs.resolution == "medium"].itertuples():
        paths = [("Ảnh A", ROOT / row.a), ("Ảnh B", ROOT / row.b)]
        for version in (0, max(VERSIONS)):
            image = OUT / row.pair_id / row.resolution / f"v{version}/panorama.png"
            if image.exists():
                paths.append((f"V{version}", image))
        show_images(f"{row.pair_id} — {row.pair_type}", paths)
    folder = OUT / "failure_control"
    folder.mkdir(exist_ok=True)
    left, right = folder / "a.ppm", folder / "b.ppm"
    Image.new("RGB", (320, 180), (72, 72, 72)).save(left)
    Image.new("RGB", (320, 180), (128, 128, 128)).save(right)
    reasons = []
    for v in VERSIONS:
        try:
            runner.pair(left, right, folder / f"v{v}", v, runs=1)
        except RuntimeError as error:
            reason = str(error).strip()
            if not any(message in reason for message in ("Need at least four", "fewer than four inliers")):
                raise
            reasons.append({"Version": v, "Thông báo": reason})
        else:
            raise AssertionError("Ảnh phẳng không được tạo panorama")
    print(SUMMARY)
    print(f"- Đối chứng hai ảnh một màu: {len(reasons)}/{len(VERSIONS)} bản dừng trước warping.")
    show_images("Đối chứng — hai ảnh một màu", [("Ảnh A", left), ("Ảnh B", right)])
    display(pd.DataFrame(reasons))


def image_statistics(path):
    """Độ sáng trung bình ảnh xám và % pixel có |∇| > GRADIENT_THRESHOLD (sai phân trung tâm, thang 0–255)."""
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    gy, gx = np.gradient(gray)
    return float(gray.mean()), float(100 * (np.hypot(gx, gy) > GRADIENT_THRESHOLD).mean())


def inlier_points(metrics, trace, width):
    """Toạ độ trên ảnh A của các match có sai số chiếu B→A ≤ ngưỡng RANSAC với H của metrics (H cuối hoặc H bị từ chối)."""
    if not trace or not trace.get("matches") or not any(metrics.get("H_B_to_A", [])):
        return np.zeros((0, 2))
    a = np.array([trace["a"][i][:2] for i, j, *_ in trace["matches"]], dtype=float)
    b = np.array([trace["b"][j][:2] for i, j, *_ in trace["matches"]], dtype=float)
    p = np.asarray(metrics["H_B_to_A"], dtype=float).reshape(3, 3) @ np.c_[b, np.ones(len(b))].T
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.linalg.norm((p[:2] / p[2]).T - a, axis=1)
    return a[error <= threshold(width)]


def failure_rows(version=0):
    """Mỗi cặp × mức của một version: ảnh đầu vào, counts, kết quả, lý do và độ phân tán inlier."""
    inputs = pd.read_csv(OUT / "inputs.csv")
    rows = []
    for row in inputs.itertuples():
        folder = OUT / row.pair_id / row.resolution / f"v{version}"
        metrics = run_metrics(folder) or {}
        trace_path = folder / "trace.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.is_file() else None
        (light_a, edge_a), (light_b, edge_b) = image_statistics(ROOT / row.a), image_statistics(ROOT / row.b)
        points = inlier_points(metrics, trace, row.width)
        if len(points):
            (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
            bbox = 100 * (x1 - x0) * (y1 - y0) / (row.width * row.height)
            cells = len({(min(int(4 * x / row.width), 3), min(int(4 * y / row.height), 3)) for x, y in points})
        else:
            bbox, cells = math.nan, 0
        inliers = metrics.get("inliers")
        rows.append({"Cặp": row.pair_id, "Loại": row.pair_type, "Mức": LABELS[row.resolution], "resolution": row.resolution,
                     "Độ sáng A": light_a, "Độ sáng B": light_b, "Gradient mạnh A (%)": edge_a, "Gradient mạnh B (%)": edge_b,
                     "Keypoints A": metrics.get("keypoints_a"), "Keypoints B": metrics.get("keypoints_b"),
                     "Matches": metrics.get("matches"), "Inliers": inliers if inliers is None or inliers >= 0 else None,
                     "Kết quả": "thành công" if metrics.get("success") else "thất bại",
                     "Lý do": "" if metrics.get("success") else metrics.get("reason", "không có metrics"),
                     "Inlier trên ảnh A": len(points), "BBox inlier (% ảnh A)": bbox, "Ô lưới 4×4 có inlier": cells})
    return pd.DataFrame(rows)


def quota():
    return f"{KEYPOINT_QUOTA:,}".replace(",", ".")


def span(values, digits=0):
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    return f"{low:.{digits}f}" if round(low, digits) == round(high, digits) else f"{low:.{digits}f}–{high:.{digits}f}"


def gpu_consistency(failed):
    """V1–V7 so với V0 trên các cấu hình V0 thất bại: cùng lý do và cùng counts khi metrics lỗi có sẵn."""
    reasons, counts_equal = [], []
    for row in failed.itertuples():
        base = run_metrics(OUT / row.Cặp / row.resolution / "v0") or {}
        for v in GPU_VERSIONS:
            metrics = run_metrics(OUT / row.Cặp / row.resolution / f"v{v}")
            if metrics is None or metrics.get("success"):
                reasons.append(False)
                continue
            reasons.append(metrics.get("reason", "").removeprefix("GPU: ") == base.get("reason"))
            counts_equal.append(all(metrics.get(k) == base.get(k) for k in ("keypoints_a", "keypoints_b", "matches", "inliers")))
    return all(reasons), counts_equal


def failure_analysis():
    """Mục 8: so 4 cặp ở 3 mức (V0) theo ảnh đầu vào, keypoints so quota, matches, inliers, lý do và phân tán inlier."""
    table = failure_rows(0)
    failed, standard = table[table["Kết quả"] == "thất bại"], table[table["Kết quả"] == "thành công"]
    ok = standard[standard.Loại == "standard"]
    print(SUMMARY)
    if not ok.empty:
        print(f"- Standard: {len(ok)} cấu hình thành công; keypoints {span(ok[['Keypoints A', 'Keypoints B']].values)}/ảnh "
              f"(quota {quota()}), matches {span(ok.Matches)}, inliers {span(ok.Inliers)}.")
    for pair, group in failed.groupby("Cặp", sort=False):
        levels = ", ".join(group.Mức)
        for reason in group["Lý do"].unique():
            print(f"- {pair} thất bại ở {levels}: {reason}.")
        print(f"- Độ sáng TB: {pair} {span(group[['Độ sáng A', 'Độ sáng B']].values)}/255; "
              f"standard {span(ok[['Độ sáng A', 'Độ sáng B']].values)}/255.")
        print(f"- Pixel |∇| > {GRADIENT_THRESHOLD}: {pair} {span(group[['Gradient mạnh A (%)', 'Gradient mạnh B (%)']].values, 1)}%; "
              f"standard {span(ok[['Gradient mạnh A (%)', 'Gradient mạnh B (%)']].values, 1)}%.")
        if group["Keypoints A"].notna().all():
            share = 100 * group[["Keypoints A", "Keypoints B"]].values / KEYPOINT_QUOTA
            print(f"- Keypoints {pair}: {span(group[['Keypoints A', 'Keypoints B']].values)}/ảnh "
                  f"({span(share, 1)}% quota {quota()}).")
            print(f"- Matches {span(group.Matches)}; inliers của model RANSAC chọn {span(group.Inliers.astype(float))}.")
        else:
            print("- Metrics lỗi của V0 không có counts.")
    if not failed.empty:
        same, counts_equal = gpu_consistency(failed)
        if same:
            extra = " và cùng keypoints, matches, inliers" if counts_equal and all(counts_equal) else ""
            print(f"- V1–V{max(VERSIONS)}: cùng cấu hình thất bại, cùng lý do như V0{extra}.")
        else:
            print(f"- CẢNH BÁO: kết quả của V1–V{max(VERSIONS)} khác V0 trên các cấu hình V0 thất bại.")
    print(f"- Ngưỡng gradient: |∇| > {GRADIENT_THRESHOLD} mức xám/px, sai phân trung tâm trên ảnh xám 0–255.")
    columns = ["Cặp", "Mức", "Độ sáng A", "Độ sáng B", "Gradient mạnh A (%)", "Gradient mạnh B (%)", "Keypoints A",
               "Keypoints B", "Matches", "Inliers", "Kết quả", "Lý do"]
    with pd.option_context("display.max_columns", None, "display.width", 250):
        display(table[columns])
    print("- Inlier trên ảnh A: sai số chiếu B→A ≤ ngưỡng RANSAC; ca thành công dùng H cuối, ca thất bại dùng H bị từ chối.")
    spread = table[table["Inlier trên ảnh A"] > 0]
    for pair, group in spread[spread["Kết quả"] == "thất bại"].groupby("Cặp", sort=False):
        good = spread[spread["Kết quả"] == "thành công"]
        print(f"- BBox inlier: {pair} {span(group['BBox inlier (% ảnh A)'], 1)}% ảnh A; "
              f"cặp thành công {span(good['BBox inlier (% ảnh A)'], 1)}%.")
    spread = spread[["Cặp", "Mức", "Kết quả", "Inlier trên ảnh A", "BBox inlier (% ảnh A)",
                                                   "Ô lưới 4×4 có inlier"]]
    display(spread)


def failure_images(pair=None, resolution="medium"):
    """Hai ảnh đầu vào của cặp challenging, tăng sáng ×DISPLAY_GAIN chỉ để xem, kèm keypoints/matches/inliers V0."""
    import matplotlib.pyplot as plt
    inputs = pd.read_csv(OUT / "inputs.csv")
    rows = inputs[(inputs.pair_id == pair) if pair else (inputs.pair_type == "challenging")]
    rows = rows[rows.resolution == resolution]
    if rows.empty:
        print("Không có cặp challenging trong dataset.")
        return
    row = next(rows.itertuples())
    folder = OUT / row.pair_id / resolution / "v0"
    metrics = run_metrics(folder) or {}
    trace = json.loads((folder / "trace.json").read_text(encoding="utf-8")) if (folder / "trace.json").is_file() else None
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    inliers = inlier_points(metrics, trace, row.width) if trace else np.zeros((0, 2))
    matched = {side: {m[k] for m in trace["matches"]} for k, side in enumerate("ab")} if trace else {"a": set(), "b": set()}
    for ax, side, path in zip(axes, "ab", (row.a, row.b)):
        with Image.open(ROOT / path) as image:
            pixels = np.clip(np.asarray(image.convert("RGB"), dtype=np.float32) * DISPLAY_GAIN, 0, 255).astype(np.uint8)
        ax.imshow(pixels)
        ax.set_title(f"Ảnh {side.upper()}", fontsize=12)
        ax.axis("off")
        if trace:
            points = np.array([k[:2] for k in trace[side]], dtype=float).reshape(-1, 2)
            chosen = np.array([trace[side][i][:2] for i in sorted(matched[side])], dtype=float).reshape(-1, 2)
            ax.scatter(points[:, 0], points[:, 1], s=14, facecolors="none", edgecolors="#87CEEB", linewidths=0.8,
                       label=f"Keypoint V0 ({len(points)})")
            ax.scatter(chosen[:, 0], chosen[:, 1], s=40, facecolors="none", edgecolors="#FFD8A8", linewidths=1.4,
                       label=f"Có match ({len(chosen)})")
            if side == "a" and len(inliers):
                ax.scatter(inliers[:, 0], inliers[:, 1], s=70, marker="x", color="#F4A7B9", linewidths=1.6,
                           label=f"Inlier của H bị từ chối ({len(inliers)})")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    print(f"{row.pair_id}, {LABELS[resolution]}: ảnh hiển thị được tăng sáng ×{DISPLAY_GAIN:g} chỉ để xem; pipeline chạy trên ảnh gốc."
          + ("" if trace else " Không có trace V0 để vẽ keypoints."))
    save_figure(fig, OUT / f"failure_{row.pair_id}.png")


def allocation_analysis():
    """V5: warm (lượt đo) và cold (warm-up) so V4, phần tiết kiệm theo thành phần, số lần cấp phát theo Nsight."""
    before, after = mean_by_resolution(4), mean_by_resolution(5)
    rows = []
    for resolution in SIZES:
        b, a = before.loc[resolution], after.loc[resolution]
        rows.append({"Mức": LABELS[resolution], "E2E warm V4": b.e2e_ms, "E2E warm V5": a.e2e_ms,
                     "E2E cold V4": b.cold_e2e_ms, "E2E cold V5": a.cold_e2e_ms,
                     "device_alloc V4": b.device_alloc_ms, "device_alloc V5": a.device_alloc_ms,
                     "host_output V4": b.host_output_ms, "host_output V5": a.host_output_ms,
                     "d2h V4": b.d2h_ms, "d2h V5": a.d2h_ms})
    table = pd.DataFrame(rows).set_index("Mức")
    print(SUMMARY)
    for label, r in table.iterrows():
        saved = {name: r[f"{name} V4"] - r[f"{name} V5"] for name in ("host_output", "d2h", "device_alloc")}
        print(f"- {label}: tiết kiệm host_output {saved['host_output']:.2f} ms, d2h {saved['d2h']:.2f} ms, "
              f"device_alloc {saved['device_alloc']:.2f} ms.")
    for resolution in ("large", "small"):
        calls = {v: api_summary(v, resolution) for v in (4, 5)}
        have = {v: c.loc[ALLOC_GROUP, "lần gọi / lượt"] if ALLOC_GROUP in c.index else 0.0 for v, c in calls.items() if c is not None}
        pinned = {v: c.loc[[n for n in c.index if n.startswith("cudaMallocHost")]]["lần gọi / lượt"].sum()
                  for v, c in calls.items() if c is not None}
        if have or pinned:
            print(f"- Nsight {LABELS[resolution]}, lần gọi mỗi lượt đo (warm-up nằm ngoài trace): " + "; ".join(
                f"V{v} cudaMalloc/cudaFree {have[v]:.1f} lần/lượt, cudaMallocHost {pinned.get(v, 0):.1f} lần/lượt"
                for v in sorted(have)))
    data = pd.read_csv(OUT / "timings_v5.csv")
    if "timed_workspace_allocations" in data:
        print(f"- Cấp phát của workspace V5 trong lượt đo: tối đa {int(data.timed_workspace_allocations.max())} lần.")
    display(table)


def best_version(resolution="large"):
    means = {v: mean_by_resolution(v).loc[resolution, "e2e_ms"] for v in GPU_VERSIONS}
    return min(means, key=means.get)


def next_steps():
    """Số liệu cho hướng tiếp theo từ bản có E2E thấp nhất ở 4K: H2D đầu vào, blur, P1–P3 của hai ảnh."""
    best = best_version()
    m = mean_by_resolution(best).loc["large"]
    print(f"Bản có E2E thấp nhất ở 4K là V{best} với {m.e2e_ms:.2f} ms.")
    print(f"H2D ảnh đầu vào từ bộ nhớ pageable mất {m.h2d_ms:.2f} ms ({100 * m.h2d_ms / m.e2e_ms:.1f}% E2E).")
    table = kernel_summary(best, "large")
    if table is not None and "blur" in table.index:
        print(f"Kernel blur đứng hạng {int(table.loc['blur', 'hạng'])} trong Nsight 4K với "
              f"{table.loc['blur', '% thời gian kernel']:.1f}% thời gian kernel ({table.loc['blur', 'ms / lượt']:.2f} ms/lượt).")
    early = m.p1_ms + m.p2_ms + m.p3_ms
    print(f"P1–P3 của hai ảnh chạy nối tiếp trên một stream, tổng {early:.2f} ms ({100 * early / m.e2e_ms:.1f}% E2E).")


def lessons():
    """Số liệu cho phần kết luận, sinh từ các bảng đã đo."""
    means = {v: mean_by_resolution(v) for v in VERSIONS}
    for k in GPU_VERSIONS[1:]:
        stage, before, after = TARGET_STAGE[k], means[k - 1].loc["large"], means[k].loc["large"]
        print(f"{VERSIONS[k]}: ở 4K, {stage} ×{ratio(before[stage], after[stage]):.1f} và E2E "
              f"×{ratio(before.e2e_ms, after.e2e_ms):.1f} so V{k-1}.")
    last = max(VERSIONS)
    for resolution in SIZES:
        m = means[last].loc[resolution]
        print(f"V{last} {LABELS[resolution]}: kernel {100 * m.kernel_ms / m.e2e_ms:.1f}% E2E, transfer "
              f"{100 * (m.h2d_ms + m.d2h_ms) / m.e2e_ms:.1f}%, overhead {100 * m.overhead_ms / m.e2e_ms:.1f}%; "
              f"E2E ×{ratio(means[0].loc[resolution].e2e_ms, m.e2e_ms):.1f} so V0.")
    for stage, (old, new) in (("p3_ms", (5, 6)), ("p5_ms", (6, 7))):
        for resolution in ("small", "large"):
            b, a = means[old].loc[resolution], means[new].loc[resolution]
            print(f"{stage} ở {LABELS[resolution]}: V{old} {b[stage]:.2f} ms ({100 * b[stage] / b.e2e_ms:.1f}% E2E), "
                  f"V{new} {a[stage]:.2f} ms ({100 * a[stage] / a.e2e_ms:.1f}% E2E).")
    calls = {v: api_summary(v, "large") for v in (4, 5)}
    if all(c is not None for c in calls.values()):
        alloc = {v: c.loc[ALLOC_GROUP, "lần gọi / lượt"] if ALLOC_GROUP in c.index else 0.0 for v, c in calls.items()}
        print(f"cudaMalloc/cudaFree mỗi lượt đo ở 4K (Nsight, warm-up nằm ngoài trace): V4 {alloc[4]:.0f} lần, V5 {alloc[5]:.1f} lần.")
    four, five = means[4].loc["large"], means[5].loc["large"]
    print(f"Đường cấp phát + output ở 4K (device_alloc + host_output + d2h): V4 {four.alloc_path_ms:.2f} ms, "
          f"V5 {five.alloc_path_ms:.2f} ms; E2E cold V5 {five.cold_e2e_ms:.2f} ms so với warm {five.e2e_ms:.2f} ms.")


def finish():
    environment = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
    assert sources() == environment["source_sha256"], "Source đổi sau khi đo; chạy lại toàn bộ notebook"
    assert all(digest(ROOT / path) == value for path, value in environment["input_sha256"].items())
    assert (OUT / "comparison.csv").is_file() and (OUT / "correctness.csv").is_file()
    assert pd.read_csv(OUT / "correctness.csv")["pass"].all()
    n = len(pd.read_csv(OUT / "inputs.csv"))
    for v in VERSIONS:
        timings = pd.read_csv(OUT / f"timings_v{v}.csv")
        failures = json.loads((OUT / f"failures_v{v}.json").read_text())
        assert len(timings) + RUNS * len(failures) == RUNS * n
        if v:
            checks = json.loads((OUT / f"checks_v{v}.json").read_text())
            assert len(checks) == len(timings) // RUNS and all(c["pass"] for c in checks)
    blockers = []
    manifest_path = OUT / "profiling/commands.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    verified = {p["version"] for p in manifest.get("profiles", [])
                if p.get("source_sha256") == sources() and profile_done(p, p["version"], "large")}
    if verified != set(GPU_VERSIONS):
        blockers.append("Thiếu trace Nsight 4K (cùng source, đúng giao thức) của một số bản GPU")
    if not (OUT / "clock_check.csv").is_file():
        blockers.append("Chưa chạy clock_check()")
    readiness = {"session": SESSION, "automatic_checks_passed": not blockers, "blockers": blockers}
    (OUT / "readiness.json").write_text(json.dumps(readiness, ensure_ascii=False, indent=2), encoding="utf-8")
    for s in environment["sessions"]:
        print(f"Phiên {s['session']} ({s['utc']}): {s['source_ref']} @ {s['source_commit']}, {s['gpu']}")
    if GPU_SAMPLER is not None:
        GPU_SAMPLER.stop()
    if BACKUP["folder"] is not None:
        BACKUP["copies"] += sync(OUT, BACKUP["folder"])
        print(f"Backup Drive: {BACKUP['copies']} lần chép file" + (f"; lỗi gần nhất: {BACKUP['error']}" if BACKUP["error"] else "") + ".")
    print("Đã kiểm tra source, input hashes, đủ cấu hình thành công/thất bại, correctness và trace Nsight.")
    for blocker in blockers:
        print("Chưa đạt:", blocker)


def export():
    """Lưu notebook có outputs, xuất HTML/PDF, đóng gói ZIP, in đường dẫn và kích thước; trên Colab tải các file về máy."""
    if any(c.get("execution_count") is None for c in report["cells"] if c["cell_type"] == "code" and c.get("id") != "drive"):
        raise AssertionError("Chưa chạy đủ cell")
    report["metadata"]["lan_chay_final"] = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
    notebook = ROOT / "Group09_Final.ipynb"
    notebook.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    pdf, html = notebook.with_suffix(".pdf"), notebook.with_suffix(".html")
    pdf.unlink(missing_ok=True)
    html.unlink(missing_ok=True)
    try:
        export_pdf(notebook)
    except Exception as error:
        print(f"Xuất PDF/HTML lỗi: {type(error).__name__}: {error}")
        print("Xuất thủ công: cài Pango (apt-get install -y libpango-1.0-0 libpangoft2-1.0-0) và "
              "pip install nbconvert weasyprint beautifulsoup4, rồi chạy report.export_pdf(report.ROOT / 'Group09_Final.ipynb'); "
              "hoặc jupyter nbconvert --to html --no-input Group09_Final.ipynb và in trang HTML ra PDF từ trình duyệt.")
    for path, label in ((html, "HTML"), (pdf, "PDF")):
        if not path.is_file() or path.stat().st_size == 0:
            print(f"Thiếu {label}: {path}")
    readiness = json.loads((OUT / "readiness.json").read_text(encoding="utf-8"))
    archive = ROOT / ("Group09_Final.zip" if readiness["automatic_checks_passed"] else "Group09_Final_Development.zip")
    paths = [notebook, pdf, html, ROOT / "README.md", *sorted((ROOT / "src").glob("*.*")),
             *sorted(OUT.rglob("*")), ROOT / "examples/campus.png"]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            if include_in_bundle(path):
                bundle.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    files = [path for path in (notebook, pdf, html, archive) if path.is_file()]
    print("Các file báo cáo:")
    for path in files:
        print(f"  {path}  {path.stat().st_size / 2**20:.2f} MB")
    try:
        from google.colab import files as colab_files
    except ImportError:
        return
    for path in files:
        colab_files.download(str(path))


def include_in_bundle(path):
    path = Path(path)
    if not path.is_file() or path.suffix in (".ppm", ".pyc"):
        return False
    # Gallery is embedded in ipynb/PDF; full-resolution images stay in output/final/.
    # 1080p panoramas of the last version are kept for the slides (make_figures.py).
    medium_last = path.name == "panorama.png" and path.parent.name == f"v{max(VERSIONS)}" and path.parent.parent.name == "medium"
    return path.suffix != ".png" or path.name in ("comparison.png", "breakdown.png") or medium_last


def export_pdf(notebook):
    import nbformat
    from nbconvert import HTMLExporter
    import logging
    from weasyprint import HTML
    logging.getLogger("weasyprint").setLevel(logging.ERROR)  # font-subsetting notices are not report content
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    from bs4 import BeautifulSoup
    exporter = HTMLExporter(template_name="classic", exclude_input=True)
    html, _ = exporter.from_notebook_node(nbformat.read(notebook, as_version=4))
    document = BeautifulSoup(html, "html.parser")
    # Notebook flex/viewport CSS clips later cells in paged renderers.
    for node in document.find_all(["style", "script", "link"]):
        node.decompose()
    css = """<style>@page {size:A4; margin:16mm} body {font-family:DejaVu Sans,sans-serif;font-size:10pt}
    img {max-width:100%;height:auto} pre {white-space:pre-wrap;overflow-wrap:anywhere;font-size:8pt}
    table {border-collapse:collapse;font-size:8pt;width:100%} td,th {padding:4px;border-bottom:1px solid #ddd;overflow-wrap:anywhere}
    h1,h2,h3 {break-after:avoid} h1 {font-size:22pt} h2 {font-size:16pt;margin-top:20px}
    .cell {margin-bottom:10px} .output_wrapper,.output_html {overflow:visible}
    .prompt,.anchor-link {display:none} a {overflow-wrap:anywhere} blockquote {border-left:3px solid #ddd;padding-left:12px}
    div[style*="display:flex"] {display:block!important} figure {break-inside:avoid;margin:10px 0!important}
    figure img {max-height:75mm!important;object-fit:contain} figcaption {font-weight:bold}</style>"""
    html = '<!doctype html><html><head><meta charset="utf-8">' + css + '</head><body>' + str(document.body) + '</body></html>'
    Path(notebook).with_suffix(".html").write_text(html, encoding="utf-8")
    HTML(string=html, base_url=str(ROOT)).write_pdf(str(Path(notebook).with_suffix(".pdf")))
