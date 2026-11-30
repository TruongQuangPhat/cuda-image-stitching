"""Build, dataset, experiments, profiling and report export for Group09_Final.ipynb.

Numerical algorithms stay in C++/CUDA; this module only runs the CLI, checks outputs and prints tables.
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

    def pair(self, a, b, folder, version, runs=RUNS, threshold=3.0, trace=False):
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
        build = json.loads((self.root / "build/final_build_hashes.json").read_text(encoding="utf-8"))
        def current_hashes():
            return {"source_sha256": sources(self.root), "binary_sha256": digest(self.root / "build/stitch")}
        inputs = [{"path": relative(path), "sha256": digest(path)} for path in (a, b)]
        if build != current_hashes():
            raise ValueError("Source hoặc binary đã đổi sau build; cần build lại")
        self.command(args, folder / "run.log")
        if build != current_hashes() or any(entry["sha256"] != digest(self.root / entry["path"]) for entry in inputs):
            raise ValueError("Source, binary hoặc input đã đổi trong lúc đo")
        result = json.loads(metrics.read_text(encoding="utf-8"))
        expected_columns = [*STAGES, "kernel_ms", "h2d_ms", "d2h_ms", "e2e_ms", "device_alloc_ms", "host_output_ms"]
        if (not result.get("success") or result.get("version") != version or result.get("runs") != runs
                or result.get("warmups") != 1 or len(result.get("timings", [])) != runs
                or result.get("timing_columns") != expected_columns
                or not np.isclose(result.get("threshold_px", np.nan), threshold, rtol=0, atol=1e-12)):
            raise ValueError("Metrics không khớp version/runs/threshold hoặc timing schema của lệnh đã chạy")
        values = np.asarray(result["timings"], dtype=float)
        if values.shape != (runs, len(expected_columns)) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Metrics chứa timing thiếu, âm hoặc không hữu hạn")
        with Image.open(b) as image:
            if (result.get("input_width"), result.get("input_height")) != image.size:
                raise ValueError("Kích thước input trong metrics không khớp ảnh B")
        with Image.open(folder / "panorama.ppm") as image:
            if image.size != (result.get("canvas_width"), result.get("canvas_height")):
                raise ValueError("Kích thước panorama không khớp metrics")
            image.save(folder / "panorama.png")
        (folder / "panorama.ppm").unlink()  # lossless PNG kept; raw 4K PPMs (~80 MB each) would fill the disk
        artifacts = ["metrics.json", "panorama.png", *(["trace.json"] if trace else [])]
        measurement = {"schema": "stitch-measurement-v2", "session": SESSION, "version": version,
                       "runs": runs, "threshold_px": threshold, "gpu": result["environment"]["gpu"],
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


def setup():
    command = runner.build()
    commit = source_commit()
    info = {"session": SESSION, "utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
            "python": sys.version, "build_command": command, "source_sha256": sources(),
            "source_ref": SOURCE_REF, "source_commit": commit,
            "gpu": runner.command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]).strip(),
            "compiler": runner.command([os.environ.get("STITCH_NVCC", "nvcc"), "--version"]),
            "runs": RUNS, "warmups": 1}
    (OUT / "environment.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Build thành công. GPU:", info["gpu"])
    print("Source:", SOURCE_REF, "→ commit", commit)
    print("Session:", SESSION)
    print("Mỗi cấu hình: 1 warm-up và", RUNS, "lượt đo trong cùng tiến trình.")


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
        sources_info.append({"pair_id": pair.pair_id, "site": pair.site, "pair_type": pair.pair_type,
                             "ảnh A": f"{pair.a} ({images[0].width}×{images[0].height})",
                             "ảnh B": f"{pair.b} ({images[1].width}×{images[1].height})", "source": pair.source})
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
    print("Mức nào phải phóng LANCZOS vì ảnh gốc nhỏ hơn (upscaled=True):")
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
    with pd.option_context("display.max_columns", None, "display.width", 250):
        display(pd.DataFrame(rows).rename(columns={"descriptor_bit_difference_fraction": "bit_diff", "projection_max_px": "H_max_px"}))
    failures = report_failures(rows, "correctness")
    assert not failures, f"Correctness chưa đạt ({len(failures)} dòng); không dùng speedup để kết luận"


def measure(version):
    inputs = pd.read_csv(OUT / "inputs.csv")
    records, failures, checks = [], [], []
    for row in inputs.itertuples():
        folder = OUT / row.pair_id / row.resolution / f"v{version}"
        try:
            result = runner.pair(ROOT / row.a, ROOT / row.b, folder, version, threshold=threshold(row.width), trace=True)
            for i, values in enumerate(result["timings"], 1):
                records.append({"session": SESSION, "pair_id": row.pair_id, "resolution": row.resolution,
                                "version": version, "run": i, "gpu": result["environment"]["gpu"],
                                **dict(zip(result["timing_columns"], values)),
                                # E2E của lần warm-up (cùng tiến trình), giống nhau cho mọi lượt của một cấu hình.
                                "cold_e2e_ms": result.get("cold_e2e_ms"),
                                "timed_workspace_allocations": result.get("timed_workspace_allocations")})
            if version:
                ref = folder.parent / "v0"
                if (ref / "metrics.json").exists():
                    check = {"pair_id": row.pair_id, "resolution": row.resolution, **compare(ref, folder, row.width)}
                    if version in IDENTICAL_TO:
                        check.update(identical(folder.parent / f"v{IDENTICAL_TO[version]}", folder))
                        check["pass"] = not failed_criteria(check)
                    checks.append(check)
                else:
                    checks.append({"pair_id": row.pair_id, "resolution": row.resolution, "version": version, "pass": False,
                                   "reason": "V0 failed: cannot verify this successful GPU output"})
            print(f"{row.pair_id}/{row.resolution}/V{version}: {result['e2e_mean_ms']:.2f} ms; {result['environment']['gpu']}", flush=True)
        except RuntimeError as error:
            failures.append({"pair_id": row.pair_id, "resolution": row.resolution, "version": version, "reason": str(error)[-1500:]})
            print(f"FAIL {row.pair_id}/{row.resolution}/V{version}: {error}", flush=True)
            if version and (folder.parent / "v0/metrics.json").exists():
                raise AssertionError("V0 thành công nhưng GPU thất bại; cần sửa trước khi benchmark") from error
        pd.DataFrame(records).to_csv(OUT / f"timings_v{version}.csv", index=False)
        (OUT / f"failures_v{version}.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUT / f"checks_v{version}.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    if not records:
        raise RuntimeError(f"Không cấu hình nào của V{version} chạy thành công; xem run.log")
    summary = with_overhead(pd.DataFrame(records)).groupby(["resolution", "gpu"])[["kernel_ms", *PARTS, "e2e_ms"]].mean()
    display(summary)
    if checks:
        with pd.option_context("display.max_columns", None, "display.width", 250):
            display(pd.DataFrame(checks).rename(columns={"pair_id": "Cặp", "resolution": "Mức", "version": "V",
                    "count_equal": "Counts =", "model_equal": "Model =", "grayscale_equal": "Gray =", "pyramid_equal": "Pyramid =", "keypoint_equal": "KP =",
                    "response_max_difference": "Response Δ", "angle_max_difference_rad": "Angle Δ rad",
                    "descriptor_bit_difference_fraction": "Bit Δ", "match_indices_equal": "Pair indices =",
                    "match_distances_equal": "Distances =", "projection_max_px": "H Δ px", "canvas_equal": "Canvas =",
                    "image_mae": "MAE", "identical": f"= V{IDENTICAL_TO.get(version, '')} từng byte", "pass": "Pass"}))
        bad = report_failures(checks, f"V{version}")
        assert not bad, "Có output GPU không nhất quán V0; xem các dòng FAIL ở trên và checks_v*.json"
    if failures:
        display(pd.DataFrame(failures))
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
    """Một trace (warm-up + RUNS lượt) và stats kernel/transfer/CUDA API; trả về manifest của lần chạy."""
    target = OUT / "profiling"
    target.mkdir(parents=True, exist_ok=True)
    relative = lambda path: Path(path).resolve().relative_to(ROOT).as_posix()
    stem = target / f"v{version}_{row.resolution}"
    command = [NSYS, "profile", "--force-overwrite=true", "--trace=cuda,nvtx,osrt", "--output",
               relative(stem), "./build/stitch", relative(ROOT / row.a), relative(ROOT / row.b),
               relative(stem.with_suffix(".ppm")), "--version", str(version), "--runs", str(RUNS),
               "--threshold", str(threshold(row.width))]
    run = {"version": version, "resolution": row.resolution, "pair_id": row.pair_id, "command": command, "success": False}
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
        run.update(success=True, stats_sha256=digest(stats))
    except RuntimeError as error:
        run["reason"] = str(error)
        print("Profiler không chạy được:", error)
    return run


def profile(version):
    """Nsight ngay sau khi đo một version, để mục của bản kế tiếp đọc được trace của bản này."""
    path = OUT / "profiling/commands.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if manifest.get("session") != SESSION:
        manifest = {"session": SESSION, "runs": RUNS, "profiles": []}
    tool = nsys_tool()
    for resolution in PROFILE_SIZES[version]:
        row = profile_row(resolution)
        if not (OUT / row.pair_id / resolution / f"v{version}" / "measurement.json").is_file():
            print(f"Bỏ qua Nsight V{version} {LABELS[resolution]}: {row.pair_id} không chạy thành công ở mức này")
            continue
        run = nsys_profile(version, row, tool)
        manifest["profiles"] = [p for p in manifest["profiles"]
                                if (p["version"], p.get("resolution")) != (version, resolution)] + [run]
        table = kernel_summary(version, resolution) if run["success"] else None
        if table is not None:
            print(f"Nsight V{version} — {row.pair_id}/{LABELS[resolution]}, top 5 kernel "
                  f"(trace gồm warm-up và {RUNS} lượt; cột theo lượt chia cho {RUNS + 1}):")
            display(table.head(5))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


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
    out["ms / lượt"] = out.pop("total_ns") / 1e6 / (RUNS + 1)
    out["lần gọi / lượt"] = out.pop("count") / (RUNS + 1)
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
    if a["Chi tiết"] == "thiếu trace Nsight":
        return f"Thiếu trace Nsight của V{prev} ({resolution}); chỉ có bằng chứng timing ở bảng trên."
    if "kernel" in TARGETS[k]:
        if a["Hạng"] is None:
            return f"Ở bản V{prev} ({resolution}), {a['Mục tiêu']} không xuất hiện trong trace kernel."
        return (f"Ở bản V{prev} ({resolution}), {a['Mục tiêu']} là hạng {a['Hạng']} trong thời gian kernel "
                f"với {a['Tỷ trọng (%)']:.1f}% ({a['Chi tiết']}).")
    return (f"Ở bản V{prev} ({resolution}), {a['Mục tiêu']} là hạng {a['Hạng']} khi so với từng kernel, h2d và từng stage, "
            f"chiếm {a['Tỷ trọng (%)']:.1f}% E2E ({a['Chi tiết']}).")


def bottleneck(k):
    """Bằng chứng trước Vk: timing theo stage của V(k-1), top kernel Nsight của V(k-1), câu kết luận từ dữ liệu."""
    prev, stage = k - 1, TARGET_STAGE[k]
    mean = mean_by_resolution(prev)
    print(f"(i) V{prev}: thời gian trung bình (ms), mọi cặp và {RUNS} lượt. overhead_ms = E2E − stage − h2d − d2h "
          "= device_alloc + host_output + overhead_other.")
    display(mean)
    print(f"Tỷ trọng trong E2E của V{prev} (%):")
    display(100 * mean[[*PARTS, "overhead_ms"]].div(mean.e2e_ms, axis=0))
    print(f"(ii) Nsight V{prev}, cặp chuẩn đầu tiên:")
    for resolution in PROFILE_SIZES[prev]:
        table = kernel_summary(prev, resolution)
        if table is None:
            print(f"Thiếu trace Nsight V{prev} {LABELS[resolution]}.")
            continue
        print(f"Top 5 kernel V{prev} — {LABELS[resolution]}:")
        display(table.head(5))
        if k == 5:
            api = api_summary(prev, resolution)
            if api is not None:
                print(f"cuda_api_sum V{prev} — {LABELS[resolution]} (top 8):")
                display(api.head(8))
    print("(iii) Kết luận từ dữ liệu:")
    shares = ", ".join(f"{100 * mean.loc[r, stage] / mean.loc[r, 'e2e_ms']:.1f}% ở {LABELS[r]}" for r in SIZES if r in mean.dropna().index)
    print(f"Stage {stage} chiếm {shares} trong E2E của V{prev}.")
    primary = ASSUME_SIZE[k]
    for resolution in (primary, *[r for r in PROFILE_SIZES[prev] if r != primary]):
        a = assumption(k, resolution)
        print(assumption_sentence(k, a))
        if resolution == primary and a["Đúng giả định"] is False:
            print(f"CẢNH BÁO: ở V{prev} ({LABELS[resolution]}) thành phần lớn nhất là {a['Lớn nhất']}, không phải "
                  f"{a['Mục tiêu']}. V{k} nhắm một thành phần không đứng đầu trong dữ liệu này.")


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
    """Thời gian từng stage theo độ phân giải, stage chi phối và panorama của cặp chuẩn đầu tiên ở 1080p."""
    mean = mean_by_resolution(version)
    display(mean[[*STAGES, "e2e_ms"]])
    for resolution in SIZES:
        if resolution not in mean.dropna(subset=["e2e_ms"]).index:
            continue
        row = mean.loc[resolution]
        top = row[STAGES].idxmax()
        print(f"V{version} ở {LABELS[resolution]}: E2E {row.e2e_ms:.2f} ms; stage chi phối là {top} với {row[top]:.2f} ms "
              f"({100 * row[top] / row.e2e_ms:.1f}% E2E).")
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
    display(table)
    stages = (base[STAGES] / current[STAGES]).rename(columns=lambda c: f"{c} ×")
    stages.index = [LABELS[r] for r in stages.index]
    print(f"Speedup từng stage của V{version} so V0:")
    display(stages)
    for label, row in table.dropna().iterrows():
        print(f"{label}: V{version} chạy E2E {row[f'E2E V{version}']:.2f} ms, nhanh hơn V0 ×{row['Speedup so V0']:.1f}.")


def optimization_analysis(k):
    """Speedup stage mục tiêu, E2E so bản trước và so V0, đối chiếu Amdahl bằng tỷ trọng đã đo."""
    prev, stage = k - 1, TARGET_STAGE[k]
    frames = {v: with_overhead(pd.read_csv(OUT / f"timings_v{v}.csv")).groupby(["pair_id", "resolution"])[[*PARTS, "overhead_ms", "alloc_path_ms", "e2e_ms"]].mean()
              for v in (0, prev, k)}
    common = frames[0].index.intersection(frames[prev].index).intersection(frames[k].index)
    rows, notes = [], []
    for resolution in SIZES:
        keys = [key for key in common if key[1] == resolution]
        if not keys:
            continue
        before, after, base = (frames[v].loc[keys].mean() for v in (prev, k, 0))
        s, f = ratio(before[stage], after[stage]), ratio(before[stage], before.e2e_ms)
        predicted = 1 / ((1 - f) + f / s) if s and not math.isnan(s) else math.nan
        limit = 1 / (1 - f) if f < 1 else math.inf
        measured, versus0 = ratio(before.e2e_ms, after.e2e_ms), ratio(base.e2e_ms, after.e2e_ms)
        rows.append({"Mức": LABELS[resolution], f"{stage} V{prev}": before[stage], f"{stage} V{k}": after[stage],
                     "Speedup stage": s, f"Tỷ trọng V{prev} (%)": 100 * f, "Amdahl tối đa": limit,
                     "Amdahl dự đoán": predicted, f"E2E V{prev}": before.e2e_ms, f"E2E V{k}": after.e2e_ms,
                     f"Speedup so V{prev}": measured, "Speedup so V0": versus0})
        others = (after - before)[[p for p in PARTS if p != stage and p not in COMPOSITE.get(stage, [])]]
        moved = others.abs().idxmax()
        verb = "giảm" if after[stage] < before[stage] else "tăng"
        sentence = (f"{LABELS[resolution]}: {stage} {verb} từ {before[stage]:.2f} ms còn {after[stage]:.2f} ms (×{s:.2f}). "
                    f"Ở V{prev} stage này chiếm {100 * f:.1f}% E2E; theo Amdahl E2E nhanh hơn tối đa ×{limit:.2f}; "
                    f"với speedup stage đo được, dự đoán ×{predicted:.2f}. Đo được ×{measured:.2f} so V{prev} và ×{versus0:.2f} so V0.")
        if measured < 0.95 * predicted:
            sentence += f" E2E thấp hơn dự đoán; phần ngoài stage mục tiêu đổi nhiều nhất là {moved} ({others[moved]:+.2f} ms)."
        elif measured > 1.05 * predicted:
            sentence += f" E2E cao hơn dự đoán vì phần ngoài stage mục tiêu cũng giảm, nhiều nhất là {moved} ({others[moved]:+.2f} ms)."
        else:
            sentence += " E2E khớp dự đoán Amdahl trong 5%."
        notes.append(sentence)
    display(pd.DataFrame(rows).set_index("Mức"))
    for sentence in notes:
        print(sentence)


def results():
    import matplotlib.pyplot as plt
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
    display(comparison)
    print("Speedup dùng E2E mean theo từng cặp; ô thiếu là cấu hình thất bại, không điền thời gian giả.")
    complete = pivot.dropna()
    if complete.empty:
        raise AssertionError("Không có cấu hình thành công chung mọi version")
    aggregate = complete.groupby(level="resolution").mean().reindex(SIZES)
    aggregate.index = [LABELS[r] for r in aggregate.index]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    aggregate.plot.bar(ax=axes[0], ylabel="E2E mean (ms)", title="Cùng tập cặp ảnh thành công ở mọi version", logy=True)
    speed = aggregate.copy()
    for v in VERSIONS:
        speed[v] = aggregate[0] / aggregate[v]
    speed.plot.bar(ax=axes[1], ylabel="Speedup E2E so V0", title="Tỷ số của thời gian trung bình", logy=True)
    fig.tight_layout(); fig.savefig(OUT / "comparison.png", dpi=160); display(fig); plt.close(fig)
    best = int(aggregate.mean().idxmin())
    comparable = data.set_index(["pair_id", "resolution"])
    selected = comparable[comparable.version == best].loc[complete.index].groupby("resolution")[PARTS].mean().reindex(SIZES)
    selected.index = [LABELS[r] for r in selected.index]
    ax = selected.plot.bar(stacked=True, figsize=(9, 4), ylabel="ms",
                           title=f"Breakdown V{best} — bản có E2E trung bình thấp nhất (stage, transfer, overhead)")
    ax.figure.tight_layout(); ax.figure.savefig(OUT / "breakdown.png", dpi=160); display(ax.figure); plt.close(ax.figure)
    print(f"Breakdown V{best} (ms): p1–p6 là stage event, h2d/d2h là transfer, overhead là phần còn lại của E2E.")
    display(selected)
    print("Mean/min/std E2E (ms) trên các lượt lặp của cùng cặp ảnh, độ phân giải và version:")
    display(means)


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
        head = (f"{pair}/{LABELS[resolution]}: V{k} chậm hơn V{k-1} theo mean ({b['mean']:.2f} so với {a['mean']:.2f} ms; "
                f"std {b['std']:.2f} và {a['std']:.2f} ms). ")
        if not real:
            verdict = "dao động giữa các lượt"
            note = (f"Min của V{k} vẫn thấp hơn ({b['min']:.2f} ≤ {a['min']:.2f} ms): chênh lệch mean đến từ dao động giữa "
                    f"các lượt; thành phần dao động nhiều nhất là {moved} ({delta[moved]:+.2f} ms).")
        elif same:
            verdict = "dao động giữa các tiến trình đo"
            note = (f"Min cũng chậm hơn ({b['min']:.2f} > {a['min']:.2f} ms). V{k} cho output giống V{k-1} từng byte; "
                    f"chênh lệch nằm ở {moved} ({delta[moved]:+.2f} ms), do dao động giữa các tiến trình đo, "
                    f"không đến từ phép tính.")
        elif in_target or target is None:
            verdict = f"chênh lệch thật do V{k}"
            note = (f"Min cũng chậm hơn ({b['min']:.2f} > {a['min']:.2f} ms): chênh lệch thật do V{k}; "
                    f"thành phần đổi nhiều nhất là {moved} ({delta[moved]:+.2f} ms).")
        else:
            verdict = f"dao động ở {moved}, thành phần V{k} không sửa"
            note = (f"Min cũng chậm hơn ({b['min']:.2f} > {a['min']:.2f} ms). Chênh lệch nằm ở {moved} "
                    f"({delta[moved]:+.2f} ms), thành phần V{k} không sửa, do dao động giữa các tiến trình đo.")
        if target:
            note += f" Stage mục tiêu của V{k} là {target}: {before[target]:.2f} → {after[target]:.2f} ms."
        notes.append(head + note)
        cases.append({"Cặp": pair, "Mức": LABELS[resolution], "So sánh": f"V{k} vs V{k-1}",
                      "mean trước": a["mean"], "mean sau": b["mean"], "min trước": a["min"], "min sau": b["min"],
                      "std trước": a["std"], "std sau": b["std"], "Thành phần đổi nhiều nhất": moved, "Δ (ms)": delta[moved],
                      "Stage mục tiêu trước → sau": target_change, "Min cũng chậm hơn": real,
                      "Output giống bản trước từng byte": same, "Kết luận": verdict})
    if not cases:
        print("Không có cấu hình nào mà bản sau chậm hơn bản trước theo E2E mean.")
        return
    with pd.option_context("display.max_columns", None, "display.width", 250):
        display(pd.DataFrame(cases))
    for note in notes:
        print(note)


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
    failures = [f for v in VERSIONS for f in json.loads((OUT / f"failures_v{v}.json").read_text())]
    if failures:
        display(pd.DataFrame(failures))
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
    show_images("Failure control — ảnh tổng hợp không có góc", [("Ảnh A", left), ("Ảnh B", right)])
    display(pd.DataFrame(reasons))
    print("Hai ảnh một màu không chứa góc FAST. Mọi bản dừng trước warping vì không đủ correspondences để ước lượng H.")


def inlier_spread():
    """Keypoints, matches, inliers, reprojection và độ phân tán không gian của inliers trên ảnh A, mọi cặp và mức."""
    inputs = pd.read_csv(OUT / "inputs.csv")
    failures = {(f["pair_id"], f["resolution"]): f["reason"] for v in VERSIONS
                for f in json.loads((OUT / f"failures_v{v}.json").read_text())}
    rows = []
    for row in inputs.itertuples():
        folder = next((OUT / row.pair_id / row.resolution / f"v{v}" for v in VERSIONS
                       if (OUT / row.pair_id / row.resolution / f"v{v}" / "trace.json").is_file()), None)
        base = {"Cặp": row.pair_id, "Loại": row.pair_type, "Mức": LABELS[row.resolution]}
        if folder is None:
            rows.append({**base, "Bản": "—", "Kết quả": "thất bại", "Lý do": failures.get((row.pair_id, row.resolution), "")[-160:]})
            continue
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        trace = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
        a = np.array([trace["a"][i][:2] for i, j, *_ in trace["matches"]], dtype=float).reshape(-1, 2)
        b = np.array([trace["b"][j][:2] for i, j, *_ in trace["matches"]], dtype=float).reshape(-1, 2)
        h = np.asarray(metrics["H_B_to_A"], dtype=float).reshape(3, 3)
        p = h @ np.c_[b, np.ones(len(b))].T
        error = np.linalg.norm((p[:2] / p[2]).T - a, axis=1) if len(b) else np.zeros(0)
        points = a[error <= threshold(row.width)]
        if len(points):
            (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
            bbox = 100 * (x1 - x0) * (y1 - y0) / (row.width * row.height)
            cells = len({(min(int(4 * x / row.width), 3), min(int(4 * y / row.height), 3)) for x, y in points})
        else:
            bbox, cells = 0.0, 0
        rows.append({**base, "Bản": folder.name.upper(), "Kết quả": "thành công",
                     "Keypoints A": metrics["keypoints_a"], "Keypoints B": metrics["keypoints_b"],
                     "Matches": metrics["matches"], "Inliers": metrics["inliers"],
                     "Reprojection (px)": metrics["mean_reprojection_px"],
                     "BBox inlier (% ảnh A)": bbox, "Ô lưới 4×4 có inlier": cells})
    display(pd.DataFrame(rows))
    print("BBox và lưới 4×4 tính trên ảnh A từ trace: inlier là match có sai số chiếu B→A ≤ ngưỡng RANSAC của mức đó với H cuối. "
          "Cột Inliers là số RANSAC báo trong metrics.")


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
    display(table)
    for label, r in table.iterrows():
        saved = {name: r[f"{name} V4"] - r[f"{name} V5"] for name in ("device_alloc", "host_output", "d2h")}
        total = r["E2E warm V4"] - r["E2E warm V5"]
        print(f"{label}: E2E warm {r['E2E warm V4']:.2f} → {r['E2E warm V5']:.2f} ms (tiết kiệm {total:.2f} ms, "
              f"×{ratio(r['E2E warm V4'], r['E2E warm V5']):.2f}); trong đó host_output {saved['host_output']:.2f} ms, "
              f"d2h {saved['d2h']:.2f} ms, device_alloc {saved['device_alloc']:.2f} ms. "
              f"E2E cold {r['E2E cold V4']:.2f} → {r['E2E cold V5']:.2f} ms: lần gọi đầu của V5 vẫn trả chi phí cấp phát workspace.")
    for resolution in ("large", "small"):
        calls = {v: api_summary(v, resolution) for v in (4, 5)}
        have = {v: c.loc[ALLOC_GROUP] for v, c in calls.items() if c is not None and ALLOC_GROUP in c.index}
        pinned = {v: c.loc[[n for n in c.index if n.startswith("cudaMallocHost")]]["lần gọi / lượt"].sum()
                  for v, c in calls.items() if c is not None}
        if have or pinned:
            print(f"Nsight {LABELS[resolution]} (số lần gọi chia cho {RUNS + 1} lần cudaPipeline của trace, gồm warm-up): " + "; ".join(
                f"V{v} cudaMalloc/cudaFree {have[v]['lần gọi / lượt']:.2f} lần/lượt, cudaMallocHost {pinned.get(v, 0):.2f} lần/lượt"
                for v in sorted(have)))
    data = pd.read_csv(OUT / "timings_v5.csv")
    if "timed_workspace_allocations" in data:
        print(f"Số lần cấp phát của workspace trong các lượt đo V5 (không tính warm-up): tối đa "
              f"{int(data.timed_workspace_allocations.max())} trên mọi cặp và mức.")
    print("Tối ưu này có ích khi cùng một tiến trình ghép nhiều lần với kích thước tương tự (chuỗi ảnh, video, "
          "nhiều lượt đo): chi phí cấp phát chỉ trả một lần ở lần gọi đầu.")


def best_version(resolution="large"):
    means = {v: mean_by_resolution(v).loc[resolution, "e2e_ms"] for v in GPU_VERSIONS}
    return min(means, key=means.get)


def next_steps():
    """Số liệu cho hướng tiếp theo từ bản có E2E thấp nhất ở 4K: H2D đầu vào, blur, P1–P3 của hai ảnh."""
    best = best_version()
    m = mean_by_resolution(best).loc["large"]
    print(f"Bản có E2E thấp nhất ở 4K là V{best} ({m.e2e_ms:.2f} ms).")
    print(f"H2D ảnh đầu vào (pageable): {m.h2d_ms:.2f} ms ({100 * m.h2d_ms / m.e2e_ms:.1f}% E2E) → pinned staging cho input.")
    table = kernel_summary(best, "large")
    if table is not None and "blur" in table.index:
        print(f"blur: hạng {int(table.loc['blur', 'hạng'])} trong Nsight 4K với {table.loc['blur', '% thời gian kernel']:.1f}% thời gian "
              f"kernel ({table.loc['blur', 'ms / lượt']:.2f} ms/lượt) → shared-memory tiling.")
    early = m.p1_ms + m.p2_ms + m.p3_ms
    print(f"P1–P3 của hai ảnh chạy nối tiếp: {early:.2f} ms ({100 * early / m.e2e_ms:.1f}% E2E) → hai CUDA stream, mỗi ảnh một stream.")


def lessons():
    """Số liệu cho phần kết luận, sinh từ các bảng đã đo."""
    means = {v: mean_by_resolution(v) for v in VERSIONS}
    for k in GPU_VERSIONS[1:]:
        stage, before, after = TARGET_STAGE[k], means[k - 1].loc["large"], means[k].loc["large"]
        print(f"{VERSIONS[k]}: ở 4K, {stage} ×{ratio(before[stage], after[stage]):.2f} và E2E "
              f"×{ratio(before.e2e_ms, after.e2e_ms):.2f} so V{k-1}.")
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
    if all(c is not None and ALLOC_GROUP in c.index for c in calls.values()):
        print(f"cudaMalloc/cudaFree mỗi lượt ở 4K: V4 {calls[4].loc[ALLOC_GROUP, 'lần gọi / lượt']:.0f} lần, "
              f"V5 {calls[5].loc[ALLOC_GROUP, 'lần gọi / lượt']:.2f} lần (tính cả warm-up).")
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
    verified = set()
    for p in manifest.get("profiles", []):
        stats = OUT / f"profiling/v{p['version']}_{p.get('resolution')}_stats.txt"
        if p["success"] and p.get("resolution") == "large" and stats.is_file() and p["stats_sha256"] == digest(stats):
            verified.add(p["version"])
    if manifest.get("session") != SESSION or verified != set(GPU_VERSIONS):
        blockers.append("Thiếu trace Nsight 4K của một số bản GPU trong phiên hiện tại")
    readiness = {"session": SESSION, "automatic_checks_passed": not blockers, "blockers": blockers}
    (OUT / "readiness.json").write_text(json.dumps(readiness, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Source:", environment.get("source_ref"), "@", environment.get("source_commit"))
    print("Đã kiểm tra source, input hashes, đủ cấu hình thành công/thất bại, correctness và trace Nsight.")
    for blocker in blockers:
        print("Chưa đạt:", blocker)


def export():
    """Lưu notebook có outputs, xuất HTML/PDF, đóng gói ZIP, in đường dẫn và kích thước; trên Colab tải các file về máy."""
    if any(c.get("execution_count") is None for c in report["cells"] if c["cell_type"] == "code"):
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
