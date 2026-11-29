"""Build, dataset, experiments and report export for Group09_Final.ipynb.

Numerical algorithms stay in C++/CUDA. CMU is explicitly temporary development data.
"""
import csv
import hashlib
import json
import os
import platform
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
VERSIONS = {0: "V0 — Tuần tự", 1: "V1 — CUDA cơ bản", 2: "V2 — Gom corner trước sort", 3: "V3 — Warp chấm inlier",
            4: "V4 — Render FP32", 5: "V5 — Harris tổng số nguyên", 6: "V6 — Gom cấp phát (arena + Thrust allocator)"}
GPU_VERSIONS = [v for v in VERSIONS if v]
# overhead_ms = E2E ngoài mọi stage event và transfer (xem with_overhead).
TARGET_STAGE = {2: "p2_ms", 3: "p5_ms", 4: "p6_ms", 5: "p2_ms", 6: "overhead_ms"}
# V6 chỉ đổi nơi lấy bộ nhớ thiết bị, nên output phải giống hệt bản trước từng byte.
IDENTICAL_TO = {6: 5}
STAGES = [f"p{i}_ms" for i in range(1, 7)]
RUNS = 5
DATASET_URL = "https://drive.usercontent.google.com/download?id=11Nbg77zkOizdNcY5vEmlybP60KTv5NUk&export=download&confirm=t"
DATASET_HASH = "2097dc6eeb3d339731541f94df0d3f44694b447bd6f5b9c66699559ac7269827"
SESSION = str(uuid.uuid4())
NSYS = os.environ.get("STITCH_NSYS", "nsys")
SOURCE_PIN = None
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
        files = ["main.cu", "pipeline.cpp", "stb_impl.cpp", "v0_stitching.cpp", "orb.cpp", "matching.cpp",
                 "homography.cpp", "warping.cpp", "blending.cpp"]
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
        expected_columns = [*STAGES, "kernel_ms", "h2d_ms", "d2h_ms", "e2e_ms"]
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


def initialize(root, source_pin=None):
    global ROOT, OUT, runner, report, SOURCE_PIN
    ROOT = Path(root).resolve()
    OUT = ROOT / "output/final"
    OUT.mkdir(parents=True, exist_ok=True)
    runner = Runner(ROOT)
    SOURCE_PIN = source_pin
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


def setup():
    command = runner.build()
    info = {"session": SESSION, "utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
            "python": sys.version, "build_command": command, "source_sha256": sources(),
            "gpu": runner.command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]).strip(),
            "compiler": runner.command([os.environ.get("STITCH_NVCC", "nvcc"), "--version"]),
            "runs": RUNS, "warmups": 1, "dataset_temporary": None, "source_pin": SOURCE_PIN}
    (OUT / "environment.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Build thành công. GPU:", info["gpu"])
    print("Session:", SESSION)
    print("Mỗi cấu hình: 1 warm-up và", RUNS, "lượt đo trong cùng tiến trình.")


def prepare_dataset():
    folder = ROOT / "dataset"
    manifest = folder / "pairs.csv"
    team_archive = next((p for p in (ROOT / "Group09_Dataset.zip", ROOT.parent / "Group09_Dataset.zip") if p.is_file()), None)
    if team_archive is not None:
        # An explicitly uploaded replacement must take precedence over cached CMU.
        extract(team_archive, ROOT)
    if not manifest.exists() and not (folder / "metadata.csv").exists():
        candidates = [ROOT / "ImageStitching_Team_Dataset.zip", ROOT.parent / "ImageStitching_Team_Dataset.zip"]
        archive = next((p for p in candidates if p.is_file()), None)
        if archive is None:
            import urllib.request
            archive = ROOT / "dataset_download.zip"
            try:
                with urllib.request.urlopen(DATASET_URL, timeout=60) as response, archive.open("wb") as out:
                    shutil.copyfileobj(response, out)
                if digest(archive) != DATASET_HASH:
                    raise ValueError("Dataset CMU tải về không đúng checksum")
            except Exception:
                from google.colab import files
                print("Chọn ZIP chứa dataset/pairs.csv và ảnh gốc, hoặc ZIP CMU tạm.")
                uploaded = files.upload()
                if len(uploaded) != 1:
                    raise ValueError("Chọn đúng một ZIP dataset")
                archive = ROOT / next(iter(uploaded))
                archive.write_bytes(next(iter(uploaded.values())))
        extract(archive, ROOT)
    if not manifest.exists():
        old = pd.read_csv(folder / "metadata.csv").drop_duplicates("pair_id")
        rows = [{"pair_id": row.pair_id, "site": row.site, "pair_type": row.pair_type,
                 "a": row.source_a, "b": row.source_b, "temporary": True,
                 "source": row.source_url} for row in old.itertuples()]
        pd.DataFrame(rows).to_csv(manifest, index=False)
    pairs = pd.read_csv(manifest, keep_default_na=False)
    required = {"pair_id", "site", "pair_type", "a", "b", "temporary", "source"}
    if not required.issubset(pairs.columns):
        raise ValueError("pairs.csv cần các cột: " + ", ".join(sorted(required)))
    assert not pairs.pair_id.duplicated().any() and len(pairs) >= 4
    assert pairs[pairs.pair_type == "standard"].site.nunique() >= 3
    assert (pairs.pair_type == "challenging").any()
    assert set(pairs.pair_type).issubset({"standard", "challenging"})
    records = []
    for pair in pairs.itertuples():
        if not pair.pair_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in pair.pair_id):
            raise ValueError("pair_id chỉ dùng chữ, số, _ hoặc -")
        flag = str(pair.temporary).lower()
        if flag not in ("true", "false", "1", "0", "yes", "no"):
            raise ValueError("temporary phải là true/false")
        temporary = flag in ("true", "1", "yes")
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
                            "temporary": temporary, "upscaled": bool(upscaled), "source": pair.source,
                            "source_a_sha256": hashes[0], "source_b_sha256": hashes[1],
                            "a": str((destination / "a.ppm").relative_to(ROOT)),
                            "b": str((destination / "b.ppm").relative_to(ROOT))})
    pd.DataFrame(records).to_csv(OUT / "inputs.csv", index=False)
    environment = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
    environment["dataset_temporary"] = any(r["temporary"] for r in records)
    environment["input_sha256"] = {r[side]: digest(ROOT / r[side]) for r in records for side in ("a", "b")}
    (OUT / "environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
    if environment["dataset_temporary"]:
        print("Có cặp dữ liệu công khai (cờ temporary=True):", ", ".join(sorted({r["pair_id"] for r in records if r["temporary"]})))
    if any(r["upscaled"] for r in records):
        print("Cột upscaled=True: ảnh nguồn nhỏ hơn kích thước đích nên được phóng LANCZOS; nội dung không tăng chi tiết, chỉ tăng tải tính toán.")
    display(pd.DataFrame(records)[["pair_id", "site", "pair_type", "resolution", "width", "height", "temporary", "upscaled"]])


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
    same = ("inputs", "runs", "threshold_px", "gpu", "source_sha256", "binary_sha256", "session")
    if (ref["version"] != 0 or cur["version"] not in GPU_VERSIONS
            or any(ref_run[key] != cur_run[key] for key in same)
            or ref["input_width"] != width or cur["input_width"] != width or ref["input_height"] != cur["input_height"]):
        raise ValueError("Không thể đối chiếu CPU/GPU khác input, tham số, binary hoặc phiên đo")
    row = {"version": cur["version"], "count_equal": all(ref[k] == cur[k] for k in ("keypoints_a", "keypoints_b", "matches", "inliers"))}
    row["grayscale_equal"] = all(a["grayscale_hash_" + s] == b["grayscale_hash_" + s] for s in ("a", "b"))
    row["pyramid_equal"] = all(a["pyramid_hashes_" + s] == b["pyramid_hashes_" + s] for s in ("a", "b"))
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
    # Published acceptance policy, independent of measured outcomes.
    row["pass"] = bool(all(row[key] for key in ("count_equal", "grayscale_equal", "pyramid_equal", "keypoint_equal", "match_indices_equal"))
                       and row["response_max_difference"] <= 1e-7 and row["angle_max_difference_rad"] <= 1e-5
                       and row["descriptor_bit_difference_fraction"] <= 0.001
                       and row["projection_max_px"] <= 1.0 and row["canvas_equal"] and row["image_mae"] <= 1.0
                       and (truth is None or row["truth_max_px"] < 6.0))
    return row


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
                row["pass"] = row["pass"] and row["identical"]
            rows.append({"case": Path(folder).name, **row})
    pd.DataFrame(rows).to_csv(OUT / "correctness.csv", index=False)
    display(pd.DataFrame(rows).rename(columns={"descriptor_bit_difference_fraction": "bit_diff", "projection_max_px": "H_max_px", "truth_max_px": "truth_max_px"}))
    assert all(row["pass"] for row in rows), "Correctness chưa đạt; không dùng speedup để kết luận"


def measure(version):
    inputs = pd.read_csv(OUT / "inputs.csv")
    records, failures, checks = [], [], []
    for row in inputs.itertuples():
        folder = OUT / row.pair_id / row.resolution / f"v{version}"
        try:
            result = runner.pair(ROOT / row.a, ROOT / row.b, folder, version, threshold=3.0 * row.width / 800, trace=True)
            for i, values in enumerate(result["timings"], 1):
                records.append({"session": SESSION, "pair_id": row.pair_id, "resolution": row.resolution,
                                "version": version, "run": i, "gpu": result["environment"]["gpu"],
                                **dict(zip(result["timing_columns"], values))})
            if version:
                ref = folder.parent / "v0"
                if (ref / "metrics.json").exists():
                    check = {"pair_id": row.pair_id, "resolution": row.resolution, **compare(ref, folder, row.width)}
                    if version in IDENTICAL_TO:
                        check.update(identical(folder.parent / f"v{IDENTICAL_TO[version]}", folder))
                        check["pass"] = check["pass"] and check["identical"]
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
    summary = pd.DataFrame(records).groupby(["resolution", "gpu"])[STAGES + ["kernel_ms", "h2d_ms", "d2h_ms", "e2e_ms"]].mean()
    display(summary)
    if checks:
        display(pd.DataFrame(checks).rename(columns={"pair_id": "Cặp", "resolution": "Mức", "version": "V",
                    "count_equal": "Counts =", "grayscale_equal": "Gray =", "pyramid_equal": "Pyramid =", "keypoint_equal": "KP =",
                    "response_max_difference": "Response Δ", "angle_max_difference_rad": "Angle Δ rad",
                    "descriptor_bit_difference_fraction": "Bit Δ", "match_indices_equal": "Pair indices =",
                    "match_distances_equal": "Distances =", "projection_max_px": "H Δ px", "canvas_equal": "Canvas =",
                    "image_mae": "MAE", "identical": f"= V{IDENTICAL_TO.get(version, '')} từng byte", "pass": "Pass"}))
        assert all(c["pass"] for c in checks), "Có output GPU không nhất quán V0; xem checks_v*.json"
    if failures:
        display(pd.DataFrame(failures))


def with_overhead(data):
    """E2E không nằm trong stage event hay transfer nào: cấp phát workspace trước H2D, launch/host work giữa các timer."""
    data = data.copy()
    data["overhead_ms"] = data.e2e_ms - data.kernel_ms - data.h2d_ms - data.d2h_ms
    return data


def bottleneck(version, stage):
    data = with_overhead(pd.read_csv(OUT / f"timings_v{version}.csv"))
    extra = [] if stage in STAGES else ["kernel_ms", "h2d_ms", "d2h_ms", stage]
    mean = data.groupby("resolution")[STAGES + extra + ["e2e_ms"]].mean().reindex(SIZES)
    mean["stage_target"] = stage
    mean["target_fraction_pct"] = mean[stage] / mean.e2e_ms * 100
    mean["dominant_stage"] = mean[STAGES].idxmax(axis=1)
    display(mean)
    print("Đây là bằng chứng timing của bản trước, không phải kết quả profiler Nsight.")
    print("Nếu stage mục tiêu không chi phối E2E, tối ưu này chỉ là tối ưu cục bộ; phân tích giới hạn theo tỷ trọng đo được.")


def implementation(version):
    if version == 0:
        path, names = ROOT / "src/pipeline.cpp", ["PipelineResult sequential("]
    else:
        path = ROOT / "src/cuda_stitching.cu"
        names = {1: ["__global__ void grayscale(", "__global__ void matchBasic(", "__global__ void hypotheses(", "__global__ void render("],
                 2: ["__global__ void compactCorners("], 3: ["__global__ void scoreWarps("],
                 4: ["__device__ bool sampleF(", "__global__ void renderFp32("], 5: ["__global__ void harrisNms("],
                 6: ["class Arena", "class ThrustScratch", "struct ThrustAllocator", "template<class T, class Order> void sortRange("]}[version]
    text = path.read_text(encoding="utf-8")
    for name in names:
        start = text.index(name)
        end = text.index("\n}", start) + 2
        display(HTML(code_html(text[start:end])))


def code_html(source):
    # IPython Code emits global .output_html CSS, breaking Colab's dark theme.
    return ('<pre style="white-space:pre-wrap;overflow-wrap:anywhere;background:transparent;color:inherit">'
            '<code style="background:transparent;color:inherit">' + escape(source) + '</code></pre>')


def version(number):
    implementation(number)
    measure(number)


def optimization_analysis(version):
    previous = with_overhead(pd.read_csv(OUT / f"timings_v{version-1}.csv"))
    current = with_overhead(pd.read_csv(OUT / f"timings_v{version}.csv"))
    stage = TARGET_STAGE[version]
    old = previous.groupby(["pair_id", "resolution"])[[stage, "e2e_ms"]].mean()
    new = current.groupby(["pair_id", "resolution"])[[stage, "e2e_ms"]].mean()
    joined = old.join(new, lsuffix="_before", rsuffix="_after", how="inner")
    joined["stage_speedup"] = joined[stage + "_before"] / joined[stage + "_after"]
    joined["e2e_speedup"] = joined.e2e_ms_before / joined.e2e_ms_after
    joined["target_fraction_pct"] = 100 * joined[stage + "_before"] / joined.e2e_ms_before
    display(joined)
    print("Giá trị < 1 là chậm hơn. target_fraction_pct là tỷ trọng stage mục tiêu trong E2E của bản trước (giới hạn Amdahl).")
    summary = joined.groupby(level="resolution")[["stage_speedup", "e2e_speedup", "target_fraction_pct"]].mean().reindex(SIZES)
    print("Trung bình theo độ phân giải:")
    display(summary)


def results():
    import matplotlib.pyplot as plt
    frames = [pd.read_csv(OUT / f"timings_v{v}.csv") for v in VERSIONS]
    data = pd.concat(frames, ignore_index=True)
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
    print("Speedup dùng E2E, theo từng cặp; ô thiếu là cấu hình thất bại, không điền thời gian giả.")
    complete = pivot.dropna()
    if complete.empty:
        raise AssertionError("Không có cấu hình thành công chung mọi version")
    aggregate = complete.groupby(level="resolution").mean().reindex(SIZES)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    aggregate.plot.bar(ax=axes[0], ylabel="E2E mean (ms)", title="Cùng tập cặp ảnh thành công ở mọi version")
    speed = aggregate.copy()
    for v in VERSIONS:
        speed[v] = aggregate[0] / aggregate[v]
    speed.plot.bar(ax=axes[1], ylabel="Speedup E2E so V0", title="Tỷ số của thời gian trung bình")
    fig.tight_layout(); fig.savefig(OUT / "comparison.png", dpi=160); display(fig); plt.close(fig)
    best = int(aggregate.mean().idxmin())
    comparable = data.set_index(["pair_id", "resolution"])
    selected = comparable[comparable.version == best].loc[complete.index].groupby("resolution")[STAGES].mean().reindex(SIZES)
    ax = selected.plot.bar(stacked=True, figsize=(9, 4), ylabel="ms", title=f"Breakdown V{best} — bản E2E thấp nhất trung bình ba mức")
    ax.figure.tight_layout(); ax.figure.savefig(OUT / "breakdown.png", dpi=160); display(ax.figure); plt.close(ax.figure)
    print("kernel_ms là tổng khoảng CUDA events của các stage, có dispatch/Thrust gaps. Nsight báo duration thuần theo kernel.")
    print("Mean/min/std E2E (ms) tính trên các lượt lặp của cùng cặp ảnh, độ phân giải và version.")
    display(means)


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
    print("Đọc cặp challenging theo độ trùng cạnh, ghosting, độ méo phối cảnh và đường nối.")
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
    print("Hai ảnh một màu không chứa góc FAST. Các bản đều dừng trước warping vì không đủ correspondences để ước lượng H.")


def short_stats(text, rows=8, width=150):
    """Keep each Nsight table's header and top rows; full text stays in profiling/v*_stats.txt."""
    kept, body = [], None
    for line in text.splitlines():
        if line.strip().startswith("** "):
            kept.append(line.strip()); body = None
        elif line.strip().startswith("Time (%)"):
            kept.append(line[:width]); body = 0
        elif body is not None and line.strip() and not line.strip().startswith("--"):
            if body < rows:
                kept.append(line[:width])
            body += 1
    return "\n".join(kept)


def nsys_tool():
    if runner.prefix:
        try:
            return runner.command(["which", NSYS]).strip()
        except RuntimeError:
            return None
    return shutil.which(NSYS)


def profile_input(versions):
    """Cặp chuẩn lớn nhất đã đo đủ các version cần profile, để mọi trace dùng cùng input."""
    inputs = pd.read_csv(OUT / "inputs.csv")
    candidates = inputs[inputs.pair_type == "standard"]
    rows = (row for level in reversed(SIZES) for row in candidates[candidates.resolution == level].itertuples()
            if all((OUT / row.pair_id / row.resolution / f"v{v}" / "measurement.json").is_file() for v in versions))
    row = next(rows, None)
    if row is None:
        raise RuntimeError("Thiếu cặp chuẩn đã chạy mọi version để profile cùng input")
    return row


def nsys_profile(version, row, tool):
    """Một trace Nsight (warm-up + RUNS lượt) và stats kernel/transfer/CUDA API; trả về (manifest, stats text)."""
    target = OUT / "profiling"
    target.mkdir(exist_ok=True)
    relative = lambda path: Path(path).resolve().relative_to(ROOT).as_posix()
    stem = target / f"v{version}"
    command = [NSYS, "profile", "--force-overwrite=true", "--trace=cuda,nvtx,osrt", "--output",
               relative(stem), "./build/stitch", relative(ROOT / row.a), relative(ROOT / row.b),
               relative(stem.with_suffix(".ppm")), "--version", str(version), "--runs", str(RUNS),
               "--threshold", str(3 * row.width / 800)]
    run = {"version": version, "command": command, "success": False}
    stats = target / f"v{version}_stats.txt"
    stats.unlink(missing_ok=True)
    output = None
    if tool:
        try:
            runner.command(command, target / f"v{version}.log")
            runner.command([NSYS, "stats", "--force-export=true", "--report", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum",
                            relative(stem.with_suffix(".nsys-rep"))], stats)
            stem.with_suffix(".ppm").unlink(missing_ok=True)  # panorama already measured; saves disk
            stem.with_suffix(".sqlite").unlink(missing_ok=True)
            output = stats.read_text(encoding="utf-8")
            expected = ["harrisNms", "hypotheses", *(["scoreWarps"] if version >= 3 else []),
                        "renderFp32" if version >= 4 else "render("]
            if any(kernel not in output for kernel in expected) or "Total Time (ns)" not in output:
                raise RuntimeError("Nsight chưa thu đủ kernel events")
            run.update(success=True, stats_sha256=digest(stats))
        except RuntimeError as error:
            run["reason"] = str(error)
            output = None
            print("Profiler không chạy được; giữ log và timing evidence:", error)
    else:
        run["reason"] = "Không tìm thấy Nsight Systems"
        print(run["reason"])
    return run, output


def profiler():
    tool = nsys_tool()
    profiles = []
    row = profile_input(VERSIONS)
    print(f"Nsight {row.pair_id}/{row.resolution}, V1–V{max(VERSIONS)}. Mỗi trace gồm warm-up và {RUNS} lượt đo.")
    for version in GPU_VERSIONS:
        run, output = nsys_profile(version, row, tool)
        profiles.append(run)
        if run["success"]:
            print(f"V{version} — tổng duration CUDA và transfers từ Nsight (top kernel)\n{short_stats(output)}")
    result = {"session": SESSION, "pair_id": row.pair_id, "resolution": row.resolution, "profiles": profiles}
    (OUT / "profiling" / "commands.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def cuda_api_table(text):
    """Bảng cuda_api_sum trong output `nsys stats`: Time (%), Total Time (ns), Num Calls, Name."""
    rows, inside, body = [], False, False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("** "):
            inside, body = "cuda_api_sum" in s, False
        elif inside and s.startswith("Time (%)"):
            body = True
        elif inside and body and s and not s.startswith("--"):
            parts = s.split()
            try:
                # Newer nsys prints thousands separators (274,546,184).
                rows.append({"Name": parts[-1], "Time (%)": float(parts[0].replace(",", "")),
                             "Total Time (ns)": int(parts[1].replace(",", "")), "Num Calls": int(parts[2].replace(",", ""))})
            except (ValueError, IndexError):
                pass
    return pd.DataFrame(rows, columns=["Name", "Time (%)", "Total Time (ns)", "Num Calls"])


def allocation_bottleneck(version):
    """Nsight cuda_api_sum của một version: tỷ trọng thời gian CUDA API và số lần gọi cudaMalloc/cudaFree."""
    row = profile_input([v for v in VERSIONS if v <= version])
    print(f"Nsight V{version} trên {row.pair_id}/{row.resolution}; trace gồm warm-up và {RUNS} lượt đo ({RUNS + 1} lần cudaPipeline).")
    run, output = nsys_profile(version, row, nsys_tool())
    if not run["success"]:
        return
    table = cuda_api_table(output)
    if table.empty:
        print("Không đọc được bảng cuda_api_sum; xem", OUT / f"profiling/v{version}_stats.txt")
        return
    allocation = table[table.Name.str.match(r"cuda(Malloc|Free)")].copy()
    allocation["Lần gọi / lượt"] = allocation["Num Calls"] / (RUNS + 1)
    allocation["Total Time (ms)"] = allocation["Total Time (ns)"] / 1e6
    display(allocation[["Name", "Time (%)", "Total Time (ms)", "Num Calls", "Lần gọi / lượt"]])
    print(f"cudaMalloc/cudaFree chiếm {allocation['Time (%)'].sum():.1f}% tổng thời gian CUDA API của trace.")
    print("Time (%) là tỷ trọng trong thời gian host nằm trong CUDA API, không phải tỷ trọng E2E.")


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
    if environment["dataset_temporary"] is not False:
        print("Lưu ý: site 3 dùng cặp CMU/OpenPano công khai theo quyết định của nhóm; hai site còn lại và cặp khó là ảnh tự chụp.")
    if not environment["source_pin"]:
        blockers.append("Cấu hình URL phát hành source ZIP kèm SHA-256 để Colab tự tải")
    profile_manifest = OUT / "profiling/commands.json"
    profile = json.loads(profile_manifest.read_text(encoding="utf-8")) if profile_manifest.is_file() else {}
    verified_profiles = set()
    for p in profile.get("profiles", []):
        stats = OUT / f"profiling/v{p['version']}_stats.txt"
        if p["success"] and stats.is_file() and p["stats_sha256"] == digest(stats):
            verified_profiles.add(p["version"])
    if profile.get("session") != SESSION or verified_profiles != set(GPU_VERSIONS):
        blockers.append("Chạy Nsight Systems cho mọi bản GPU trong phiên hiện tại")
    readiness = {"session": SESSION, "automatic_checks_passed": not blockers, "blockers": blockers}
    (OUT / "readiness.json").write_text(json.dumps(readiness, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Đã kiểm tra source, input hashes, đủ cấu hình thành công/thất bại và correctness.")
    if blockers:
        print("Gói phát triển. Còn các điều kiện tự động trước khi nộp.")
        for blocker in blockers:
            print("-", blocker)
    print("Nhóm bổ sung xác nhận đóng góp, phân tích gallery/failure, video và rà soát PDF/slides trước khi nộp.")


def export():
    if any(c.get("execution_count") is None for c in report["cells"] if c["cell_type"] == "code"):
        raise AssertionError("Chưa chạy đủ cell")
    report["metadata"]["lan_chay_final"] = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
    notebook = ROOT / "Group09_Final.ipynb"
    notebook.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    export_pdf(notebook)
    source_archive = package_sources(notebook)
    readiness = json.loads((OUT / "readiness.json").read_text(encoding="utf-8"))
    archive = ROOT / ("Group09_Final.zip" if readiness["automatic_checks_passed"] else "Group09_Final_Development.zip")
    paths = [notebook, source_archive, notebook.with_suffix(".pdf"), ROOT / "README.md", ROOT / "FINAL_STATUS.md", ROOT / "DATASET_REPLACEMENT.md", ROOT / "VALIDATION.md",
             *sorted((ROOT / "src").glob("*.*")), *sorted(OUT.rglob("*"))]
    paths += [ROOT / "examples/campus.png"]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            if include_in_bundle(path):
                bundle.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    print("Đã lưu notebook có outputs và ZIP:", archive)
    try:
        from google.colab import files
        files.download(str(archive))
    except ImportError:
        pass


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
    from weasyprint import HTML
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


def package_sources(notebook, template=None):
    """Keep source outside the notebook; strip historical outputs from the ZIP template."""
    notebook = Path(notebook).resolve()
    data = json.loads(notebook.read_text(encoding="utf-8")) if template is None else json.loads(json.dumps(template))
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    data["metadata"].pop("lan_chay_final", None)
    archive = notebook.parent / "Group09_Final_Source.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted((notebook.parent / "src").glob("*.*")):
            if path.is_file():
                bundle.write(path, path.relative_to(notebook.parent).as_posix())
        for name in ("README.md", "FINAL_STATUS.md", "DATASET_REPLACEMENT.md", "VALIDATION.md", ".gitignore"):
            path = notebook.parent / name
            if path.is_file():
                bundle.write(path, name)
        bundle.writestr(notebook.name, json.dumps(data, ensure_ascii=False, indent=1))
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    return archive
