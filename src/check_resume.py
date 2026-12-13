"""Dry run cơ chế chạy tiếp của final_support (CPU, không cần GPU hay nvcc).

CLI giả ghi metrics/trace/panorama tất định theo (version, cặp, mức). Kiểm:
1. ngắt giữa chừng (sau khi CLI giả đã ghi metrics.json, trước measurement.json), mở phiên mới, chạy tiếp
   -> timings/checks/failures giống hệt chạy liền, cấu hình đã xong không chạy lại;
2. backup sang thư mục khác, xoá output/final, khôi phục ở phiên mới -> không cấu hình nào chạy lại;
3. mất panorama của một cấu hình -> chỉ cấu hình đó chạy lại;
4. source đổi giữa hai phiên -> setup() từ chối chạy tiếp.
Chạy: cd src && python3 check_resume.py
"""
import importlib
import json
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SRC = Path(__file__).resolve().parent
VERSIONS = [0, 1, 2]
PAIRS = [("school_standard", "standard"), ("night_challenging", "challenging")]
SIZES = {"small": 1280, "large": 3840}


class Interrupted(Exception):
    pass


def make_root(path):
    shutil.copytree(SRC, path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(SRC.parent / "Group09_Final.ipynb", path)
    rows = []
    for pair, kind in PAIRS:
        for res, width in SIZES.items():
            folder = path / "dataset/final" / pair / res
            folder.mkdir(parents=True)
            for side in "ab":
                Image.new("RGB", (16, 9), (zlib.crc32(f"{pair}{res}{side}".encode()) % 255, 0, 0)).save(folder / f"{side}.ppm")
            rows.append({"pair_id": pair, "pair_type": kind, "resolution": res, "width": width,
                         "a": f"dataset/final/{pair}/{res}/a.ppm", "b": f"dataset/final/{pair}/{res}/b.ppm"})
    (path / "output/final").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(path / "output/final/inputs.csv", index=False)


def session(root, interrupt_after=None):
    """Một phiên notebook: nạp lại final_support (SESSION mới), thay CLI, nvcc, nvidia-smi bằng bản giả."""
    sys.modules.pop("final_support", None)
    sys.path.insert(0, str(root / "src"))
    fs = importlib.import_module("final_support")
    sys.path.pop(0)
    fs.initialize(root)
    calls = []

    def command(args, _log=None):
        args = list(map(str, args))
        if args[0] != "./build/stitch":
            return {"nvidia-smi": "Tesla T4, 550.54, 15360 MiB", "git": "0" * 40}.get(args[0], "nvcc fake")
        flags = dict(zip(args[4::2], args[5::2]))
        version, folder = int(flags["--version"]), root / Path(args[3]).parent
        pair, res = folder.parent.parent.name, folder.parent.name
        calls.append((version, pair, res))
        seed = zlib.crc32(f"{version}/{pair}/{res}".encode())
        metrics = {"success": pair != "night_challenging", "version": version, "runs": int(flags["--runs"]),
                   "warmups": int(flags.get("--warmups", 1)), "threshold_px": float(flags["--threshold"]),
                   "environment": {"gpu": "Tesla T4"}, "input_width": 16, "input_height": 9,
                   "canvas_width": 20 + seed % 5, "canvas_height": 9, "cold_e2e_ms": seed % 97,
                   "timed_workspace_allocations": 0,
                   "timing_columns": [*fs.STAGES, "kernel_ms", "h2d_ms", "d2h_ms", "e2e_ms", "device_alloc_ms", "host_output_ms"],
                   "timings": np.random.default_rng(seed).uniform(0.1, 9, (int(flags["--runs"]), 12)).round(6).tolist()}
        (root / flags["--metrics"]).write_text(json.dumps(metrics))
        if not metrics["success"]:
            raise RuntimeError("stitch failed: GPU: horizon crosses image B")
        Image.new("RGB", (metrics["canvas_width"], 9), (seed % 255, 1, 2)).save(root / args[3])
        (root / flags["--trace"]).write_text(json.dumps({"seed": seed}))
        if interrupt_after is not None and len(calls) > interrupt_after:
            raise Interrupted  # runtime mất giữa cấu hình: có metrics.json, chưa có measurement.json
        return ""

    def build(_gpu=True):
        (root / "build").mkdir(exist_ok=True)
        (root / "build/stitch").write_bytes(b"fake")
        hashes = {"source_sha256": fs.sources(root), "binary_sha256": fs.digest(root / "build/stitch")}
        (root / "build/final_build_hashes.json").write_text(json.dumps(hashes))
        return ["nvcc", "fake"]

    fs.runner.command, fs.runner.build = command, build
    fs.start_gpu_log = lambda: None
    fs.compare = lambda ref, cur, _width, _truth=None: {"version": int(Path(cur).name[1:]), "pass": True,
                                                      "same_canvas": fs.digest(Path(ref) / "panorama.png") == fs.digest(Path(cur) / "panorama.png")}
    fs.profile = lambda _version: None
    fs.report_failures = lambda rows, _label: [r for r in rows if not r.get("pass")]  # compare giả không có cột tiêu chí
    return fs, calls


def run_all(fs):
    fs.setup()
    environment = json.loads((fs.OUT / "environment.json").read_text())
    environment["input_sha256"] = {}
    (fs.OUT / "environment.json").write_text(json.dumps(environment))
    for v in VERSIONS:
        fs.measure(v)


def results(root):
    out = root / "output/final"
    tables = {f"timings_v{v}": pd.read_csv(out / f"timings_v{v}.csv").drop(columns=["session", "t_end"]) for v in VERSIONS}
    files = {name: (out / name).read_text() for v in VERSIONS for name in (f"checks_v{v}.json", f"failures_v{v}.json")}
    return tables, files


def same(a, b):
    return all(a[0][k].equals(b[0][k]) for k in a[0]) and a[1] == b[1]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        straight, resumed, backup = tmp / "straight", tmp / "resumed", tmp / "drive"
        for root in (straight, resumed):
            make_root(root)
        fs, calls = session(straight)
        run_all(fs)
        total = len(calls)
        reference = results(straight)

        fs, calls = session(resumed, interrupt_after=4)
        try:
            run_all(fs)
            raise AssertionError("CLI giả phải ngắt ở cấu hình thứ 5")
        except Interrupted:
            pass
        assert len(calls) == 5
        fs, calls2 = session(resumed)
        run_all(fs)
        done = [c for c in calls[:4] if c[1] != "night_challenging"]  # cấu hình thất bại không có kết quả để dùng lại
        assert len(calls2) == total - len(done) and not set(done) & set(calls2), (done, calls2)
        assert same(results(resumed), reference), "kết quả chạy tiếp khác chạy liền"
        sessions = json.loads((resumed / "output/final/environment.json").read_text())["sessions"]
        assert len(sessions) == 2
        print(f"1. Ngắt ở cấu hình 5/{total}; phiên sau chạy {len(calls2)}, không chạy lại {len(done)} cấu hình đã xong: "
              "timings, checks, failures giống chạy liền.")

        assert fs.sync(fs.OUT, backup) > 0
        shutil.rmtree(fs.OUT)
        fs.OUT.mkdir()
        fs, calls3 = session(resumed)
        fs.BACKUP["copied"].clear()
        fs.setup(backup=backup)
        for v in VERSIONS:
            fs.measure(v)
        failed = len([c for c in calls3 if c[1] == "night_challenging"])
        assert len(calls3) == failed, f"sau khi khôi phục chỉ cấu hình thất bại được chạy lại, đã chạy {calls3}"
        assert same(results(resumed), reference)
        print(f"2. Khôi phục từ backup: không cấu hình thành công nào chạy lại ({failed} cấu hình thất bại chạy lại, như thiết kế).")

        (fs.OUT / "school_standard/large/v1/panorama.png").unlink()
        fs, calls4 = session(resumed)
        run_all(fs)
        assert [c for c in calls4 if c[1] != "night_challenging"] == [(1, "school_standard", "large")], calls4
        assert same(results(resumed), reference)
        print("3. Mất panorama của V1 school/4K: chỉ cấu hình đó chạy lại; kết quả không đổi.")

        (resumed / "src/params.h").write_text((resumed / "src/params.h").read_text() + "\n// đổi\n")
        fs, _ = session(resumed)
        try:
            fs.setup()
            raise AssertionError("setup() phải từ chối khi source đổi")
        except RuntimeError as error:
            assert "source" in str(error)
        print("4. Source đổi giữa hai phiên: setup() từ chối chạy tiếp.")
    print("PASS check_resume")


if __name__ == "__main__":
    main()
