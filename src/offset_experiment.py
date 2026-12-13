#!/usr/bin/env python3
"""Đo xen kẽ V6/V7 kèm log nvidia-smi (docs/analysis/p2_p4_offset.md, Mục 5 và Mục 6).

Hướng dẫn Colab: docs/analysis/interleaved_experiment.ipynb (mặc định: 720p, 1080p, 4K; warm-up 1 và 120; 20 vòng).
Thí nghiệm bước 5 (chỉ 720p, ba mức warm-up): docs/analysis/offset_experiment.ipynb. Trong thư mục repo, sau khi
dataset đã chuẩn bị:

    python3 src/offset_experiment.py --build                  # build lại rồi đo với mặc định
    python3 src/offset_experiment.py --resolutions small --warmups 1 20 120 --rounds 20   # đúng lệnh của bước 5
    python3 src/offset_experiment.py --rounds-large 10        # bớt vòng ở 4K (tối thiểu 10), rải đều trong phiên
    python3 src/offset_experiment.py --taskset 0              # biến thể: ghim tiến trình vào CPU 0
    python3 src/offset_experiment.py --lock-sm-clock 1590     # biến thể: khóa xung SM (cần root; VM có thể từ chối)
    python3 src/offset_experiment.py --dry-run                # tự kiểm phần phân tích, không cần GPU

Mỗi vòng duyệt các mức độ phân giải theo thứ tự xoay vòng (vòng 1: small, medium, large; vòng 2: medium, large, small;
...), nên không mức nào luôn chạy đầu hay cuối. Trong mỗi mức, với từng cặp và từng mức warm-up, V6 và V7 chạy mỗi bản
một tiến trình (CLI: --warmups N lượt không đo, rồi --runs lượt đo). Thứ tự V6/V7 đảo kiểu ABBA giữa các vòng. Đo bằng final_support.runner.pair
(cùng CLI và cùng Timer cudaEvent của notebook). nvidia-smi được lấy mẫu mỗi 100 ms trong suốt thời gian chạy.

Thời điểm từng lượt (để ghép với mẫu nvidia-smi) là ước lượng: CLI ghi metrics.json ngay sau lượt cuối, nên lượt k
kết thúc vào khoảng mtime(metrics.json) − tổng E2E của các lượt sau nó. Sai số gồm thời gian host giữa các lượt và
thời gian ghi panorama .ppm (vài ms đến vài chục ms), nhỏ hơn chu kỳ lấy mẫu 100 ms.

Kết quả trong output/offset_experiment/<variant>[_<mức độ phân giải>]_w<mức warm-up>/
(ví dụ default_small-medium-large_w1-120; chỉ 720p thì như bước 5: default_w1-20-120):
  runs.csv            mỗi dòng một lượt đo: timings, thời điểm ước lượng, mẫu GPU gần nhất, tải CPU
  outputs.csv         output của từng tiến trình (keypoint, match, H, canvas, SHA-256 panorama) và kết quả so với bản nộp
  gpu_samples.csv     log nvidia-smi thô (timestamp theo giờ địa phương; độ lệch UTC ghi ở summary.json);
  cpu_samples.csv     /proc/stat và /proc/loadavg mỗi 100 ms
  corr_clock_p4.csv   tương quan clocks.sm ~ p4_ms theo lượt, từng (mức độ phân giải, warm-up)
  run_order.csv       median xung SM và p4_ms theo thứ tự lượt trong tiến trình
  paired_diff.csv     hiệu V7 − V6 theo cặp vòng: median, IQR, CI 95% bootstrap (10 000 mẫu, seed cố định), P2–P6 và E2E
  version_medians.csv median từng stage của V6 và V7 (median của median từng tiến trình)
  low_clock.csv       số tiến trình và số lượt đo ở xung thấp (dưới xung cao nhất của phiên)
  summary.json        các bảng trên + thông tin chạy, kể cả các phiên (lần chạy lại) và thời điểm từng phiên

Chạy tiếp được: mỗi tiến trình xong là ghi ngay <thư mục tiến trình>/process.json (timings, thời điểm, output). Chạy lại
cùng lệnh thì tiến trình đã có process.json hợp lệ được bỏ qua, phần còn lại chạy tiếp đúng thứ tự thiết kế; log
nvidia-smi và CPU ghi nối tiếp; sessions.json ghi thời điểm từng lần chạy. Panorama: tính SHA-256 rồi xoá PNG, chỉ giữ
PNG của tiến trình đầu tiên mỗi (mức, cặp, bản).
"""
import argparse
import hashlib
import json
import os
import subprocess
import threading
import time
import zlib
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAIRS = ["school_standard", "building_standard", "river_standard"]
RESOLUTIONS = ["small", "medium", "large"]
WIDTH = {"small": 1280, "medium": 1920, "large": 3840}
METRICS = ["p2_ms", "p3_ms", "p4_ms", "p5_ms", "p6_ms", "e2e_ms"]
REFERENCE = ROOT / "docs/analysis/interleaved/reference_outputs.json"  # output của bản nộp (output/final), xem analyze_interleaved.py
SEED, BOOT = 20261213, 10_000
GPU_FIELDS = ["timestamp", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "pstate", "utilization.gpu"]
REASON_FIELDS = ["clocks_event_reasons.active", "clocks_throttle_reasons.active"]  # tên mới, tên cũ
GPU_COLUMNS = ["clocks_sm", "clocks_mem", "temperature_gpu", "power_draw", "utilization_gpu"]
PROCESS = ["round", "resolution", "pair_id", "warmups", "version"]
OUTPUT_FIELDS = ["keypoints_a", "keypoints_b", "matches", "inliers", "ransac_iteration", "H_B_to_A", "canvas_width", "canvas_height"]


# ---------------------------------------------------------------- lấy mẫu nền
def open_append(path, header):
    """Mở CSV để ghi nối tiếp. File mới thì ghi header; file cũ phải cùng header. Nếu lần trước bị ngắt giữa dòng
    thì xuống dòng trước, để dòng hỏng đứng riêng (read_gpu / read_cpu bỏ dòng hỏng)."""
    path = Path(path)
    if path.is_file() and path.stat().st_size:
        with path.open() as f:
            first = f.readline().rstrip("\n")
        if first != header:
            raise RuntimeError(f"{path.name}: header khác lần chạy trước ({first!r} ≠ {header!r})")
        with path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            complete = f.read(1) == b"\n"
        out = path.open("a")
        if not complete:
            out.write("\n")
    else:
        out = path.open("w")
        out.write(header + "\n")
    out.flush()
    return out


class GpuSampler:
    def __init__(self, path):
        fields = GPU_FIELDS
        for reason in REASON_FIELDS:  # driver cũ chỉ biết tên throttle
            probe = subprocess.run(["nvidia-smi", f"--query-gpu={reason}", "--format=csv,noheader"], capture_output=True, text=True)
            if probe.returncode == 0:
                fields = GPU_FIELDS + [reason]
                break
        self.out = open_append(path, ",".join(f.replace(".", "_") for f in fields))
        self.proc = subprocess.Popen(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-lms", "100"],
                                     stdout=self.out, stderr=subprocess.DEVNULL)

    def stop(self):
        self.proc.terminate()
        self.proc.wait()
        self.out.close()


class CpuSampler(threading.Thread):
    def __init__(self, path, period=0.1):
        super().__init__(daemon=True)
        self.period, self.halt = period, threading.Event()
        self.out = open_append(path, "t,cpu_util,loadavg1")

    @staticmethod
    def stat():
        v = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:]))
        return sum(v), v[3] + v[4]  # tổng, idle+iowait

    def run(self):
        total0, idle0 = self.stat()
        while not self.halt.wait(self.period):
            total, idle = self.stat()
            load1 = float(Path("/proc/loadavg").read_text().split()[0])
            self.out.write(f"{time.time()},{100 * (1 - (idle - idle0) / max(1, total - total0))},{load1}\n")
            self.out.flush()
            total0, idle0 = total, idle

    def stop(self):
        self.halt.set()
        self.join()
        self.out.close()


def read_cpu(path):
    c = pd.read_csv(path, dtype=str)
    c = c.apply(pd.to_numeric, errors="coerce").dropna()  # bỏ dòng hỏng do bị ngắt giữa chừng
    return c.astype({"t": float, "cpu_util": float, "loadavg1": float})


def read_gpu(path, utc_offset_s):
    """utc_offset_s: độ lệch giờ địa phương so với UTC của máy đã chạy nvidia-smi (summary.json: gpu_utc_offset_s).
    Không dùng múi giờ của máy đang phân tích: timestamp của nvidia-smi là giờ địa phương của máy đo."""
    g = pd.read_csv(path, skipinitialspace=True, dtype=str)
    g = g[g.timestamp.fillna("").str.match(r"\d{4}/")].copy()  # bỏ dòng hỏng nếu nvidia-smi bị dừng giữa chừng
    t = pd.to_datetime(g.timestamp.str.strip(), format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    g = g[t.notna()].copy()
    g["t"] = t[t.notna()].astype("int64") / 1e9 - utc_offset_s
    for c in GPU_COLUMNS:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    return g.dropna(subset=["clocks_sm"])  # dòng cuối bị cắt khi dừng nvidia-smi


# ---------------------------------------------------------------- phân tích
def run_times(d):
    """t_mid của từng lượt: lùi từ mtime(metrics.json) theo E2E của các lượt sau nó."""
    d = d.sort_values(PROCESS + ["run"]).copy()
    after = d.groupby(PROCESS).e2e_ms.transform(lambda x: x[::-1].cumsum()[::-1]) - d.e2e_ms  # tổng E2E của các lượt sau
    d["t_mid"] = d.t_end - (after + d.e2e_ms / 2) / 1000
    return d


def attach(d, gpu, cpu):
    d = pd.merge_asof(d.sort_values("t_mid"), gpu.rename(columns={"t": "t_gpu"}).sort_values("t_gpu"),
                      left_on="t_mid", right_on="t_gpu", direction="nearest", tolerance=0.1)
    d["sample_gap_ms"] = (d.t_gpu - d.t_mid).abs() * 1000
    env = []
    for (t0, t1), _ in d.groupby(["t0", "t1"]):
        c = cpu[(cpu.t >= t0) & (cpu.t <= t1)]
        env.append(dict(t0=t0, t1=t1, cpu_util=c.cpu_util.mean() if len(c) else np.nan,
                        loadavg1=c.loadavg1.mean() if len(c) else np.nan))
    return d.merge(pd.DataFrame(env), on=["t0", "t1"]).sort_values(PROCESS + ["run"]).reset_index(drop=True)


def iqr(x):
    q1, q3 = np.nanpercentile(x, [25, 75])
    return q3 - q1


def corr_clock_p4(d):
    """Spearman theo lượt, từng (mức độ phân giải, warm-up); hạng tính trong từng (cặp, version) vì khối lượng việc khác nhau."""
    rows = []
    for (res, w), g in d.groupby(["resolution", "warmups"]):
        g = g.dropna(subset=["clocks_sm"])
        r = g.copy()
        for c in ("p4_ms", "p2_ms", "clocks_sm", "cpu_util"):
            r[c] = g.groupby(["pair_id", "version"])[c].rank(pct=True)
        varies = g.clocks_sm.nunique() > 1  # xung không đổi thì tương quan không xác định (NaN)
        rows.append(dict(resolution=res, warmups=w, n_runs=len(g), spearman_clock_p4=r.clocks_sm.corr(r.p4_ms) if varies else np.nan,
                         spearman_clock_p2=r.clocks_sm.corr(r.p2_ms) if varies else np.nan, spearman_cpu_p2=r.cpu_util.corr(r.p2_ms),
                         clock_min=g.clocks_sm.min(), clock_max=g.clocks_sm.max(), sample_gap_ms_median=g.sample_gap_ms.median()))
    return pd.DataFrame(rows)


def run_order(d):
    """Theo thứ tự lượt trong tiến trình: median p4_ms và clocks.sm qua mọi tiến trình; số bước P4 đổi > 2%."""
    keys = ["resolution", "warmups"]
    t = d.groupby(keys + ["version", "run"]).agg(p4_ms_median=("p4_ms", "median"), clocks_sm_median=("clocks_sm", "median"),
                                                 clocks_sm_min=("clocks_sm", "min"), n=("p4_ms", "size")).reset_index()
    steps = []
    for (res, w, *_), g in d.groupby(keys + [c for c in PROCESS if c not in keys]):
        s = g.sort_values("run").p4_ms.pct_change().dropna()
        steps.append(dict(resolution=res, warmups=w, faster=int((s < -0.02).sum()), slower=int((s > 0.02).sum())))
    s = pd.DataFrame(steps).groupby(keys).sum().reset_index()
    return t.merge(s, on=keys)


def process_medians(d, metrics=METRICS):
    """Median 10 lượt của mỗi tiến trình; cột theo (metric, version)."""
    return d.groupby(PROCESS)[metrics].median().unstack("version")


def paired_diff(d, metrics=METRICS):
    """V7 − V6 trên median của từng tiến trình, ghép theo (mức độ phân giải, warm-up, cặp, vòng): hai tiến trình chạy liền nhau.
    CI 95% là bootstrap percentile của median (BOOT mẫu, seed SEED cho từng ô, không phụ thuộc thứ tự vòng lặp)."""
    per = process_medians(d, metrics)
    diff = pd.DataFrame({m: per[(m, 7)] - per[(m, 6)] for m in metrics}).reset_index()
    rows = []
    for (res, w), g in diff.groupby(["resolution", "warmups"]):
        for pair in ["ALL", *sorted(g.pair_id.unique())]:
            sel = g if pair == "ALL" else g[g.pair_id == pair]
            psel = per.loc[[k for k in per.index if k[1] == res and k[3] == w and (pair == "ALL" or k[2] == pair)]]
            for m in metrics:
                x = sel[m].dropna().to_numpy()
                boot = np.median(x[np.random.default_rng(SEED).integers(0, len(x), (BOOT, len(x)))], axis=1)
                q1, q3 = np.percentile(x, [25, 75])
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append(dict(resolution=res, warmups=w, pair_id=pair, metric=m, n=len(x), median=np.median(x), q25=q1, q75=q3,
                                 iqr=q3 - q1, ci95_lo=lo, ci95_hi=hi, v6_median=psel[(m, 6)].median(), v7_median=psel[(m, 7)].median(),
                                 v7_lower=int((x < 0).sum())))
    return pd.DataFrame(rows)


def version_medians(d):
    """Median từng stage của V6 và V7 ở mỗi (mức độ phân giải, warm-up): median của median từng tiến trình."""
    per = d.groupby(PROCESS)[METRICS].median().reset_index()
    return per.groupby(["resolution", "warmups", "version"])[METRICS].median().join(
        per.groupby(["resolution", "warmups", "version"]).size().rename("n_processes")).reset_index()


def low_clock(d):
    """Tiến trình có ít nhất một lượt đo ở xung SM thấp hơn xung cao nhất của phiên."""
    top = d.clocks_sm.max()
    g = d.assign(low=d.clocks_sm < top).groupby(PROCESS).low.agg(["any", "sum"]).reset_index()
    t = g.groupby(["resolution", "warmups"]).agg(processes=("any", "size"), processes_low=("any", "sum"), runs_low=("sum", "sum")).reset_index()
    t["share_low"] = t.processes_low / t.processes
    t["clock_top_mhz"] = top
    return t


def output_key(metrics, measurement):
    key = {f: metrics[f] for f in OUTPUT_FIELDS}
    key["panorama_sha256"] = measurement["output_sha256"].get("panorama.png")
    return key


def check_outputs(outputs, reference):
    """So output của từng tiến trình với bản nộp (reference, khóa "<cặp>/<mức>/v<bản>") và giữa V6, V7."""
    o = outputs.copy()
    fields = OUTPUT_FIELDS + ["panorama_sha256"]
    ref = lambda r: reference.get(f"{r.pair_id}/{r.resolution}/v{r.version}")
    o["matches_reference"] = [None if ref(r) is None else all(getattr(r, f) == ref(r)[f] for f in fields) for r in o.itertuples()]
    # H của V6 và V7 lệch ở vài bit cuối ngay trong bản nộp (P5 khác code), nên so V6 với V7 trên mọi trường trừ H
    same_fields = [f for f in fields if f != "H_B_to_A"]
    same = o.assign(k=o[same_fields].astype(str).agg("|".join, axis=1)).groupby(["resolution", "pair_id"]).k.nunique().eq(1)
    return o, bool(same.all())


def schedule(rounds, resolutions, pairs, warmups, rounds_large=None):
    """Thứ tự tiến trình (vòng, mức, cặp, warm-up, bản). Mức độ phân giải xoay vòng theo vòng; V6/V7 đảo ABBA giữa các vòng.
    rounds_large < rounds: 4K chỉ chạy ở rounds_large vòng rải đều trong phiên."""
    large = set(range(1, rounds + 1)) if not rounds_large or rounds_large >= rounds else \
        set(np.round(np.linspace(1, rounds, rounds_large)).astype(int).tolist())
    plan = []
    for rnd in range(1, rounds + 1):
        k = (rnd - 1) % len(resolutions)
        for res in resolutions[k:] + resolutions[:k]:
            if res == "large" and rnd not in large:
                continue
            for pair in pairs:
                for w in warmups:
                    for v in ((6, 7) if rnd % 2 else (7, 6)):
                        plan.append((rnd, res, pair, w, v))
    return plan


# ---------------------------------------------------------------- đo
FAKE_CLOCK = [0.0]


class Interrupted(Exception):
    """Dùng trong --dry-run để mô phỏng runtime bị ngắt giữa chừng."""


def finish_panorama(path, expected, keep):
    """SHA-256 của panorama.png (phải trùng hash trong measurement.json nếu có), rồi xoá file trừ khi keep."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if expected is not None and digest != expected:
        raise RuntimeError(f"SHA-256 của {path} khác measurement.json")
    if not keep:
        Path(path).unlink()
    return digest


def load_done(folder, key, runs):
    """process.json hợp lệ của tiến trình key (vòng, mức, cặp, warm-up, bản), hoặc None."""
    try:
        rec = json.loads((folder / "process.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    same = [rec.get(k) for k in PROCESS] == list(key)
    return rec if same and len(rec.get("timings", [])) == runs and "output" in rec else None


def save_done(folder, rec):
    tmp = folder / "process.json.tmp"
    tmp.write_text(json.dumps(rec), encoding="utf-8")
    os.replace(tmp, folder / "process.json")  # đổi tên nguyên tử: bị ngắt giữa chừng thì không có file dở


def measure(args, out, session, interrupt_after=None):
    columns = ["p1_ms", "p2_ms", "p3_ms", "p4_ms", "p5_ms", "p6_ms", "kernel_ms", "h2d_ms", "d2h_ms", "e2e_ms", "device_alloc_ms", "host_output_ms"]
    if args.dry_run:
        reference = json.loads(REFERENCE.read_text()) if REFERENCE.is_file() else {}
        header = "timestamp,clocks_sm,clocks_mem,temperature_gpu,power_draw,pstate,utilization_gpu,clocks_event_reasons_active"

        def pair(row, v, w, folder, keep_png):
            # Dữ liệu giả xác định theo khóa tiến trình (không theo thứ tự chạy), để chạy tiếp cho đúng kết quả chạy liền.
            rng = np.random.default_rng(zlib.crc32(f"{row.round}/{row.resolution}/{row.pair_id}/{w}/{v}".encode()))
            ramp = int(rng.integers(0, 8)) if w == 1 else 0  # warm-up ngắn: vài lượt đầu ở xung thấp
            f = {"small": 1, "medium": 1.5, "large": 3}[row.resolution]
            timings, clocks = [], []
            for k in range(args.runs):
                clock = 870 if k < ramp else 1590
                s = f * 1590 / clock
                timings.append([0.15 * s, 0.4 + 3.4 * 1.35 * s, 1.25 * 1.35 * s, 1.35 * s, (5.0 if v == 6 else 3.7) * s, 0.25 * s,
                                0, 1.2, 0.7, 15 * s, 0.005, 0.0001])
                clocks.append(clock)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "panorama.png").write_bytes(f"{row.resolution}/{row.pair_id}/v{v}".encode())
            finish_panorama(folder / "panorama.png", None, keep_png)
            e2e = np.array([r[9] for r in timings])
            # Đồng hồ giả: các tiến trình giả xong trong vài µs nên lượt của chúng có thể trùng giờ nhau; giãn ra ≥ 1 s
            # để mỗi lượt chỉ ghép được với mẫu của chính nó, giống khi đo thật (tiến trình cách nhau vài giây).
            t_end = FAKE_CLOCK[0] = max(time.time(), FAKE_CLOCK[0]) + e2e.sum() / 1000 + 1.0
            mids = t_end - (np.cumsum(e2e[::-1])[::-1] - e2e / 2) / 1000
            with open_append(out / "gpu_samples.csv", header) as log:  # như nvidia-smi: giờ địa phương, ghi nối tiếp
                for m, c in zip(mids, clocks):
                    stamp = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(m)) + f".{int(round(m % 1 * 1e6)) % 1000000:06d}"
                    log.write(f"{stamp}, {c}, 5000, 60, 40.0, P0, 50, 0x0000000000000000\n")
            ref = reference.get(f"{row.pair_id}/{row.resolution}/v{v}") or {**{k: 0 for k in OUTPUT_FIELDS}, "panorama_sha256": "x"}
            return {"timings": timings, "timing_columns": columns}, t_end, dict(ref)
        inputs = pd.DataFrame([dict(pair_id=p, resolution=r, width=WIDTH[r], a="", b="") for r in RESOLUTIONS for p in PAIRS])
    else:
        import final_support as fs  # hạ tầng đo của notebook: Runner.pair, threshold, inputs.csv
        if args.build:
            fs.runner.build()
        if args.taskset:
            fs.runner.prefix = ["taskset", "-c", args.taskset] + fs.runner.prefix
        inputs = pd.read_csv(fs.OUT / "inputs.csv")

        def pair(row, v, w, folder, keep_png):
            result = fs.runner.pair(ROOT / row.a, ROOT / row.b, folder, v, runs=args.runs,
                                    threshold=fs.threshold(row.width), warmups=w)
            t_end = (folder / "metrics.json").stat().st_mtime  # CLI ghi metrics ngay sau lượt cuối
            measurement = json.loads((folder / "measurement.json").read_text(encoding="utf-8"))
            key = output_key(result, measurement)
            key["panorama_sha256"] = finish_panorama(folder / "panorama.png", key["panorama_sha256"], keep_png)
            return result, t_end, key
    inputs = inputs[inputs.resolution.isin(args.resolutions) & inputs.pair_id.isin(PAIRS)].set_index(["resolution", "pair_id"])
    if len(inputs) != len(PAIRS) * len(args.resolutions):
        raise RuntimeError(f"inputs.csv thiếu cặp ở {args.resolutions}; chạy bước chuẩn bị dataset trước")
    plan = schedule(args.rounds, args.resolutions, PAIRS, args.warmups, args.rounds_large)
    first = {}
    for i, (rnd, res, pair_id, w, v) in enumerate(plan):
        first.setdefault((res, pair_id, v), i)  # tiến trình giữ PNG panorama
    single = args.resolutions == ["small"]  # giữ đúng cấu trúc thư mục của bước 5
    folders = [out / ("" if single else res) / f"w{w}" / pair_id / f"r{rnd:02d}" / f"v{v}" for rnd, res, pair_id, w, v in plan]
    done = [load_done(f, key, args.runs) for f, key in zip(folders, plan)]
    todo = sum(r is None for r in done)
    print(f"Phiên {session}: đã có kết quả hợp lệ cho {len(plan) - todo}/{len(plan)} tiến trình, chạy tiếp {todo}.", flush=True)
    records, outputs, ran, started = [], [], 0, time.time()
    for i, ((rnd, res, pair_id, w, v), folder, rec) in enumerate(zip(plan, folders, done)):
        if rec is None:
            if interrupt_after is not None and ran == interrupt_after:
                raise Interrupted(f"mô phỏng ngắt sau {ran} tiến trình")
            row = SimpleNamespace(**inputs.loc[(res, pair_id)].to_dict(), round=rnd, resolution=res, pair_id=pair_id)
            t0 = time.time()
            result, t_end, key = pair(row, v, w, folder, keep_png=first[(res, pair_id, v)] == i)
            rec = dict(zip(PROCESS, (rnd, res, pair_id, w, v)), session=session, t0=t0, t1=time.time(), t_end=t_end,
                       timing_columns=result["timing_columns"], timings=result["timings"], output=key)
            save_done(folder, rec)
            ran += 1
            elapsed = time.time() - started
            p4 = np.median([r[3] for r in rec["timings"]])
            print(f"[{i + 1}/{len(plan)}] vòng {rnd} · {res} · {pair_id} · warmups={w} · V{v} · P4 median {p4:.3f} ms · "
                  f"{elapsed / 60:.1f} phút, còn ~{elapsed / ran * (todo - ran) / 60:.1f} phút", flush=True)
        for k, values in enumerate(rec["timings"], 1):
            records.append(dict(zip(PROCESS, (rnd, res, pair_id, w, v)), run=k, session=rec["session"], t0=rec["t0"], t1=rec["t1"],
                                t_end=rec["t_end"], **dict(zip(rec["timing_columns"], values))))
        outputs.append(dict(zip(PROCESS, (rnd, res, pair_id, w, v)), session=rec["session"], **rec["output"]))
    return pd.DataFrame(records), pd.DataFrame(outputs), plan, ran


def run_experiment(args, out, interrupt_after=None):
    """Một phiên đo (hoặc chạy tiếp) vào thư mục out, rồi phân tích toàn bộ kết quả đã có. Trả về (tables, runs, outputs, summary)."""
    out.mkdir(parents=True, exist_ok=True)
    book = out / "sessions.json"
    sessions = json.loads(book.read_text()) if book.is_file() else []
    build = {} if args.dry_run else json.loads((ROOT / "build/final_build_hashes.json").read_text())
    source = hashlib.sha256(json.dumps(build.get("source_sha256"), sort_keys=True).encode()).hexdigest()
    if sessions and sessions[0]["source_digest"] != source:
        raise RuntimeError("Source đã đổi so với phiên đầu; không chạy tiếp vào cùng thư mục kết quả")
    now = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    session = len(sessions) + 1
    sessions.append(dict(session=session, started_utc=now(), ended_utc=None, utc_offset_s=time.localtime().tm_gmtoff,
                         source_digest=source, binary_sha256=build.get("binary_sha256"), processes_run=None))
    book.write_text(json.dumps(sessions, indent=1))
    if len({x["utc_offset_s"] for x in sessions}) > 1:
        raise RuntimeError("Các phiên có múi giờ khác nhau; log nvidia-smi không ghép được")  # Colab luôn UTC
    if args.lock_sm_clock:
        subprocess.run(["nvidia-smi", "-lgc", f"{args.lock_sm_clock},{args.lock_sm_clock}"], check=True)  # không khóa được thì dừng
    gpu = None if args.dry_run else GpuSampler(out / "gpu_samples.csv")
    cpu = CpuSampler(out / "cpu_samples.csv")
    cpu.start()
    started = time.time()
    try:
        runs, outputs, plan, ran = measure(args, out, session, interrupt_after)
    finally:
        cpu.stop()
        if gpu:
            gpu.stop()
        if args.lock_sm_clock:
            subprocess.run(["nvidia-smi", "-rgc"])
    sessions[-1].update(ended_utc=now(), processes_run=ran)
    book.write_text(json.dumps(sessions, indent=1))
    utc_offset_s = sessions[0]["utc_offset_s"]
    d = attach(run_times(runs), read_gpu(out / "gpu_samples.csv", utc_offset_s), read_cpu(out / "cpu_samples.csv"))
    d.to_csv(out / "runs.csv", index=False)
    reference = json.loads(REFERENCE.read_text()) if REFERENCE.is_file() else {}
    outputs, v6_equals_v7 = check_outputs(outputs, reference)
    outputs.assign(H_B_to_A=outputs.H_B_to_A.map(json.dumps)).to_csv(out / "outputs.csv", index=False)
    tables = dict(corr_clock_p4=corr_clock_p4(d), run_order=run_order(d), paired_diff=paired_diff(d),
                  version_medians=version_medians(d), low_clock=low_clock(d))
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    checked = outputs.matches_reference.dropna()
    per_session = outputs.groupby("session").size()
    last = d.groupby("session").t1.max()
    for x in sessions:  # phiên bị ngắt có ended_utc = null; last_process_end_utc cho biết nó chạy tới đâu
        x["processes_kept"] = int(per_session.get(x["session"], 0))  # tiến trình có trong kết quả cuối, theo phiên đã chạy nó
        x["last_process_end_utc"] = (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(last[x["session"]]))
                                     if x["session"] in last.index else None)
    summary = dict(variant=out.name, resolutions=args.resolutions, warmups=args.warmups, rounds=args.rounds,
                   rounds_large=args.rounds_large or args.rounds, runs_per_process=args.runs, processes=len(plan),
                   gpu_utc_offset_s=utc_offset_s, minutes=(time.time() - started) / 60, restarts=len(sessions) - 1, sessions=sessions,
                   outputs_checked=int(len(checked)), outputs_match_reference=int(checked.sum()), v6_equals_v7=v6_equals_v7,
                   **{k: t.to_dict("records") for k, t in tables.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return tables, d, outputs, summary


def report(tables, summary, out):
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        p = tables["paired_diff"]
        print("\n== V7 − V6, gộp ba cặp (ms; median [CI 95%]) ==")
        print(p[p.pair_id == "ALL"][["resolution", "warmups", "metric", "n", "median", "ci95_lo", "ci95_hi", "iqr", "v6_median", "v7_median"]]
              .round(3).to_string(index=False))
        for name in ("version_medians", "low_clock", "corr_clock_p4"):
            print(f"\n== {name} ==\n{tables[name].round(3).to_string(index=False)}")
    print(f"\nOutput trùng bản nộp: {summary['outputs_match_reference']}/{summary['outputs_checked']} tiến trình có tham chiếu; "
          f"V6 và V7 cùng output ở mọi (mức, cặp): {summary['v6_equals_v7']}")
    print(f"Số lần chạy lại: {summary['restarts']}. Phiên này {summary['minutes']:.1f} phút. Kết quả: {out}")


TIME_COLUMNS = ["session", "t0", "t1", "t_end", "t_mid", "timestamp", "t_gpu", "sample_gap_ms", "cpu_util", "loadavg1"]


def self_check(args, out, tables, runs, outputs, summary, plan_size):
    """Tự kiểm trên dữ liệu giả: P4 tỷ lệ nghịch với xung SM; P2–P4 không phụ thuộc version; warm-up dài bỏ được pha xung thấp."""
    top = max(args.warmups)
    c = tables["corr_clock_p4"].set_index(["resolution", "warmups"])
    assert all(c.loc[(r, 1), "spearman_clock_p4"] < -0.9 for r in args.resolutions) and c.sample_gap_ms_median.max() < 1, c
    p = tables["paired_diff"].set_index(["resolution", "warmups", "pair_id", "metric"])
    assert all(abs(p.loc[(r, w, "ALL", m), "median"]) < 1e-9 for r in args.resolutions for w in args.warmups for m in ("p3_ms", "p4_ms"))
    assert all(p.loc[(r, top, "ALL", "p5_ms"), "ci95_hi"] < 0 for r in args.resolutions)  # V7 P5 nhanh hơn khi không có pha xung thấp
    o = tables["run_order"]
    assert o[o.warmups == top].clocks_sm_median.eq(1590).all() and o[o.warmups == 1].faster.sum() > 0
    assert o[o.warmups == top].faster.sum() == 0
    low = tables["low_clock"].set_index(["resolution", "warmups"])
    assert low.xs(top, level="warmups").processes_low.eq(0).all() and low.xs(1, level="warmups").processes_low.sum() > 0
    plan = schedule(args.rounds, args.resolutions, PAIRS, args.warmups, args.rounds_large)
    assert len(plan) == plan_size == args.rounds * len(args.resolutions) * len(PAIRS) * len(args.warmups) * 2 == len(set(plan))
    firsts = {next(r for (k, r, *_) in plan if k == rnd) for rnd in range(1, args.rounds + 1)}
    assert firsts == set(args.resolutions), firsts  # không mức nào luôn chạy đầu vòng
    assert len(schedule(20, RESOLUTIONS, PAIRS, [1, 120], 10)) == (20 * 2 + 10) * 3 * 2 * 2
    assert len(list(out.rglob("panorama.png"))) == len(args.resolutions) * len(PAIRS) * 2  # chỉ giữ PNG đầu tiên mỗi (mức, cặp, bản)
    if REFERENCE.is_file():
        assert summary["outputs_match_reference"] == len(outputs) and summary["v6_equals_v7"]
    probe = out / "tz_probe.csv"  # read_gpu: timestamp giờ địa phương UTC+7 -> epoch
    probe.write_text("timestamp," + ",".join(GPU_COLUMNS) + "\n2026/12/13 10:00:00.500, 1590, 5000, 60, 40, 50\n")
    assert read_gpu(probe, 7 * 3600).t.iloc[0] == 1797130800.5
    probe.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolutions", nargs="+", default=RESOLUTIONS, choices=RESOLUTIONS, help="các mức độ phân giải, xoay vòng theo vòng")
    ap.add_argument("--warmups", type=int, nargs="+", default=[1, 120], help="các mức warm-up, chạy xen kẽ trong mỗi vòng")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--rounds-large", type=int, help="số vòng có 4K (mặc định bằng --rounds; tối thiểu 10), rải đều trong phiên")
    ap.add_argument("--runs", type=int, default=10, help="lượt đo mỗi tiến trình (như notebook)")
    ap.add_argument("--taskset", help="danh sách CPU cho taskset -c, ví dụ 0")
    ap.add_argument("--lock-sm-clock", type=int, help="khóa xung SM bằng nvidia-smi -lgc (MHz); reset bằng -rgc khi xong")
    ap.add_argument("--build", action="store_true", help="build lại trước khi đo (bắt buộc nếu src/ đổi sau lần build trước)")
    ap.add_argument("--dry-run", action="store_true", help="dữ liệu giả, không gọi GPU: kiểm ghi file, chạy tiếp sau khi ngắt và phân tích")
    args = ap.parse_args()
    if min(args.warmups) < 1:
        ap.error("--warmups phải ≥ 1")
    if args.rounds_large is not None and not 10 <= args.rounds_large <= args.rounds:
        ap.error("--rounds-large phải trong [10, --rounds]")
    args.resolutions = [r for r in RESOLUTIONS if r in args.resolutions]  # thứ tự gốc; xoay vòng ở schedule()
    if args.dry_run:
        args.rounds, args.rounds_large = min(args.rounds, 4), None
    variant = "dry_run" if args.dry_run else ("taskset" if args.taskset else "clock_locked" if args.lock_sm_clock else "default")
    if args.resolutions != ["small"]:
        variant += "_" + "-".join(args.resolutions)
    variant += "_w" + "-".join(map(str, args.warmups))  # chạy riêng từng mức warm-up thì không ghi đè nhau
    out = ROOT / "output/offset_experiment" / variant
    if not args.dry_run:
        tables, runs, outputs, summary = run_experiment(args, out)
        return report(tables, summary, out)
    # dry-run: (1) chạy liền một mạch; (2) chạy vào thư mục khác, ngắt giữa chừng, làm hỏng dòng cuối của log, rồi chạy tiếp.
    import shutil
    resumed = out.with_name(out.name + "_resumed")
    for folder in (out, resumed):
        shutil.rmtree(folder, ignore_errors=True)
    tables, runs, outputs, summary = run_experiment(args, out)
    report(tables, summary, out)
    try:
        run_experiment(args, resumed, interrupt_after=summary["processes"] // 3)
        raise AssertionError("dry-run: mô phỏng ngắt không xảy ra")
    except Interrupted as stop:
        print(f"dry-run: {stop}; chạy tiếp", flush=True)
    for log in ("gpu_samples.csv", "cpu_samples.csv"):
        with open(resumed / log, "a") as f:
            f.write("2026/12/13 0")  # dòng bị cắt dở khi runtime chết
    tables2, runs2, outputs2, summary2 = run_experiment(args, resumed)
    self_check(args, out, tables, runs, outputs, summary, summary["processes"])
    self_check(args, resumed, tables2, runs2, outputs2, summary2, summary2["processes"])
    for name, t in tables.items():  # giống hệt lần chạy liền, trừ cột phụ thuộc thời gian thực
        drop = [c for c in ("sample_gap_ms_median", "spearman_cpu_p2") if c in t]
        pd.testing.assert_frame_equal(t.drop(columns=drop), tables2[name].drop(columns=drop), check_exact=True)
    pd.testing.assert_frame_equal(runs.drop(columns=TIME_COLUMNS), runs2.drop(columns=TIME_COLUMNS), check_exact=True)
    pd.testing.assert_frame_equal(outputs.drop(columns="session"), outputs2.drop(columns="session"), check_exact=True)
    assert summary["restarts"] == 0 and summary2["restarts"] == 1 and [x["processes_kept"] for x in summary2["sessions"]] == \
        [summary["processes"] // 3, summary["processes"] - summary["processes"] // 3], summary2["sessions"]
    first, second = summary2["sessions"]
    assert first["ended_utc"] is None and first["last_process_end_utc"] and second["ended_utc"]  # phiên 1 bị ngắt
    print("dry-run: tự kiểm OK (kể cả ngắt giữa chừng rồi chạy tiếp)")


if __name__ == "__main__":
    main()
