#!/usr/bin/env python3
"""Thí nghiệm bổ sung cho output/analysis/p2_p4_offset.md: V6 và V7 đo xen kẽ ở 720p, kèm xung nhịp GPU và tải CPU.

Chạy trên Colab (T4) trong thư mục repo, sau khi dataset đã chuẩn bị (dataset/final/...) như notebook:

    python3 src/offset_experiment.py --build                       # lần đầu: build lại vì src/ có thêm file này
    python3 src/offset_experiment.py --rounds 20                   # ~5–8 phút
    python3 src/offset_experiment.py --rounds 20 --taskset 0       # biến thể: ghim tiến trình vào CPU 0
    python3 src/offset_experiment.py --rounds 20 --lock-sm-clock 1590   # biến thể: khóa xung SM (cần root; VM có thể từ chối)
    python3 src/offset_experiment.py --dry-run                     # tự kiểm phần phân tích, không cần GPU

Mỗi vòng: với từng cặp, V6 và V7 chạy mỗi bản một tiến trình (CLI tự warm-up 1 lần, rồi --runs lượt đo);
thứ tự trong vòng đảo kiểu ABBA (V6,V7 rồi V7,V6) để thứ tự không thiên vị bản nào.
Đo bằng final_support.runner.pair (cùng CLI, cùng Timer cudaEvent của notebook); không có bộ đo mới.
Kết quả: output/offset_experiment/<variant>/{runs.csv, gpu_samples.csv, cpu_samples.csv, summary.json}.
"""
import argparse
import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAIRS = ["school_standard", "building_standard", "river_standard"]
METRICS = ["p2_ms", "p3_ms", "p4_ms", "p5_ms", "e2e_ms"]
GPU_FIELDS = ["timestamp", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "utilization.gpu"]
REASON_FIELDS = ["clocks_event_reasons.active", "clocks_throttle_reasons.active"]  # tên mới, tên cũ


# ---------------------------------------------------------------- lấy mẫu nền
class GpuSampler:
    def __init__(self, path):
        fields = GPU_FIELDS
        for reason in REASON_FIELDS:  # driver cũ chỉ biết tên throttle
            probe = subprocess.run(["nvidia-smi", f"--query-gpu={reason}", "--format=csv,noheader"], capture_output=True, text=True)
            if probe.returncode == 0:
                fields = GPU_FIELDS + [reason]
                break
        self.fields = fields
        self.out = open(path, "w")
        self.out.write(",".join(f.replace(".", "_") for f in fields) + "\n")
        self.out.flush()
        self.proc = subprocess.Popen(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-lms", "100"],
                                     stdout=self.out, stderr=subprocess.DEVNULL)

    def stop(self):
        self.proc.terminate()
        self.proc.wait()
        self.out.close()


class CpuSampler(threading.Thread):
    def __init__(self, period=0.1):
        super().__init__(daemon=True)
        self.period, self.rows, self.halt = period, [], threading.Event()

    @staticmethod
    def stat():
        v = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:]))
        return sum(v), v[3] + v[4]  # tổng, idle+iowait

    def run(self):
        total0, idle0 = self.stat()
        while not self.halt.wait(self.period):
            total, idle = self.stat()
            load1 = float(Path("/proc/loadavg").read_text().split()[0])
            busy = 100 * (1 - (idle - idle0) / max(1, total - total0))
            self.rows.append(dict(t=time.time(), cpu_util=busy, loadavg1=load1))
            total0, idle0 = total, idle

    def stop(self):
        self.halt.set()
        self.join()


def read_gpu(path):
    g = pd.read_csv(path, skipinitialspace=True)
    g["t"] = [datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp() for s in g.timestamp]  # giờ địa phương, như time.time()
    for c in g.columns:
        if c not in ("timestamp", "t") and not c.startswith("clocks_event") and not c.startswith("clocks_throttle"):
            g[c] = pd.to_numeric(g[c], errors="coerce")
    return g


# ---------------------------------------------------------------- phân tích
def attach(runs, gpu, cpu):
    """Gắn trung bình mẫu GPU/CPU trong khoảng [t0, t1] của từng tiến trình vào mọi lượt của nó."""
    env = []
    for (t0, t1), _ in runs.groupby(["t0", "t1"]):
        row = dict(t0=t0, t1=t1)
        g = gpu[(gpu.t >= t0) & (gpu.t <= t1)]
        for c in ("clocks_sm", "clocks_mem", "temperature_gpu", "power_draw", "utilization_gpu"):
            row[c] = g[c].mean() if c in g and len(g) else np.nan
        reason = next((c for c in gpu.columns if c.startswith("clocks_event") or c.startswith("clocks_throttle")), None)
        row["reasons"] = "|".join(sorted(set(g[reason].astype(str)))) if reason and len(g) else ""
        c = cpu[(cpu.t >= t0) & (cpu.t <= t1)]
        row["cpu_util"] = c.cpu_util.mean() if len(c) else np.nan
        row["loadavg1"] = c.loadavg1.mean() if len(c) else np.nan
        env.append(row)
    return runs.merge(pd.DataFrame(env), on=["t0", "t1"])


def iqr(x):
    q1, q3 = np.nanpercentile(x, [25, 75])
    return q3 - q1


def summarize(d):
    per = d.groupby(["pair_id", "round", "version"])[METRICS + ["clocks_sm", "cpu_util", "loadavg1"]].median().unstack("version")
    diff = pd.DataFrame({m: per[(m, 7)] - per[(m, 6)] for m in METRICS})
    out = {"paired_v7_minus_v6": {}, "spearman": {}, "speed_normalized": {}}
    for scope, g in [("ALL", diff)] + [(p, diff.xs(p, level="pair_id")) for p in PAIRS if p in diff.index.get_level_values(0)]:
        out["paired_v7_minus_v6"][scope] = {m: dict(median=float(np.nanmedian(g[m])), iqr=float(iqr(g[m])), n=int(g[m].notna().sum()))
                                            for m in METRICS}
    # Tương quan hạng trong từng cặp (khối lượng việc khác nhau giữa các cặp), rồi gộp bằng hạng chuẩn hóa.
    r = d.copy()
    for c in ("p2_ms", "p4_ms", "clocks_sm", "cpu_util", "loadavg1"):
        r[c] = r.groupby(["pair_id", "version"])[c].rank(pct=True)
    for a, b in [("p2_ms", "clocks_sm"), ("p4_ms", "clocks_sm"), ("p2_ms", "cpu_util"), ("p2_ms", "loadavg1"), ("p2_ms", "p4_ms")]:
        out["spearman"][f"{a}~{b}"] = float(r[a].corr(r[b])) if r[b].notna().sum() > 2 else None
    for v in (6, 7):
        h = d[d.version == v]
        out["speed_normalized"][f"v{v}"] = {p: dict(p2_over_p4=float((g.p2_ms / g.p4_ms).median()), p3_over_p4=float((g.p3_ms / g.p4_ms).median()))
                                            for p, g in h.groupby("pair_id")}
    return out


# ---------------------------------------------------------------- đo
def measure(args, out):
    if args.dry_run:
        rng = np.random.default_rng(1)
        def pair(row, v, folder):
            clock = rng.choice([1590, 1290, 870])
            s = 1590 / clock
            time.sleep(0.01)
            return {"timings": [[0.15 * s, 0.4 + 3.4 * 1.35 * s, 1.25 * 1.35 * s, 1.35 * s, (5.0 if v == 6 else 3.7) * s, 0.25 * s,
                                 0, 1.2, 0.7, 15 * s, 0.005, 0.0001] for _ in range(args.runs)],
                    "timing_columns": ["p1_ms", "p2_ms", "p3_ms", "p4_ms", "p5_ms", "p6_ms", "kernel_ms", "h2d_ms", "d2h_ms",
                                       "e2e_ms", "device_alloc_ms", "host_output_ms"], "_clock": clock}
        inputs = pd.DataFrame([dict(pair_id=p, resolution="small", width=1280, a="", b="") for p in PAIRS])
    else:
        import final_support as fs  # hạ tầng đo của notebook: Runner.pair, threshold, inputs.csv
        if args.build:
            fs.runner.build()
        if args.taskset:
            fs.runner.prefix = ["taskset", "-c", args.taskset] + fs.runner.prefix
        inputs = pd.read_csv(fs.OUT / "inputs.csv")
        def pair(row, v, folder):
            return fs.runner.pair(ROOT / row.a, ROOT / row.b, folder, v, runs=args.runs, threshold=fs.threshold(row.width))
    inputs = inputs[(inputs.resolution == "small") & inputs.pair_id.isin(PAIRS)]
    records = []
    for rnd in range(1, args.rounds + 1):
        order = (6, 7) if rnd % 2 else (7, 6)
        for row in inputs.itertuples():
            for v in order:
                t0 = time.time()
                result = pair(row, v, out / row.pair_id / f"r{rnd:02d}" / f"v{v}")
                t1 = time.time()
                for i, values in enumerate(result["timings"], 1):
                    records.append(dict(round=rnd, pair_id=row.pair_id, version=v, run=i, t0=t0, t1=t1,
                                        **dict(zip(result["timing_columns"], values)),
                                        **({"_clock": result["_clock"]} if args.dry_run else {})))
        print(f"vòng {rnd}/{args.rounds} xong", flush=True)
    return pd.DataFrame(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--runs", type=int, default=3, help="lượt đo mỗi tiến trình (sau 1 warm-up)")
    ap.add_argument("--taskset", help="danh sách CPU cho taskset -c, ví dụ 0")
    ap.add_argument("--lock-sm-clock", type=int, help="khóa xung SM bằng nvidia-smi -lgc (MHz); reset bằng -rgc khi xong")
    ap.add_argument("--build", action="store_true", help="build lại trước khi đo (bắt buộc nếu src/ đổi sau lần build trước)")
    ap.add_argument("--dry-run", action="store_true", help="dữ liệu giả, không gọi GPU: kiểm phần ghi file và phân tích")
    args = ap.parse_args()
    if args.dry_run:
        args.rounds = min(args.rounds, 4)
    variant = "dry_run" if args.dry_run else ("taskset" if args.taskset else "clock_locked" if args.lock_sm_clock else "default")
    out = ROOT / "output/offset_experiment" / variant
    out.mkdir(parents=True, exist_ok=True)
    if args.lock_sm_clock:
        subprocess.run(["nvidia-smi", "-lgc", f"{args.lock_sm_clock},{args.lock_sm_clock}"], check=True)  # lỗi thì dừng: biến thể vô nghĩa nếu không khóa được
    gpu = None if args.dry_run else GpuSampler(out / "gpu_samples.csv")
    cpu = CpuSampler()
    cpu.start()
    started = time.time()
    try:
        runs = measure(args, out)
    finally:
        cpu.stop()
        if gpu:
            gpu.stop()
        if args.lock_sm_clock:
            subprocess.run(["nvidia-smi", "-rgc"])
    cpu_df = pd.DataFrame(cpu.rows)
    cpu_df.to_csv(out / "cpu_samples.csv", index=False)
    if args.dry_run:
        gpu_df = pd.DataFrame(dict(t=runs.t0 + 0.005, clocks_sm=runs._clock, clocks_mem=5000.0, temperature_gpu=60.0,
                                   power_draw=40.0, utilization_gpu=90.0))
    else:
        gpu_df = read_gpu(out / "gpu_samples.csv")
    d = attach(runs, gpu_df, cpu_df)
    d.to_csv(out / "runs.csv", index=False)
    summary = dict(variant=variant, rounds=args.rounds, runs_per_process=args.runs, minutes=(time.time() - started) / 60, **summarize(d))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    if args.dry_run:
        # Tự kiểm: dữ liệu giả có P2–P4 tỷ lệ nghịch với xung SM và không phụ thuộc version.
        assert summary["spearman"]["p2_ms~clocks_sm"] < -0.9, summary["spearman"]
        assert abs(summary["speed_normalized"]["v6"]["school_standard"]["p3_over_p4"] - 1.25) < 1e-9
        assert all(abs(summary["speed_normalized"][v]["river_standard"]["p2_over_p4"] - (0.4 / 1.35 + 3.4)) < 0.2 for v in ("v6", "v7"))
        print("dry-run: tự kiểm OK")


if __name__ == "__main__":
    main()
