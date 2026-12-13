#!/usr/bin/env python3
"""Thí nghiệm bước 5 cho docs/analysis/p2_p4_offset.md: V6/V7 đo xen kẽ ở 720p, ba mức warm-up, kèm log nvidia-smi.

Hướng dẫn Colab: docs/analysis/offset_experiment.ipynb (Run all) hoặc docs/analysis/colab_offset_experiment.md.
Trong thư mục repo, sau khi dataset đã chuẩn bị:

    python3 src/offset_experiment.py --build                  # build lại rồi đo (mặc định: warm-up 1, 20, 120; 20 vòng)
    python3 src/offset_experiment.py --warmups 1 20 120 --rounds 20
    python3 src/offset_experiment.py --taskset 0              # biến thể: ghim tiến trình vào CPU 0
    python3 src/offset_experiment.py --lock-sm-clock 1590     # biến thể: khóa xung SM (cần root; VM có thể từ chối)
    python3 src/offset_experiment.py --dry-run                # tự kiểm phần phân tích, không cần GPU

Mỗi vòng, với từng cặp 720p và từng mức warm-up, V6 và V7 chạy mỗi bản một tiến trình (CLI: --warmups N lượt
không đo, rồi --runs lượt đo). Thứ tự V6/V7 đảo kiểu ABBA giữa các vòng. Đo bằng final_support.runner.pair
(cùng CLI và cùng Timer cudaEvent của notebook). nvidia-smi được lấy mẫu mỗi 100 ms trong suốt thời gian chạy.

Thời điểm từng lượt (để ghép với mẫu nvidia-smi) là ước lượng: CLI ghi metrics.json ngay sau lượt cuối, nên lượt k
kết thúc vào khoảng mtime(metrics.json) − tổng E2E của các lượt sau nó. Sai số gồm thời gian host giữa các lượt và
thời gian ghi panorama .ppm (vài ms đến vài chục ms), nhỏ hơn chu kỳ lấy mẫu 100 ms.

Kết quả trong output/offset_experiment/<variant>_w<mức warm-up>/ (ví dụ default_w1-20-120):
  runs.csv          mỗi dòng một lượt đo: timings, thời điểm ước lượng, mẫu GPU gần nhất, tải CPU
  gpu_samples.csv   log nvidia-smi thô;  cpu_samples.csv: /proc/stat và /proc/loadavg mỗi 100 ms
  corr_clock_p4.csv (a) tương quan clocks.sm ~ p4_ms theo lượt, từng mức warm-up
  run_order.csv     (b) median xung SM và p4_ms theo thứ tự lượt trong tiến trình
  paired_diff.csv   (c) hiệu V7 − V6 theo cặp vòng (median, IQR) cho p2, p3, p4, p5, e2e
  summary.json      ba bảng trên + thông tin chạy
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
GPU_FIELDS = ["timestamp", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "pstate", "utilization.gpu"]
REASON_FIELDS = ["clocks_event_reasons.active", "clocks_throttle_reasons.active"]  # tên mới, tên cũ
GPU_COLUMNS = ["clocks_sm", "clocks_mem", "temperature_gpu", "power_draw", "utilization_gpu"]
PROCESS = ["round", "pair_id", "warmups", "version"]


# ---------------------------------------------------------------- lấy mẫu nền
class GpuSampler:
    def __init__(self, path):
        fields = GPU_FIELDS
        for reason in REASON_FIELDS:  # driver cũ chỉ biết tên throttle
            probe = subprocess.run(["nvidia-smi", f"--query-gpu={reason}", "--format=csv,noheader"], capture_output=True, text=True)
            if probe.returncode == 0:
                fields = GPU_FIELDS + [reason]
                break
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
            self.rows.append(dict(t=time.time(), cpu_util=100 * (1 - (idle - idle0) / max(1, total - total0)), loadavg1=load1))
            total0, idle0 = total, idle

    def stop(self):
        self.halt.set()
        self.join()


def read_gpu(path):
    g = pd.read_csv(path, skipinitialspace=True, dtype=str)
    g = g[g.timestamp.str.match(r"\d{4}/")]  # bỏ dòng hỏng nếu nvidia-smi bị dừng giữa chừng
    g["t"] = [datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp() for s in g.timestamp]  # giờ địa phương, như time.time()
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
    """(a) Spearman theo lượt; hạng tính trong từng (cặp, version) vì khối lượng việc khác nhau giữa các cặp."""
    rows = []
    for w, g in d.groupby("warmups"):
        g = g.dropna(subset=["clocks_sm"])
        r = g.copy()
        for c in ("p4_ms", "p2_ms", "clocks_sm", "cpu_util"):
            r[c] = g.groupby(["pair_id", "version"])[c].rank(pct=True)
        varies = g.clocks_sm.nunique() > 1  # xung không đổi thì tương quan không xác định (NaN)
        rows.append(dict(warmups=w, n_runs=len(g), spearman_clock_p4=r.clocks_sm.corr(r.p4_ms) if varies else np.nan,
                         spearman_clock_p2=r.clocks_sm.corr(r.p2_ms) if varies else np.nan, spearman_cpu_p2=r.cpu_util.corr(r.p2_ms),
                         clock_min=g.clocks_sm.min(), clock_max=g.clocks_sm.max(), sample_gap_ms_median=g.sample_gap_ms.median()))
    return pd.DataFrame(rows)


def run_order(d):
    """(b) Theo thứ tự lượt trong tiến trình: median p4_ms và clocks.sm qua mọi tiến trình."""
    t = d.groupby(["warmups", "version", "run"]).agg(p4_ms_median=("p4_ms", "median"), clocks_sm_median=("clocks_sm", "median"),
                                                     clocks_sm_min=("clocks_sm", "min"), n=("p4_ms", "size")).reset_index()
    steps = []
    for (w, *_), g in d.groupby(["warmups"] + PROCESS[:2] + ["version"]):
        s = g.sort_values("run").p4_ms.pct_change().dropna()
        steps.append(dict(warmups=w, faster=int((s < -0.02).sum()), slower=int((s > 0.02).sum())))
    s = pd.DataFrame(steps).groupby("warmups").sum().reset_index()
    return t.merge(s, on="warmups")


def paired_diff(d):
    """(c) V7 − V6 trên median của từng tiến trình, ghép theo (mức warm-up, cặp, vòng)."""
    per = d.groupby(PROCESS)[METRICS].median().unstack("version")
    diff = pd.DataFrame({m: per[(m, 7)] - per[(m, 6)] for m in METRICS}).reset_index()
    rows = []
    for (w, pair), g in list(diff.groupby(["warmups", "pair_id"])) + [((w, "ALL"), g) for w, g in diff.groupby("warmups")]:
        for m in METRICS:
            rows.append(dict(warmups=w, pair_id=pair, metric=m, median=np.nanmedian(g[m]), iqr=iqr(g[m]), n=int(g[m].notna().sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- đo
def measure(args, out):
    columns = ["p1_ms", "p2_ms", "p3_ms", "p4_ms", "p5_ms", "p6_ms", "kernel_ms", "h2d_ms", "d2h_ms", "e2e_ms", "device_alloc_ms", "host_output_ms"]
    if args.dry_run:
        rng = np.random.default_rng(1)
        fake = []  # mẫu GPU giả, đặt đúng thời điểm từng lượt

        def pair(row, v, w, folder):
            ramp = int(rng.integers(0, 8)) if w == 1 else 0  # warm-up ngắn: vài lượt đầu ở xung thấp
            timings, clocks = [], []
            for k in range(args.runs):
                clock = 870 if k < ramp else 1590
                s = 1590 / clock
                timings.append([0.15 * s, 0.4 + 3.4 * 1.35 * s, 1.25 * 1.35 * s, 1.35 * s, (5.0 if v == 6 else 3.7) * s, 0.25 * s,
                                0, 1.2, 0.7, 15 * s, 0.005, 0.0001])
                clocks.append(clock)
            t_end = time.time()
            e2e = np.array([r[9] for r in timings])
            mids = t_end - (np.cumsum(e2e[::-1])[::-1] - e2e / 2) / 1000
            fake.extend(dict(t=m, clocks_sm=c) for m, c in zip(mids, clocks))
            return {"timings": timings, "timing_columns": columns}, t_end
        inputs = pd.DataFrame([dict(pair_id=p, resolution="small", width=1280, a="", b="") for p in PAIRS])
    else:
        import final_support as fs  # hạ tầng đo của notebook: Runner.pair, threshold, inputs.csv
        if args.build:
            fs.runner.build()
        if args.taskset:
            fs.runner.prefix = ["taskset", "-c", args.taskset] + fs.runner.prefix
        inputs = pd.read_csv(fs.OUT / "inputs.csv")

        def pair(row, v, w, folder):
            result = fs.runner.pair(ROOT / row.a, ROOT / row.b, folder, v, runs=args.runs,
                                    threshold=fs.threshold(row.width), warmups=w)
            return result, (folder / "metrics.json").stat().st_mtime  # CLI ghi file này ngay sau lượt cuối
    inputs = inputs[(inputs.resolution == "small") & inputs.pair_id.isin(PAIRS)]
    if len(inputs) != len(PAIRS):
        raise RuntimeError("inputs.csv thiếu cặp 720p; chạy bước chuẩn bị dataset trước")
    total = args.rounds * len(inputs) * len(args.warmups) * 2
    records, done, started = [], 0, time.time()
    for rnd in range(1, args.rounds + 1):
        order = (6, 7) if rnd % 2 else (7, 6)
        for row in inputs.itertuples():
            for w in args.warmups:
                for v in order:
                    t0 = time.time()
                    result, t_end = pair(row, v, w, out / f"w{w}" / row.pair_id / f"r{rnd:02d}" / f"v{v}")
                    t1 = time.time()
                    for i, values in enumerate(result["timings"], 1):
                        records.append(dict(round=rnd, pair_id=row.pair_id, warmups=w, version=v, run=i, t0=t0, t1=t1, t_end=t_end,
                                            **dict(zip(result["timing_columns"], values))))
                    done += 1
                    elapsed = time.time() - started
                    p4 = np.median([r[3] for r in result["timings"]])
                    print(f"[{done}/{total}] vòng {rnd} · {row.pair_id} · warmups={w} · V{v} · P4 median {p4:.3f} ms · "
                          f"{elapsed / 60:.1f} phút, còn ~{elapsed / done * (total - done) / 60:.1f} phút", flush=True)
    runs = pd.DataFrame(records)
    return runs, (pd.DataFrame(fake) if args.dry_run else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmups", type=int, nargs="+", default=[1, 20, 120], help="các mức warm-up, chạy xen kẽ trong mỗi vòng")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--runs", type=int, default=10, help="lượt đo mỗi tiến trình (như notebook)")
    ap.add_argument("--taskset", help="danh sách CPU cho taskset -c, ví dụ 0")
    ap.add_argument("--lock-sm-clock", type=int, help="khóa xung SM bằng nvidia-smi -lgc (MHz); reset bằng -rgc khi xong")
    ap.add_argument("--build", action="store_true", help="build lại trước khi đo (bắt buộc nếu src/ đổi sau lần build trước)")
    ap.add_argument("--dry-run", action="store_true", help="dữ liệu giả, không gọi GPU: kiểm phần ghi file và phân tích")
    args = ap.parse_args()
    if min(args.warmups) < 1:
        ap.error("--warmups phải ≥ 1")
    if args.dry_run:
        args.rounds = min(args.rounds, 4)
    variant = "dry_run" if args.dry_run else ("taskset" if args.taskset else "clock_locked" if args.lock_sm_clock else "default")
    variant += "_w" + "-".join(map(str, args.warmups))  # chạy riêng từng mức warm-up thì không ghi đè nhau
    out = ROOT / "output/offset_experiment" / variant
    out.mkdir(parents=True, exist_ok=True)
    if args.lock_sm_clock:
        subprocess.run(["nvidia-smi", "-lgc", f"{args.lock_sm_clock},{args.lock_sm_clock}"], check=True)  # không khóa được thì dừng
    gpu = None if args.dry_run else GpuSampler(out / "gpu_samples.csv")
    cpu = CpuSampler()
    cpu.start()
    started = time.time()
    try:
        runs, fake_gpu = measure(args, out)
    finally:
        cpu.stop()
        if gpu:
            gpu.stop()
        if args.lock_sm_clock:
            subprocess.run(["nvidia-smi", "-rgc"])
    cpu_df = pd.DataFrame(cpu.rows, columns=["t", "cpu_util", "loadavg1"])
    cpu_df.to_csv(out / "cpu_samples.csv", index=False)
    gpu_df = fake_gpu if args.dry_run else read_gpu(out / "gpu_samples.csv")
    d = attach(run_times(runs), gpu_df, cpu_df)
    d.to_csv(out / "runs.csv", index=False)
    tables = dict(corr_clock_p4=corr_clock_p4(d), run_order=run_order(d), paired_diff=paired_diff(d))
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    summary = dict(variant=variant, warmups=args.warmups, rounds=args.rounds, runs_per_process=args.runs,
                   minutes=(time.time() - started) / 60, **{k: t.to_dict("records") for k, t in tables.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        for name, t in tables.items():
            print(f"\n== {name} ==\n{t.round(3).to_string(index=False)}")
    print(f"\nXong sau {summary['minutes']:.1f} phút. Kết quả: {out}")
    if args.dry_run:
        # Tự kiểm trên dữ liệu giả: P4 tỷ lệ nghịch với xung SM; P2–P4 không phụ thuộc version; warm-up dài bỏ được pha xung thấp.
        c = tables["corr_clock_p4"].set_index("warmups")
        assert c.loc[1, "spearman_clock_p4"] < -0.9 and c.loc[1, "sample_gap_ms_median"] < 1, c
        p = tables["paired_diff"].set_index(["warmups", "pair_id", "metric"])["median"]
        assert all(abs(p[(w, "ALL", m)]) < 1e-9 for w in args.warmups for m in ("p3_ms", "p4_ms"))
        o = tables["run_order"]
        assert o[o.warmups == 20].clocks_sm_median.eq(1590).all() and o[o.warmups == 1].faster.iloc[0] > 0
        assert o[o.warmups == 20].faster.iloc[0] == 0 and np.isnan(c.loc[20, "spearman_clock_p4"])
        print("dry-run: tự kiểm OK")


if __name__ == "__main__":
    main()
