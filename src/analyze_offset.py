#!/usr/bin/env python3
"""Phân tích độ lệch P2–P4 giữa V6 và V7 (docs/analysis/p2_p4_offset.md).

Chỉ đọc bản sao: CSV, ppm.json và .nsys-rep trong output/final/ được chép vào thư mục tạm,
.nsys-rep được export sang SQLite ở đó; SHA-256 của file gốc được kiểm trước và sau.

    python3 src/analyze_offset.py --nsys /path/to/nsys

Kết quả: docs/analysis/offset/tables/*.csv, docs/analysis/offset/numbers.json, docs/analysis/offset/fig_*.png.
Trace Nsight gồm warm-up (lượt 0) và 10 lượt đo; mọi số Nsight ở đây bỏ lượt 0, trừ cột *_incl_warmup ghi rõ.
"""
import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "output/final"
OUT = ROOT / "docs/analysis/offset"
STAGES = [f"p{i}_ms" for i in range(1, 7)]
REPORTED = ["p2_ms", "p3_ms", "p4_ms", "p5_ms", "e2e_ms"]
RES = ["small", "medium", "large"]
LABEL = {"small": "720p", "medium": "1080p", "large": "4K"}
PAIRS = ["school_standard", "building_standard", "river_standard"]
TRACES = ["v6_small", "v7_small", "v6_large", "v7_large"]
COLOR = {6: "#257de0", 7: "#f47230"}   # dataviz default categorical slots 1, 2 (validated)
MARKER = {6: "o", 7: "^"}
INK, INK2 = "#191919", "#666666"
TRANSITION_TOL = 0.10  # a run whose P1/P4, P3/P4 or P6/P4 is >10% off its pair median changed speed mid-run


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    files = [FINAL / f"timings_v{v}.csv" for v in (6, 7)] + [FINAL / "inputs.csv"]
    for t in TRACES:
        files += [FINAL / f"profiling/{t}.nsys-rep", FINAL / f"profiling/{t}.ppm.json"]
    return files


# ---------------------------------------------------------------- CSV (block đo thời gian)
def load_csv(tmp):
    d = pd.concat([pd.read_csv(tmp / f"timings_v{v}.csv") for v in (6, 7)], ignore_index=True)
    assert d.session.nunique() == 1 and set(d.pair_id) == set(PAIRS)
    # Execution order inside one version block = inputs.csv row order, then run (final_support.measure).
    order = pd.read_csv(tmp / "inputs.csv")[["pair_id", "resolution"]].reset_index().rename(columns={"index": "config_order"})
    d = d.merge(order, on=["pair_id", "resolution"])
    d["seq"] = d.config_order * 10 + d.run
    d["p234_ms"] = d.p2_ms + d.p3_ms + d.p4_ms
    bad = np.zeros(len(d), bool)
    for k in ("p1_ms", "p3_ms", "p6_ms"):
        r = d[k] / d.p4_ms
        med = r.groupby([d.pair_id, d.resolution]).transform("median")
        bad |= (np.abs(r / med - 1) > TRANSITION_TOL).to_numpy()
    d["transition"] = bad
    return d


def distribution(d):
    rows = []
    for (pair, res, v), g in list(d.groupby(["pair_id", "resolution", "version"])) + \
            [(("ALL", r, v), g) for (r, v), g in d.groupby(["resolution", "version"])]:
        for k in REPORTED + ["p234_ms"]:
            x = g[k]
            q1, q3 = x.quantile([.25, .75])
            rows.append(dict(pair_id=pair, resolution=res, version=v, stage=k, n=len(x), median=x.median(), q1=q1, q3=q3,
                             iqr=q3 - q1, min=x.min(), max=x.max(), mean=x.mean(),
                             outliers_1p5iqr=int(((x > q3 + 1.5 * (q3 - q1)) | (x < q1 - 1.5 * (q3 - q1))).sum())))
    t = pd.DataFrame(rows)
    w = t.pivot_table(index=["pair_id", "resolution", "stage"], columns="version", values=["median", "min", "mean", "max"])
    delta = pd.DataFrame({f"d_{s}": w[(s, 7)] - w[(s, 6)] for s in ("median", "min", "mean", "max")}).reset_index()
    return t, delta


def correlations(d):
    """Pearson r của log(P_k / median nhóm) giữa các stage, gộp mọi (cặp, version) trong một mức."""
    out = []
    for res, g in d.groupby("resolution"):
        dev = g.groupby(["pair_id", "version"])[STAGES].transform(lambda x: np.log(x / x.median()))
        c = dev.corr()
        for a, b in [("p2_ms", "p3_ms"), ("p2_ms", "p4_ms"), ("p3_ms", "p4_ms"), ("p1_ms", "p4_ms"), ("p4_ms", "p6_ms"), ("p5_ms", "p6_ms")]:
            out.append(dict(resolution=res, a=a, b=b, pearson_r=c.loc[a, b], n=len(g)))
    return pd.DataFrame(out)


def speed_normalized(d):
    """P4 ≈ thuần GPU (Nsight: ≥98% bận) và cùng khối lượng việc ở V6/V7 → dùng làm thước tốc độ GPU của từng lượt."""
    c = d[~d.transition]
    rows = []
    for (pair, res), g in c.groupby(["pair_id", "resolution"]):
        fit = {}
        for k in ("p2_ms", "p3_ms"):
            a, b = np.polyfit(g.p4_ms, g[k], 1)
            pred = a * g.p4_ms + b
            fit[k] = (a, b, 1 - ((g[k] - pred) ** 2).sum() / ((g[k] - g[k].mean()) ** 2).sum(),
                      {v: (g[k] - pred)[g.version == v].mean() for v in (6, 7)})
        for v in (6, 7):
            h = g[g.version == v]
            rows.append(dict(pair_id=pair, resolution=res, version=v, n_clean=len(h), p4_median=h.p4_ms.median(),
                             p2_over_p4=(h.p2_ms / h.p4_ms).median(), p3_over_p4=(h.p3_ms / h.p4_ms).median(),
                             p2_fit_slope=fit["p2_ms"][0], p2_fit_intercept_ms=fit["p2_ms"][1], p2_fit_r2=fit["p2_ms"][2],
                             p2_resid_mean_ms=fit["p2_ms"][3][v], p3_fit_slope=fit["p3_ms"][0],
                             p3_fit_intercept_ms=fit["p3_ms"][1], p3_fit_r2=fit["p3_ms"][2], p3_resid_mean_ms=fit["p3_ms"][3][v]))
    t = pd.DataFrame(rows)
    # Dự đoán Δmean của P2, P3 chỉ từ ΔP4 (mọi lượt, như notebook) qua đường hồi quy của từng cặp.
    pred = []
    for (pair, res), g in d.groupby(["pair_id", "resolution"]):
        f = t[(t.pair_id == pair) & (t.resolution == res)].iloc[0]
        m = g.groupby("version")[["p2_ms", "p3_ms", "p4_ms"]].mean()
        dp4 = m.p4_ms[7] - m.p4_ms[6]
        pred.append(dict(pair_id=pair, resolution=res, d_p4=dp4, d_p2_obs=m.p2_ms[7] - m.p2_ms[6], d_p2_pred=f.p2_fit_slope * dp4,
                         d_p3_obs=m.p3_ms[7] - m.p3_ms[6], d_p3_pred=f.p3_fit_slope * dp4))
    p = pd.DataFrame(pred)
    agg = p.groupby("resolution")[["d_p4", "d_p2_obs", "d_p2_pred", "d_p3_obs", "d_p3_pred"]].mean()
    agg["d_p234_obs"] = agg.d_p2_obs + agg.d_p3_obs + agg.d_p4
    agg["d_p234_pred"] = agg.d_p2_pred + agg.d_p3_pred + agg.d_p4
    return t, p, agg.reset_index()


def steps_table(d, tol=0.02):
    """Hướng thay đổi của P4 giữa hai lượt liền kề trong một tiến trình (nhanh lên: P4 giảm > tol)."""
    rows = []
    for (v, pair, res), g in d.sort_values("run").groupby(["version", "pair_id", "resolution"]):
        x = g.p4_ms.to_numpy()
        s = x[1:] / x[:-1] - 1
        rows.append(dict(version=v, pair_id=pair, resolution=res, p4_first=x[0], p4_last=x[-1],
                         faster_steps=int((s < -tol).sum()), slower_steps=int((s > tol).sum()), flat_steps=int((np.abs(s) <= tol).sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Nsight (block riêng, có overhead nsys)
def trace(db_path, ppm_path):
    c = sqlite3.connect(db_path)
    name = dict(c.execute("select id, value from StringIds"))
    api = [(s, e, corr, name[n].split("_v")[0]) for s, e, corr, n in
           c.execute("select start, end, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start")]
    ops = [(s, e, corr, name[n]) for s, e, corr, n in c.execute("select start, end, correlationId, shortName from CUPTI_ACTIVITY_KIND_KERNEL")]
    ops += [(s, e, corr, "memcpy") for s, e, corr in c.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_MEMCPY")]
    ops += [(s, e, corr, "memset") for s, e, corr in c.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_MEMSET")]
    ops.sort()
    has_metrics = bool(c.execute("select count(*) from sqlite_master where name = 'GPU_METRICS'").fetchone()[0])
    by_corr = sorted(ops, key=lambda o: o[2])
    corrs = np.array([o[2] for o in by_corr])
    ends = np.maximum.accumulate(np.array([o[1] for o in by_corr]))
    rec = [a for a in api if a[3] == "cudaEventRecord"]
    syncs = [a for a in api if a[3] == "cudaEventSynchronize"]
    assert len(rec) % 50 == 0, "25 Timer/lượt (9 cấp ngoài + 16 copy candidate_count) → 50 cudaEventRecord"
    timed = json.loads(Path(ppm_path).read_text())["timings"]
    assert len(rec) // 50 == len(timed) + 1, "trace = 1 warm-up + các lượt đo"

    def gpu_time(r):
        # CUDA_EVENT không có timestamp: event chạy khi host đẩy lệnh (GPU rảnh) hoặc khi việc trước nó xong.
        k = np.searchsorted(corrs, r[2]) - 1
        return max(r[0], ends[k] if k >= 0 else 0)

    runs, kern_rows = [], []
    for k in range(len(rec) // 50):
        R = rec[50 * k:50 * k + 50]
        win = {"h2d": (R[0], R[1]), "p1": (R[2], R[3]), "p2": (R[4], R[37])}
        for j, n in enumerate(["p3", "p4", "p5", "d2h1", "p6", "d2h2"]):
            win[n] = (R[38 + 2 * j], R[39 + 2 * j])
        inner = [(R[5 + 2 * j], R[6 + 2 * j]) for j in range(16)]
        ctrl = sum(gpu_time(b) - gpu_time(a) for a, b in inner) / 1e6
        for stage, (a, b) in win.items():
            t0, t1 = gpu_time(a), gpu_time(b)
            inside = [(max(s, t0), min(e, t1), nm) for s, e, _, nm in ops if e > t0 and s < t1]
            busy, last, gaps = 0, t0, []
            for s, e, _ in inside:
                if s > last:
                    gaps.append(s - last)
                busy += max(0, e - max(s, last))
                last = max(last, e)
            if t1 > last:
                gaps.append(t1 - last)
            # Host side of this Timer: from cudaEventRecord(start) to the end of its cudaEventSynchronize(stop).
            h0 = a[0]
            h1 = next(s[1] for s in syncs if s[0] >= b[1])
            calls = [x for x in api if h0 <= x[0] < h1]
            row = dict(run=k, stage=stage, window_ms=(t1 - t0) / 1e6, busy_ms=busy / 1e6, idle_ms=(t1 - t0 - busy) / 1e6,
                       kernel_ms=sum(e - s for s, e, nm in inside if nm not in ("memcpy", "memset")) / 1e6,
                       n_kernels=sum(nm not in ("memcpy", "memset") for _, _, nm in inside),
                       n_gaps=len(gaps), gap_mean_us=np.mean(gaps) / 1e3 if gaps else 0.0,
                       gap_p95_us=np.percentile(gaps, 95) / 1e3 if gaps else 0.0, gaps_ns=gaps)
            for fn in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cudaEventSynchronize", "cudaStreamSynchronize", "cudaMemcpyAsync", "cudaMemsetAsync", "cudaEventRecord"):
                sel = [x[1] - x[0] for x in calls if x[3] == fn]
                row[f"{fn}_n"] = len(sel)
                row[f"{fn}_ms"] = sum(sel) / 1e6
            if stage == "p2":
                row["ctrl_ms"] = ctrl
            if k > 0 and stage in ("p1", "p2", "p3", "p4", "p5", "p6"):
                i = int(stage[1]) - 1
                row["event_ms"] = timed[k - 1][i]
                row["est_event_ms"] = row["window_ms"] - (ctrl if stage == "p2" else 0)
            runs.append(row)
        r0 = gpu_time(R[0])
        r1 = gpu_time(rec[50 * (k + 1)]) if k + 1 < len(rec) // 50 else float("inf")
        per = {}
        for s, e, _, nm in ops:
            if r0 <= s < r1 and nm not in ("memcpy", "memset"):
                per[nm] = per.get(nm, 0) + (e - s)
        kern_rows += [dict(run=k, kernel=n, ms=v / 1e6) for n, v in per.items()]
    return pd.DataFrame(runs), pd.DataFrame(kern_rows), has_metrics


def nsys_summary(tr):
    rows, kern_tab = [], []
    for name, (runs, kern, _) in tr.items():
        warm = runs[(runs.run == 0) & (runs.stage == "p4")].busy_ms.iloc[0]
        r = runs[runs.run > 0]  # bỏ warm-up
        p4busy = r[r.stage == "p4"].set_index("run").busy_ms
        for stage, g in r.groupby("stage"):
            gaps = np.concatenate([np.asarray(x, float) for x in g.gaps_ns]) / 1e3
            g = g.set_index("run")
            var = g.window_ms.var()
            rows.append(dict(trace=name, stage=stage, window_ms=g.window_ms.mean(), busy_ms=g.busy_ms.mean(),
                             kernel_ms=g.kernel_ms.mean(), idle_ms=g.idle_ms.mean(), idle_share=g.idle_ms.sum() / g.window_ms.sum(),
                             idle_min_ms=g.idle_ms.min(), idle_max_ms=g.idle_ms.max(), busy_min_ms=g.busy_ms.min(), busy_max_ms=g.busy_ms.max(),
                             n_kernels=g.n_kernels.mean(), n_gaps=g.n_gaps.mean(), gap_mean_us=gaps.mean() if len(gaps) else 0,
                             gap_p95_us=np.percentile(gaps, 95) if len(gaps) else 0,
                             # Phần biến thiên giữa các lượt của cửa sổ do kernel (busy) và do khoảng rảnh (idle); hai phần cộng lại = 1.
                             var_share_busy=np.cov(g.busy_ms, g.window_ms)[0, 1] / var if var > 0 else np.nan,
                             var_share_idle=np.cov(g.idle_ms, g.window_ms)[0, 1] / var if var > 0 else np.nan,
                             r_busy_vs_p4busy=np.corrcoef(g.busy_ms, p4busy.loc[g.index])[0, 1],
                             r_idle_vs_p4busy=np.corrcoef(g.idle_ms, p4busy.loc[g.index])[0, 1],
                             p4_busy_warmup_ms=warm,
                             max_abs_est_minus_event_ms=(g.est_event_ms - g.event_ms).abs().max() if "event_ms" in g else np.nan,
                             **{c: g[c].mean() for c in g.columns if c.endswith("_n") or (c.startswith("cuda") and c.endswith("_ms"))}))
        everything = kern.pivot_table(index="run", columns="kernel", values="ms")
        k = everything.loc[1:]  # bỏ warm-up (lượt 0)
        for kn in k.columns:
            x = k[kn]
            slow = x.idxmax()
            kern_tab.append(dict(trace=name, kernel=kn, run_min_ms=x.min(), run_max_ms=x.max(), max_over_min=x.max() / x.min(),
                                 slowest_timed_run=slow, warmup_ms=everything[kn].get(0, np.nan),
                                 max_over_min_incl_warmup=everything[kn].max() / everything[kn].min(),
                                 r_vs_p4busy=np.corrcoef(x, p4busy.loc[x.index])[0, 1]))
    return pd.DataFrame(rows), pd.DataFrame(kern_tab)


# ---------------------------------------------------------------- hình
def style(ax, title, ylabel):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    ax.tick_params(labelsize=7, colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.grid(axis="y", color="#ececec", linewidth=0.6)
    ax.set_axisbelow(True)


def fig_strip(d, path):
    fig, axes = plt.subplots(3, 5, figsize=(15, 8.5))
    rng = np.random.default_rng(0)
    for i, res in enumerate(RES):
        for j, k in enumerate(REPORTED):
            ax = axes[i, j]
            for p, pair in enumerate(PAIRS):
                for v, off in ((6, -0.18), (7, 0.18)):
                    g = d[(d.resolution == res) & (d.pair_id == pair) & (d.version == v)]
                    x = p + off + rng.uniform(-0.06, 0.06, len(g))
                    ax.scatter(x, g[k], s=22, marker=MARKER[v], color=COLOR[v], edgecolor="white", linewidth=0.6,
                               label=f"V{v}" if p == 0 else None, zorder=3)
                    ax.hlines(g[k].median(), p + off - 0.13, p + off + 0.13, color=INK, linewidth=1.2, zorder=4)
            ax.set_xticks(range(3), [s.split("_")[0] for s in PAIRS])
            style(ax, f"{LABEL[res]} · {k.replace('_ms', '').upper()}", "ms")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Thời gian từng lượt (10 lượt/bản, gạch đen = median) · nguồn: output/final/timings_v6.csv, timings_v7.csv",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_timeline(d, path):
    fig, axes = plt.subplots(2, 1, figsize=(13, 5.5), sharey=True)
    for ax, v in zip(axes, (6, 7)):
        g = d[d.version == v].sort_values("seq")
        ax.plot(g.seq, g.p4_ms, color=COLOR[v], linewidth=1, zorder=2)
        ax.scatter(g.seq, g.p4_ms, s=14, marker=MARKER[v], color=COLOR[v], zorder=3,
                   edgecolor=np.where(g.transition, INK, "white"), linewidth=np.where(g.transition, 1.0, 0.5))
        for (pair, res), h in g.groupby(["pair_id", "resolution"]):
            x0 = h.seq.min()
            ax.axvline(x0 - 0.5, color="#dddddd", linewidth=0.6, zorder=1)
            ax.text(x0 + 4.5, ax.get_ylim()[1] if False else 2.12, f"{pair.split('_')[0]}\n{LABEL[res]}", fontsize=6.5,
                    color=INK2, ha="center", va="top")
        style(ax, f"Khối đo V{v}: P4 theo thứ tự chạy (viền đen = lượt đổi tốc độ giữa chừng)", "P4 (ms)")
        ax.set_xticks([])
    axes[0].set_ylim(0.8, 2.2)
    fig.suptitle("P4 (matching, ≥98% GPU bận theo Nsight) dùng làm thước tốc độ GPU · nguồn: timings_v6.csv, timings_v7.csv",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_p2_vs_p4(d, sn, path):
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for i, res in enumerate(RES):
        for j, pair in enumerate(PAIRS):
            ax = axes[i, j]
            g = d[(d.resolution == res) & (d.pair_id == pair)]
            for v in (6, 7):
                h = g[g.version == v]
                ax.scatter(h.p4_ms, h.p2_ms, s=26, marker=MARKER[v], label=f"V{v}",
                           facecolor=np.where(h.transition, "white", COLOR[v]), edgecolor=COLOR[v], linewidth=1.0, zorder=3)
            f = sn[(sn.pair_id == pair) & (sn.resolution == res)].iloc[0]
            xs = np.linspace(g.p4_ms.min(), g.p4_ms.max(), 2)
            ax.plot(xs, f.p2_fit_slope * xs + f.p2_fit_intercept_ms, color=INK2, linewidth=1, linestyle="--", zorder=2)
            ax.text(0.03, 0.95, f"P2 = {f.p2_fit_slope:.2f}·P4 {f.p2_fit_intercept_ms:+.2f}\nR² = {f.p2_fit_r2:.3f}",
                    transform=ax.transAxes, fontsize=7, color=INK, va="top")
            style(ax, f"{LABEL[res]} · {pair.split('_')[0]}", "P2 (ms)")
            ax.set_xlabel("P4 (ms)", fontsize=8, color=INK2)
    axes[0, 2].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("P2 theo P4 trong cùng lượt (điểm rỗng = lượt đổi tốc độ, không dùng để fit) · nguồn: timings_v6.csv, timings_v7.csv",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_nsys(tr, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, name in zip(axes.flat, TRACES):
        r = tr[name][0]
        r = r[(r.run > 0) & r.stage.isin(["p2", "p3", "p4"])]
        x = np.arange(1, 11)
        bottom = np.zeros(10)
        for stage, shade in (("p2", 1.0), ("p3", 0.75), ("p4", 0.5)):
            g = r[r.stage == stage].sort_values("run")
            ax.bar(x, g.busy_ms, bottom=bottom, width=0.7, color="#257de0", alpha=shade, edgecolor="white", linewidth=1,
                   label=f"{stage.upper()} kernel/memcpy" if name == TRACES[0] else None)
            bottom += g.busy_ms.to_numpy()
            ax.bar(x, g.idle_ms, bottom=bottom, width=0.7, color="#b8b8b8", alpha=shade, edgecolor="white", linewidth=1,
                   label=f"{stage.upper()} GPU rảnh" if name == TRACES[0] else None)
            bottom += g.idle_ms.to_numpy()
        style(ax, f"{name}: P2+P3+P4 theo lượt", "ms")
        ax.set_xticks(x)
        ax.set_xlabel("lượt", fontsize=8, color=INK2)
    axes[0, 0].legend(fontsize=6.5, frameon=False, ncol=3, loc="lower left")
    fig.suptitle("Nsight, trace school_standard: phần GPU bận và GPU rảnh trong cửa sổ event · nguồn: output/final/profiling/*.nsys-rep",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsys", required=True, help="đường dẫn nsys (≥ 2025.3) để export .nsys-rep sang SQLite")
    args = ap.parse_args()
    before = {str(p.relative_to(ROOT)): sha(p) for p in sources()}
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for p in sources():
            shutil.copy2(p, tmp / p.name)
        for t in TRACES:
            subprocess.run([args.nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(tmp / f"{t}.sqlite"),
                            str(tmp / f"{t}.nsys-rep")], check=True, capture_output=True)
        d = load_csv(tmp)
        dist, delta = distribution(d)
        corr = correlations(d)
        sn, pred, agg = speed_normalized(d)
        tr = {t: trace(tmp / f"{t}.sqlite", tmp / f"{t}.ppm.json") for t in TRACES}
    ns, kt = nsys_summary(tr)
    runs = pd.concat([r.assign(trace=t) for t, (r, _, _) in tr.items()]).drop(columns="gaps_ns")

    # Bước 4: tỷ lệ rảnh (Nsight) và độ lệch CSV theo mức
    step4 = []
    for res in RES:
        m = d[d.resolution == res].groupby("version")[["p2_ms", "p3_ms", "p4_ms", "p234_ms"]].mean()
        row = dict(resolution=res, csv_p234_v6=m.p234_ms[6], csv_p234_v7=m.p234_ms[7], csv_d_p234=m.p234_ms[7] - m.p234_ms[6],
                   csv_d_p234_pct=100 * (m.p234_ms[7] / m.p234_ms[6] - 1), csv_d_p4_pct=100 * (m.p4_ms[7] / m.p4_ms[6] - 1),
                   csv_d_p2_pct=100 * (m.p2_ms[7] / m.p2_ms[6] - 1), csv_d_p3_pct=100 * (m.p3_ms[7] / m.p3_ms[6] - 1))
        for v in (6, 7):
            t = f"v{v}_{res}"
            if t in tr:
                g = ns[(ns.trace == t) & ns.stage.isin(["p2", "p3", "p4"])]
                row[f"nsys_idle_share_v{v}"] = g.idle_ms.sum() / g.window_ms.sum()
                row[f"nsys_idle_ms_v{v}"] = g.idle_ms.sum()
        step4.append(row)
    step4 = pd.DataFrame(step4)

    for nm, t in dict(step2_distribution=dist, step2_deltas=delta, step2_correlation=corr, step2_speed_normalized=sn,
                      step2_prediction_by_pair=pred, step2_prediction_by_resolution=agg, step3_nsys_runs=runs,
                      step3_nsys_summary=ns, step3_kernel_by_run=kt, step4_resolution=step4).items():
        t.to_csv(OUT / "tables" / f"{nm}.csv", index=False, float_format="%.6g")
    steps_table(d).to_csv(OUT / "tables/step2_step_direction.csv", index=False, float_format="%.6g")
    d[["pair_id", "resolution", "version", "run", "seq", "transition", *STAGES, "e2e_ms"]].to_csv(
        OUT / "tables/step2_runs_flagged.csv", index=False, float_format="%.6g")
    fig_strip(d, OUT / "fig_strip.png")
    fig_timeline(d, OUT / "fig_timeline_p4.png")
    fig_p2_vs_p4(d, sn, OUT / "fig_p2_vs_p4.png")
    fig_nsys(tr, OUT / "fig_nsys_busy_idle.png")

    after = {str(p.relative_to(ROOT)): sha(p) for p in sources()}
    assert before == after, "dữ liệu gốc trong output/final/ đã đổi"
    json.dump(dict(source_sha256=before, gpu_metrics_in_trace={t: m for t, (_, _, m) in tr.items()},
                   transition_runs=d[d.transition][["pair_id", "resolution", "version", "run"]].to_dict("records")),
              open(OUT / "numbers.json", "w"), indent=1, ensure_ascii=False)
    print("ok:", OUT)


if __name__ == "__main__":
    main()
