#!/usr/bin/env python3
"""Phân tích kết quả thí nghiệm bước 5 (offset_results.zip) cho Mục 5 của docs/analysis/p2_p4_offset.md.

    python3 src/analyze_step5.py                      # zip mặc định: offset_results.zip ở gốc repo

Không sửa zip: giải nén vào thư mục tạm, kiểm SHA-256 trước và sau. Số tham chiếu output đọc từ output/final/ (chỉ đọc).
Ghi docs/analysis/step5/: CSV gốc từ Colab, log nvidia-smi đã lọc, bảng (a)(b)(c), validity.json và bốn hình.
"""
import argparse
import hashlib
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/analysis/step5"
REF = ROOT / "output/final"
sys.path.insert(0, str(ROOT / "src"))
import offset_experiment as oe  # read_gpu, corr_clock_p4: cùng định nghĩa với bảng đã in trên Colab

WARM = (1, 20, 120)
COLOR = {1: "#257de0", 20: "#f47230", 120: "#00b894"}  # dataviz categorical slots 1-3 (validator: pass, contrast WARN -> có bảng số)
MARKER = {1: "o", 20: "s", 120: "^"}
INK, INK2, GRID = "#191919", "#666666", "#ececec"
METRICS = ["p2_ms", "p3_ms", "p4_ms", "p5_ms", "e2e_ms"]
PROCESS = ["warmups", "pair_id", "round", "version"]
TOL = 0.02          # cùng ngưỡng với docs/analysis/offset/tables/step2_step_direction.csv
HIGH = 1.05         # "P4 cao": > 1.05 × median P4 của (cặp, bản) trong cả phiên
SEED, BOOT = 20261213, 10_000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract(zip_path, dest):
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Đường dẫn không hợp lệ trong zip: {name}")
        z.extractall(dest)


def validity(base, runs, gpu, cmax):
    exp = base / "output/offset_experiment"
    folder = next(exp.glob("default_w*"))
    q = (exp / "nvidia_smi_q.txt").read_text()
    grab = lambda key: re.search(rf"{key}\s*:\s*(.+)", q).group(1).strip()
    procs = []
    for m in sorted(folder.glob("w*/*/r*/v*/metrics.json")):
        w, pair, r, v = m.relative_to(folder).parts[:4]
        j = json.loads(m.read_text())
        meas = json.loads((m.parent / "measurement.json").read_text())
        procs.append(dict(warmups=int(w[1:]), pair_id=pair, round=int(r[1:]), version=int(v[1:]), success=j["success"],
                          warmups_json=j["warmups"], n_timings=len(j["timings"]), binary=meas["binary_sha256"],
                          output=output_key(j, meas), environment=json.dumps(j["environment"], sort_keys=True)))
    p = pd.DataFrame(procs)
    reference = {}
    for pair, v in p[["pair_id", "version"]].drop_duplicates().itertuples(index=False):
        d = REF / pair / "small" / f"v{v}"
        reference[(pair, v)] = output_key(json.loads((d / "metrics.json").read_text()), json.loads((d / "measurement.json").read_text()))
    p["matches_reference"] = [o == reference[(a, b)] for o, a, b in zip(p.output, p.pair_id, p.version)]
    inputs = pd.read_csv(base / "output/final/inputs.csv")
    pairs = list(dict.fromkeys(inputs[inputs.resolution == "small"].pair_id))[:3]
    design = [(rnd, pr, w, v) for rnd in range(1, 21) for pr in pairs for w in WARM for v in ((6, 7) if rnd % 2 else (7, 6))]
    present = set(p[PROCESS[:0] + ["round", "pair_id", "warmups", "version"]].itertuples(index=False, name=None))
    order = runs.groupby(["round", "pair_id", "warmups", "version"]).t0.first().sort_values()
    dt = np.diff(gpu.t.to_numpy()) * 1000
    reasons = gpu.clocks_event_reasons_active.astype(str).str.strip().value_counts().to_dict()
    local = pd.read_csv(REF / "inputs.csv").set_index(["pair_id", "resolution"])
    same_input = all(local.loc[(r.pair_id, "small"), ["source_a_sha256", "source_b_sha256"]].tolist() == [r.source_a_sha256, r.source_b_sha256]
                     for r in inputs[inputs.resolution == "small"].itertuples() if r.pair_id in pairs)
    return dict(
        gpu=grab("Product Name"), driver=grab("Driver Version"), cuda=grab("CUDA Version"), environment=sorted(p.environment.unique()),
        commit=(base / "commit.txt").read_text().strip(), minutes=json.loads((folder / "summary.json").read_text())["minutes"],
        processes=len(p), expected_processes=len(design), runs_rows=len(runs),
        missing=sorted(set(design) - {(r, pr, w, v) for r, pr, w, v in present}), failed=p[~p.success][PROCESS].values.tolist(),
        warmups_match_folder=bool((p.warmups == p.warmups_json).all()), timings_per_process=sorted(p.n_timings.unique().tolist()),
        runs_per_process=sorted(runs.groupby(PROCESS).size().unique().tolist()), binary_hashes=int(p.binary.nunique()),
        order_matches_design=list(order.index) == design, pairs=pairs, same_input_hashes_as_output_final=bool(same_input),
        outputs_match_reference=int(p.matches_reference.sum()),
        v6_v7_same_keypoints_matches=bool(p.assign(k=p.output.str[:3]).groupby("pair_id").k.nunique().eq(1).all()),
        gpu_samples=len(gpu), gpu_span_s=float(gpu.t.iloc[-1] - gpu.t.iloc[0]),
        period_ms=dict(median=float(np.median(dt)), mean=float(dt.mean()), p95=float(np.percentile(dt, 95)), max=float(dt.max())),
        gaps_over_200ms=int((dt > 200).sum()), gaps_over_250ms=int((dt > 250).sum()),
        session_covered=bool(gpu.t.iloc[0] <= runs.t0.min() and gpu.t.iloc[-1] >= runs.t1.max() - 0.2),
        submitted_e2e_720p_mean_ms={v: float(np.mean([t[9] for pr in pairs for t in json.loads((REF / pr / "small" / f"v{v}/metrics.json").read_text())["timings"]]))
                                    for v in (6, 7)},  # cột 9 = e2e_ms theo timing_columns
        reason_field="clocks_event_reasons_active", reasons=reasons, pstates=gpu.pstate.astype(str).str.strip().value_counts().to_dict(),
        clock_max_mhz=int(cmax), temperature_c=[int(gpu.temperature_gpu.min()), int(gpu.temperature_gpu.max())],
        power_w=[float(gpu.power_draw.min()), float(gpu.power_draw.max())],
        runs_without_clock=int(runs.clocks_sm.isna().sum()),
        sample_gap_ms=dict(median=float(runs.sample_gap_ms.median()), max=float(runs.sample_gap_ms.max())))


def output_key(j, meas):
    return (j["keypoints_a"], j["keypoints_b"], j["matches"], j["inliers"], j["ransac_iteration"], tuple(j["H_B_to_A"]),
            j["canvas_width"], j["canvas_height"], meas["output_sha256"].get("panorama.png"))


def table_a(runs, cmax):
    pre = oe.corr_clock_p4(runs).set_index("warmups")
    rows = []
    for w, g in runs.dropna(subset=["clocks_sm"]).groupby("warmups"):
        varies = g.clocks_sm.nunique() > 1
        low, high = g.clocks_sm < cmax, g.high_p4
        rows.append(dict(
            warmups=w, n_runs=len(g), n_processes=g.groupby(PROCESS).ngroups,
            spearman_clock_p4_within=pre.loc[w, "spearman_clock_p4"],
            spearman_clock_p4_pooled=g.clocks_sm.rank().corr(g.p4_ms.rank()) if varies else np.nan,
            pearson_clock_p4_pooled=g.clocks_sm.corr(g.p4_ms) if varies else np.nan,
            spearman_clock_p2_within=pre.loc[w, "spearman_clock_p2"], spearman_cpu_p2_within=pre.loc[w, "spearman_cpu_p2"],
            clock_min=int(g.clocks_sm.min()), clock_max=int(g.clocks_sm.max()),
            runs_low_clock=int(low.sum()), processes_low_clock=int(g[low].groupby(PROCESS).ngroups),
            runs_high_p4=int(high.sum()), runs_high_p4_low_clock=int((high & low).sum()),
            sample_gap_ms_median=g.sample_gap_ms.median(), sample_gap_ms_max=g.sample_gap_ms.max(),
            gpu_samples_per_process_median=g.groupby(PROCESS).t_gpu.nunique().median()))
    return pd.DataFrame(rows)


def clock_levels(runs):
    """P4 tương đối (so với median của cùng (cặp, bản) ở xung tối đa) theo từng mức xung."""
    cmax = runs.clocks_sm.max()
    base = runs[runs.clocks_sm == cmax].groupby(["pair_id", "version"]).p4_ms.median().rename("p4_at_max")
    r = runs.join(base, on=["pair_id", "version"]).assign(rel=lambda x: x.p4_ms / x.p4_at_max)
    t = r.groupby("clocks_sm").agg(n_runs=("rel", "size"), p4_rel_median=("rel", "median"), p4_ms_median=("p4_ms", "median")).reset_index()
    t["p4_rel_if_inverse"] = cmax / t.clocks_sm
    fit = dict(pearson_p4rel_vs_inverse_clock=float(r.rel.corr(cmax / r.clocks_sm)),
               p4_times_clock_median=float((r.p4_ms * r.clocks_sm).median()),
               p4_at_max_median_by_version={int(v): float(x) for v, x in base.groupby("version").median().items()})
    return t, fit


def table_b(runs, cmax):
    cols = dict(clocks_sm_median=("clocks_sm", "median"), clocks_sm_mean=("clocks_sm", "mean"), p4_ms_median=("p4_ms", "median"),
                p4_ms_mean=("p4_ms", "mean"), e2e_ms_median=("e2e_ms", "median"), runs_low_clock=("clocks_sm", lambda c: int((c < cmax).sum())),
                n=("p4_ms", "size"))
    order = pd.concat([runs.groupby(["warmups", "version", "run"]).agg(**cols).reset_index(),
                       runs.groupby(["warmups", "run"]).agg(**cols).reset_index().assign(version="ALL")])
    steps = []
    for key, g in runs.sort_values("run").groupby(PROCESS):
        x = g.p4_ms.to_numpy()
        s = x[1:] / x[:-1] - 1
        steps.append(dict(zip(PROCESS, key), faster=int((s < -TOL).sum()), slower=int((s > TOL).sum()), flat=int((abs(s) <= TOL).sum()),
                          ends_faster=bool(x[-1] < x[0]), ends_faster_2pct=bool(x[-1] < x[0] * (1 - TOL))))
    s = pd.DataFrame(steps)
    agg = dict(faster=("faster", "sum"), slower=("slower", "sum"), flat=("flat", "sum"), processes=("faster", "size"),
               ends_faster=("ends_faster", "sum"), ends_faster_2pct=("ends_faster_2pct", "sum"))
    summary = pd.concat([s.groupby(["warmups", "version"]).agg(**agg).reset_index(),
                         s.groupby("warmups").agg(**agg).reset_index().assign(version="ALL")])
    return order, summary


def table_c(runs):
    per = runs.groupby(PROCESS)[METRICS].median().unstack("version")
    diff = pd.DataFrame({m: per[(m, 7)] - per[(m, 6)] for m in METRICS}).reset_index()
    rows = []
    for w in WARM:
        for pair in ["ALL", *sorted(diff.pair_id.unique())]:
            sel = (diff.warmups == w) & ((diff.pair_id == pair) | (pair == "ALL"))
            psel = (per.index.get_level_values("warmups") == w) & ((per.index.get_level_values("pair_id") == pair) | (pair == "ALL"))
            for m in METRICS:
                x = diff.loc[sel, m].to_numpy()
                rng = np.random.default_rng(SEED)  # mỗi ô một seed cố định: không phụ thuộc thứ tự vòng lặp
                boot = np.median(x[rng.integers(0, len(x), (BOOT, len(x)))], axis=1)
                q25, q75 = np.percentile(x, [25, 75])
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append(dict(warmups=w, pair_id=pair, metric=m, n=len(x), median=np.median(x), q25=q25, q75=q75, iqr=q75 - q25,
                                 ci95_lo=lo, ci95_hi=hi, iqr_covers_0=bool(q25 <= 0 <= q75), ci95_covers_0=bool(lo <= 0 <= hi),
                                 share_v7_lower=float((x < 0).mean()), v6_median=float(per.loc[psel, (m, 6)].median()),
                                 v7_median=float(per.loc[psel, (m, 7)].median())))
    return pd.DataFrame(rows), diff


# ---------------------------------------------------------------- hình
def style(ax, title=None, ylabel=None, xlabel=None):
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    ax.tick_params(labelsize=7, colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def warm_legend(ax, loc="best"):
    handles = [plt.Line2D([], [], color=COLOR[w], marker=MARKER[w], linestyle="", markersize=6, label=f"warm-up {w}") for w in WARM]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc=loc)


def fig_timeline(gpu, spans, t0, path):
    fig, axes = plt.subplots(4, 1, figsize=(10, 7.4), gridspec_kw=dict(height_ratios=[3, 0.35, 1.4, 2.6], hspace=0.55))
    t = gpu.t - t0
    for ax, lim in ((axes[0], None), (axes[3], (-1, 15))):
        g = gpu if lim is None else gpu[(t >= lim[0]) & (t <= lim[1])]
        x = g.t - t0
        ax.step(x, g.clocks_sm, where="post", color=INK, linewidth=0.6 if lim is None else 1.0, label="clocks.sm")
        p8 = g.pstate.astype(str).str.strip() == "P8"
        ax.scatter(x[p8], g.clocks_sm[p8], marker="v", s=22, color=INK2, zorder=3, label="mẫu ở pstate P8")
        if lim is not None:
            for s in spans[(spans.t1 - t0 >= lim[0]) & (spans.t0 - t0 <= lim[1])].itertuples():
                ax.axvspan(s.t0 - t0, s.t1 - t0, ymin=0, ymax=0.06, color=COLOR[s.warmups], linewidth=0)
            ax.set_xlim(*lim)
        ax.set_ylim(0, 1700)
    style(axes[0], "clocks.sm trong cả phiên (mẫu nvidia-smi, chu kỳ thực ~120 ms)", "MHz")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    for s in spans.itertuples():
        axes[1].axvspan(s.t0 - t0, s.t1 - t0, color=COLOR[s.warmups], linewidth=0)
    axes[1].set_yticks([]); axes[1].set_xlim(axes[0].get_xlim())
    style(axes[1], "Tiến trình đang chạy (màu = mức warm-up)")
    axes[1].grid(False)
    warm_legend(axes[1], "upper right")
    axes[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOR[w], label=f"warm-up {w}") for w in WARM],
                   fontsize=7, frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 2.6))
    axes[2].plot(t, gpu.temperature_gpu, color=INK, linewidth=0.8)
    axes[2].set_xlim(axes[0].get_xlim())
    style(axes[2], "temperature.gpu", "°C", "giây kể từ lúc bắt đầu tiến trình đầu tiên")
    style(axes[3], "Phóng to 15 s đầu (vạch màu dưới đáy = tiến trình theo mức warm-up)", "MHz", "giây")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_scatter(runs, fit, path):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    rng = np.random.default_rng(0)
    ymax = 1.6
    for w in WARM:
        g = runs[runs.warmups == w]
        ax.scatter(g.clocks_sm + rng.uniform(-6, 6, len(g)), g.p4_ms.clip(upper=ymax), s=14, marker=MARKER[w], color=COLOR[w],
                   alpha=0.55, edgecolor="white", linewidth=0.4, zorder=3 if w == 1 else 2)
    c = np.linspace(runs.clocks_sm.min() - 20, runs.clocks_sm.max() + 10, 100)
    ax.plot(c, fit["p4_times_clock_median"] / c, color=INK2, linewidth=1, linestyle="--",
            label=f"P4 = {fit['p4_times_clock_median']:.0f} / clocks.sm")
    out = runs[runs.p4_ms > ymax]
    for r in out.itertuples():
        ax.annotate(f"{r.p4_ms:.2f} ms (ngoài khung)", (r.clocks_sm, ymax), xytext=(-120, -4), textcoords="offset points",
                    fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
    ax.set_ylim(0.8, ymax + 0.05)
    style(ax, "P4 theo clocks.sm của mẫu nvidia-smi gần nhất, từng lượt (3600 lượt)", "P4 (ms)", "clocks.sm (MHz, rung ±6 MHz để thấy điểm chồng)")
    warm_legend(ax, "upper right")
    ax.legend(handles=ax.get_legend().legend_handles + [plt.Line2D([], [], color=INK2, linestyle="--", label=f"P4 = {fit['p4_times_clock_median']:.0f} / clocks.sm")],
              fontsize=7, frameon=False, loc="lower left")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_run_order(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, ylabel in ((axes[0], "p4_ms", "P4 (ms)"), (axes[1], "clocks_sm", "clocks.sm (MHz)")):
        for w in WARM:
            g = runs[runs.warmups == w].groupby("run")[col]
            ax.plot(g.median().index, g.median(), color=COLOR[w], marker=MARKER[w], markersize=5, linewidth=2, label=f"warm-up {w}: median")
            ax.plot(g.mean().index, g.mean(), color=COLOR[w], linewidth=1.2, linestyle="--", label=f"warm-up {w}: trung bình")
        ax.set_xticks(range(1, 11))
        style(ax, f"{ylabel} theo thứ tự lượt", ylabel, "lượt đo trong tiến trình")
    fig.suptitle("120 tiến trình mỗi mức warm-up, gộp V6 và V7", fontsize=10, color=INK, x=0.01, ha="left")
    axes[0].legend(fontsize=7, frameon=False, ncol=1, loc="upper right")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_diff_box(diff, path):
    names = {"p2_ms": "P2", "p3_ms": "P3", "p4_ms": "P4", "p5_ms": "P5", "e2e_ms": "E2E"}
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.6))
    for ax, m in zip(axes, METRICS):
        data = [diff.loc[diff.warmups == w, m] for w in WARM]
        b = ax.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color=INK, linewidth=1.4),
                       flierprops=dict(marker=".", markersize=3, markeredgecolor=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        for patch, w in zip(b["boxes"], WARM):
            patch.set(facecolor=COLOR[w], alpha=0.55, edgecolor=INK2)
        ax.axhline(0, color=INK2, linewidth=0.8, linestyle=":")
        ax.set_xticks([1, 2, 3], [str(w) for w in WARM])
        style(ax, names[m], "V7 − V6 (ms)" if m == "p2_ms" else None, "warm-up")
    fig.suptitle("Hiệu V7 − V6 trên median từng tiến trình, ghép theo (warm-up, cặp, vòng); n = 60 mỗi hộp", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, default=ROOT / "offset_results.zip")
    args = ap.parse_args()
    before = sha(args.zip)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        extract(args.zip, base)
        folder = next((base / "output/offset_experiment").glob("default_w*"))
        runs = pd.read_csv(folder / "runs.csv").assign(resolution="small")  # bước 5 chỉ đo 720p; cột cần cho oe.corr_clock_p4
        gpu = oe.read_gpu(folder / "gpu_samples.csv", 0)  # summary.json của bước 5 chưa ghi độ lệch UTC; dời ngay dưới đây
        # read_gpu đọc timestamp theo giờ địa phương của máy đang chạy; dời về giờ của máy Colab bằng cặp (timestamp, t_gpu) đã ghép sẵn trong runs.csv
        utc = lambda s: pd.to_datetime(s.astype(str).str.strip(), format="%Y/%m/%d %H:%M:%S.%f").astype("int64") / 1e9
        shift = (runs.t_gpu - utc(runs.timestamp)).median()
        gpu["t"] = utc(gpu.timestamp) + shift
        if not np.allclose(runs.t_gpu, utc(runs.timestamp) + shift, atol=1e-3):
            raise RuntimeError("Không dựng lại được thời điểm mẫu nvidia-smi")
        cmax = runs.clocks_sm.max()
        runs["high_p4"] = runs.p4_ms > HIGH * runs.groupby(["pair_id", "version"]).p4_ms.transform("median")
        v = validity(base, runs, gpu, cmax)
        for name in ("corr_clock_p4.csv", "run_order.csv", "paired_diff.csv", "summary.json"):
            (OUT / f"colab_{name}").write_bytes((folder / name).read_bytes())
    t0 = runs.t0.min()
    spans = runs.groupby(PROCESS).agg(t0=("t0", "first"), t1=("t1", "first")).reset_index()
    idx = np.searchsorted(spans.sort_values("t0").t0.to_numpy(), gpu.t.to_numpy(), side="right") - 1
    s = spans.sort_values("t0").reset_index(drop=True)
    active = (idx >= 0) & (gpu.t.to_numpy() <= s.t1.to_numpy()[idx.clip(0)])
    log = gpu.drop(columns=["timestamp"], errors="ignore").assign(
        t_s=(gpu.t - t0).round(3), active_warmups=np.where(active, s.warmups.to_numpy()[idx.clip(0)], np.nan),
        active_version=np.where(active, s.version.to_numpy()[idx.clip(0)], np.nan)).drop(columns=["t"])
    log.to_csv(OUT / "gpu_samples_filtered.csv", index=False)
    a = table_a(runs, cmax)
    levels, fit = clock_levels(runs)
    b_order, b_steps = table_b(runs, cmax)
    c, diff = table_c(runs)
    v["clock_fit"] = fit
    a.to_csv(OUT / "table_a_corr.csv", index=False, float_format="%.6g")
    levels.to_csv(OUT / "table_a_clock_levels.csv", index=False, float_format="%.6g")
    b_order.to_csv(OUT / "table_b_run_order.csv", index=False, float_format="%.6g")
    b_steps.to_csv(OUT / "table_b_steps.csv", index=False)
    c.to_csv(OUT / "table_c_paired_diff.csv", index=False, float_format="%.6g")
    diff.to_csv(OUT / "table_c_rounds.csv", index=False, float_format="%.6g")
    fig_timeline(gpu, spans, t0, OUT / "fig_step5_timeline.png")
    fig_scatter(runs, fit, OUT / "fig_step5_p4_vs_clock.png")
    fig_run_order(runs, OUT / "fig_step5_run_order.png")
    fig_diff_box(diff, OUT / "fig_step5_diff_box.png")
    after = sha(args.zip)
    if before != after:
        raise RuntimeError("SHA-256 của zip đổi trong lúc chạy")
    v["zip"] = dict(path=args.zip.name, sha256=before, sha256_after=after, bytes=args.zip.stat().st_size)
    (OUT / "validity.json").write_text(json.dumps(v, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    problems = [k for k, ok in (("missing", not v["missing"]), ("failed", not v["failed"]), ("order", v["order_matches_design"]),
                                ("reference", v["outputs_match_reference"] == v["processes"]), ("count", v["processes"] == v["expected_processes"]))
                if not ok]
    print("zip sha256", before, "(không đổi)")
    print("validity:", "OK" if not problems else f"VẤN ĐỀ {problems}")
    print(a.round(3).to_string(index=False)); print(levels.round(3).to_string(index=False)); print(fit)
    print(b_steps.to_string(index=False))
    print(c[c.pair_id == "ALL"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
