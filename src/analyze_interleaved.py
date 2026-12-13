#!/usr/bin/env python3
"""Phân tích đo xen kẽ V6/V7 ở 720p, 1080p, 4K (results_interleaved.zip) cho Mục 6 của docs/analysis/p2_p4_offset.md.

    python3 src/analyze_interleaved.py --write-reference      # một lần, trước khi đo: output của bản nộp làm tham chiếu
    python3 src/analyze_interleaved.py                        # zip mặc định: results_interleaved.zip ở gốc repo

Không sửa zip: giải nén vào thư mục tạm, kiểm SHA-256 trước và sau. Ghi docs/analysis/interleaved/: CSV gốc từ Colab
(colab_*), bảng tóm tắt, log nvidia-smi đã lọc, validity.json và hai hình.
"""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import offset_experiment as oe
from analyze_step5 import INK, INK2, extract, sha, style

OUT = ROOT / "docs/analysis/interleaved"
FINAL = ROOT / "output/final"
LABEL = {"small": "720p", "medium": "1080p", "large": "4K"}
NAME = {"p2_ms": "P2", "p3_ms": "P3", "p4_ms": "P4", "p5_ms": "P5", "p6_ms": "P6", "e2e_ms": "E2E"}
VCOLOR = {6: "#257de0", 7: "#f47230"}           # như các hình V6/V7 khác của báo cáo (dataviz slot 1, 2)
VMARK = {6: "o", 7: "s"}
WFILL = {1: "#d9d9d9", 120: "#7a7a7a"}          # warm-up là thứ bậc: xám nhạt -> xám đậm, không trùng màu V6/V7


def write_reference():
    ref = {}
    for pair in oe.PAIRS:
        for res in oe.RESOLUTIONS:
            for v in (6, 7):
                d = FINAL / pair / res / f"v{v}"
                ref[f"{pair}/{res}/v{v}"] = oe.output_key(json.loads((d / "metrics.json").read_text()), json.loads((d / "measurement.json").read_text()))
    oe.REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    oe.REFERENCE.write_text(json.dumps(ref, indent=1), encoding="utf-8")
    print(f"{len(ref)} output tham chiếu -> {oe.REFERENCE.relative_to(ROOT)}")


def validity(base, folder, summary, runs, outputs, gpu):
    q = base / "output/offset_experiment/nvidia_smi_q.txt"
    q = q.read_text() if q.is_file() else ""
    grab = lambda key: (re.search(rf"{key}\s*:\s*(.+)", q) or [None, None])[1]
    plan = oe.schedule(summary["rounds"], summary["resolutions"], oe.PAIRS, summary["warmups"], summary.get("rounds_large"))
    keys = ["round", "resolution", "pair_id", "warmups", "version"]
    order = list(runs.groupby(keys).t0.first().sort_values().index)
    checked, v6_equals_v7 = oe.check_outputs(outputs.assign(H_B_to_A=outputs.H_B_to_A.map(json.loads)), json.loads(oe.REFERENCE.read_text()))
    dt = np.diff(gpu.t.to_numpy()) * 1000
    low = oe.low_clock(runs)
    commit = base / "commit.txt"
    return dict(
        gpu=grab("Product Name"), driver=grab("Driver Version"), cuda=grab("CUDA Version"),
        commit=commit.read_text().strip() if commit.is_file() else None, minutes_last_session=summary["minutes"],
        restarts=summary.get("restarts", 0), sessions=summary.get("sessions", []),
        processes=len(order), expected_processes=len(plan), missing=sorted(map(list, set(plan) - set(order))),
        order_matches_design=order == plan, runs_per_process=sorted(runs.groupby(keys).size().unique().tolist()),
        outputs_match_reference=int(checked.matches_reference.fillna(False).sum()), outputs_checked=len(checked), v6_equals_v7=v6_equals_v7,
        gpu_samples=len(gpu), period_ms=dict(median=float(np.median(dt)), p95=float(np.percentile(dt, 95)), max=float(dt.max())),
        gaps_over_250ms=int((dt > 250).sum()), runs_without_clock=int(runs.clocks_sm.isna().sum()),
        reasons=gpu.get("clocks_event_reasons_active", pd.Series(dtype=str)).astype(str).str.strip().value_counts().to_dict(),
        pstates=gpu.pstate.astype(str).str.strip().value_counts().to_dict(),
        temperature_c=[float(gpu.temperature_gpu.min()), float(gpu.temperature_gpu.max())], power_w_max=float(gpu.power_draw.max()),
        low_clock_share_top_warmup={r.resolution: float(r.share_low) for r in low[low.warmups == max(summary["warmups"])].itertuples()})


def fig_diff_box(diff, path):
    metrics = oe.METRICS
    res = [r for r in oe.RESOLUTIONS if r in set(diff.resolution)]
    warm = sorted(diff.warmups.unique())
    fill = {w: WFILL.get(w, "#a6a6a6") for w in warm}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, m in zip(axes.flat, metrics):
        pos, data, colors = [], [], []
        for i, r in enumerate(res):
            for j, w in enumerate(warm):
                pos.append(i * (len(warm) + 1) + j)
                data.append(diff.loc[(diff.resolution == r) & (diff.warmups == w), m].dropna())
                colors.append(fill[w])
        b = ax.boxplot(data, positions=pos, widths=0.75, patch_artist=True, medianprops=dict(color=INK, linewidth=1.4),
                       flierprops=dict(marker=".", markersize=3, markeredgecolor=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        for patch, c in zip(b["boxes"], colors):
            patch.set(facecolor=c, edgecolor=INK2)
        ax.axhline(0, color=INK2, linewidth=0.8, linestyle=":")
        ax.set_xticks([i * (len(warm) + 1) + (len(warm) - 1) / 2 for i in range(len(res))], [LABEL[r] for r in res])
        style(ax, NAME[m], "V7 − V6 (ms)" if m in ("p2_ms", "p5_ms") else None)
    axes.flat[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=fill[w], edgecolor=INK2, label=f"warm-up {w}") for w in warm],
                        fontsize=7, frameon=False, loc="best")
    fig.suptitle("Hiệu V7 − V6 trên median từng tiến trình, ghép theo (mức, warm-up, cặp, vòng)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_e2e(per, path):
    """per: median từng tiến trình (dòng = tiến trình)."""
    res = [r for r in oe.RESOLUTIONS if r in set(per.resolution)]
    warm = sorted(per.warmups.unique())
    fig, axes = plt.subplots(1, len(warm), figsize=(4.6 * len(warm), 3.8), sharey=True, squeeze=False)
    for ax, w in zip(axes[0], warm):
        for v, off in ((6, -0.12), (7, 0.12)):
            g = per[(per.warmups == w) & (per.version == v)].groupby("resolution").e2e_ms
            med = g.median().reindex(res)
            q1, q3 = g.quantile(0.25).reindex(res), g.quantile(0.75).reindex(res)
            x = np.arange(len(res)) + off
            ax.errorbar(x, med, yerr=[med - q1, q3 - med], fmt=VMARK[v], color=VCOLOR[v], markersize=7, capsize=3, linewidth=1.2,
                        markeredgecolor="white", label=f"V{v}")
            for xi, y in zip(x, med):
                ax.annotate(f"{y:.2f}", (xi, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(res)), [LABEL[r] for r in res])
        ax.set_xlim(-0.5, len(res) - 0.5)
        style(ax, f"warm-up {w}", "E2E (ms)" if w == warm[0] else None)
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("E2E median của V6 và V7 theo mức (thanh: IQR qua median từng tiến trình)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, default=ROOT / "results_interleaved.zip")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--write-reference", action="store_true", help="ghi output của bản nộp (output/final) làm tham chiếu rồi dừng")
    args = ap.parse_args()
    if args.write_reference:
        return write_reference()
    before = sha(args.zip)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        extract(args.zip, base)
        folder = next(p for p in (base / "output/offset_experiment").iterdir() if p.is_dir())
        summary = json.loads((folder / "summary.json").read_text())
        runs = pd.read_csv(folder / "runs.csv")
        outputs = pd.read_csv(folder / "outputs.csv")
        gpu = oe.read_gpu(folder / "gpu_samples.csv", summary["gpu_utc_offset_s"])
        v = validity(base, folder, summary, runs, outputs, gpu)
        for name in ("paired_diff.csv", "version_medians.csv", "low_clock.csv", "corr_clock_p4.csv", "run_order.csv", "summary.json"):
            (out / f"colab_{name}").write_bytes((folder / name).read_bytes())
    per = runs.groupby(["round", "resolution", "pair_id", "warmups", "version"])[oe.METRICS].median().reset_index()
    wide = per.set_index(["round", "resolution", "pair_id", "warmups", "version"]).unstack("version")
    diff = pd.DataFrame({m: wide[(m, 7)] - wide[(m, 6)] for m in oe.METRICS}).reset_index()
    tables = dict(table_paired_diff=oe.paired_diff(runs), table_version_medians=oe.version_medians(runs), table_low_clock=oe.low_clock(runs),
                  table_process_medians=per, table_rounds=diff)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    t0 = runs.t0.min()
    log = gpu.drop(columns=["timestamp", "t"]).assign(t_s=(gpu.t - t0).round(3))
    log.to_csv(out / "gpu_samples_filtered.csv", index=False)
    fig_diff_box(diff, out / "fig_interleaved_diff_box.png")
    fig_e2e(per, out / "fig_interleaved_e2e.png")
    after = sha(args.zip)
    if before != after:
        raise RuntimeError("SHA-256 của zip đổi trong lúc chạy")
    v["zip"] = dict(path=args.zip.name, sha256=before, sha256_after=after, bytes=args.zip.stat().st_size)
    (out / "validity.json").write_text(json.dumps(v, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    problems = [k for k, ok in (("missing", not v["missing"]), ("order", v["order_matches_design"]), ("runs", v["runs_per_process"] == [summary["runs_per_process"]]),
                                ("reference", v["outputs_match_reference"] == v["outputs_checked"] == v["processes"]), ("v6_v7", v["v6_equals_v7"]))
                if not ok]
    print("zip sha256", before, "(không đổi)")
    print("validity:", "OK" if not problems else f"VẤN ĐỀ {problems}", "| xung thấp ở warm-up cao nhất:", v["low_clock_share_top_warmup"])
    p = tables["table_paired_diff"]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(p[p.pair_id == "ALL"][["resolution", "warmups", "metric", "median", "ci95_lo", "ci95_hi", "iqr", "v6_median", "v7_median"]].round(3).to_string(index=False))
        print(tables["table_low_clock"].round(3).to_string(index=False))
    return problems


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
