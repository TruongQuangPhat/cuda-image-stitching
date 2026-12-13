"""Sinh hình PDF vector cho slide từ output/final/ (kết quả chốt của Group09_Final.ipynb).

Chạy từ gốc repo hoặc từ slides/:  python slides/make_figures.py
Hình được vẽ đúng kích thước đặt trên slide (cm, scale 1), nên cỡ chữ trong hình là cỡ chữ thật khi chiếu:
trục và legend 11–12 pt, nhãn giá trị 14 pt đậm. Không thanh sai số, tối đa 2 màu dữ liệu mỗi biểu đồ (tổng hợp: 3 đường).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import final_support as fs  # noqa: E402  (màu version, TARGET_STAGE, cách tính mean theo mức)

OUT = fs.OUT
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
LEVELS = ["small", "medium", "large"]
LABEL = fs.LABELS
CM = 1 / 2.54
EDGE = {"edgecolor": "#555555", "linewidth": 0.6}
HCMUS_BLUE = "#3333B3"
HCMUS_DARK = "#191970"
SHADES = {"small": "#B7D3EE", "medium": "#5A9BD5", "large": "#1F4E99"}  # 720p / 1080p / 4K

# Font: TeX Gyre Heros (cùng font slide) nếu tìm thấy, ngược lại DejaVu Sans.
for candidate in [*Path.home().glob(".TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre/texgyreheros-*.otf"),
                  *Path("/usr/share").glob("**/texgyreheros-*.otf")]:
    font_manager.fontManager.addfont(str(candidate))
FAMILY = "TeX Gyre Heros" if any(f.name == "TeX Gyre Heros" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": FAMILY, "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 11,
    "legend.fontsize": 12, "axes.linewidth": 0.7, "pdf.fonttype": 42, "axes.unicode_minus": False,
    "savefig.pad_inches": 0.02,
})
LOG = []


def note(text):
    LOG.append(text)


def timings(version):
    return fs.with_overhead(pd.read_csv(OUT / f"timings_v{version}.csv"))


DATA = {v: timings(v) for v in fs.VERSIONS}
MEAN = {v: DATA[v].groupby("resolution").mean(numeric_only=True).reindex(LEVELS) for v in fs.VERSIONS}
STD = {v: DATA[v].groupby("resolution").std(numeric_only=True).reindex(LEVELS) for v in fs.VERSIONS}
for v in fs.VERSIONS:
    counts = DATA[v].groupby("resolution").size().reindex(LEVELS)
    assert (counts == 30).all(), (v, counts)  # 3 cặp chuẩn × 10 lượt mỗi mức


def ratio(a, b):
    return a / b


def style(ax, ylabel=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.6)
    if ylabel:
        ax.set_ylabel(ylabel)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def figure(width_cm, height_cm, **kw):
    return plt.subplots(figsize=(width_cm * CM, height_cm * CM), constrained_layout=True, **kw)


def legend_above(ax, ncol, **kw):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False, borderaxespad=0.2,
              handlelength=1.2, columnspacing=1.0, handletextpad=0.4, **kw)


# ---- Kích thước ô chứa trên slide 16:9 (textwidth 15.1 cm, vùng nội dung ≈ 7.9 cm) ------------------------
SIDE = (8.75, 5.6)      # slide V0–V7: hình ≈ 58% bề rộng
WIDE_SPEEDUP = (9.2, 6.4)
VALUE = {"fontsize": 14, "fontweight": "bold", "color": HCMUS_DARK}
STAGE_NAME = {"p2_ms": "P2", "p3_ms": "P3", "p5_ms": "P5", "p6_ms": "P6", "alloc_path_ms": ""}


def style(ax, ylabel=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.15, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=4, width=0.8)
    if ylabel:
        ax.set_ylabel(ylabel)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def figure(size, **kw):
    return plt.subplots(figsize=(size[0] * CM, size[1] * CM), constrained_layout=True, **kw)


def legend_above(ax, ncol):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False, borderaxespad=0.1,
              handlelength=1.1, columnspacing=1.2, handletextpad=0.4)


def stage_figure(k):
    """Cột nhóm thời gian stage mục tiêu của V(k−1) và Vk ở 3 mức, nhãn ×tăng tốc trên mỗi cặp."""
    column = fs.TARGET_STAGE[k]
    before, after = MEAN[k - 1][column].to_numpy(), MEAN[k][column].to_numpy()
    fig, ax = figure(SIDE)
    x, w = np.arange(len(LEVELS)), 0.38
    ax.bar(x - w / 2, before, w, color=fs.VERSION_COLORS[k - 1], label=f"V{k - 1}", **EDGE)
    ax.bar(x + w / 2, after, w, color=fs.VERSION_COLORS[k], label=f"V{k}", **EDGE)
    speed = before / after
    for xi, top, s in zip(x, np.maximum(before, after), speed):
        ax.annotate(f"×{s:.1f}", (xi, top), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", **VALUE)
    ax.set_xticks(x, [LABEL[r] for r in LEVELS])
    ax.set_ylim(0, max(before.max(), after.max()) * 1.3)
    style(ax, f"{STAGE_NAME[column]} (ms)" if STAGE_NAME[column] else "Cấp phát + output (ms)")
    legend_above(ax, 2)
    save(fig, f"fig_v{k}.pdf")
    for r, s, b, a in zip(LEVELS, speed, before, after):
        note(f"fig_v{k}: {column} {LABEL[r]} V{k-1} {b:.2f} → V{k} {a:.2f} ms, ×{s:.1f}")


def fig_v0():
    m = MEAN[0]
    p2 = (m.p2_ms / m.e2e_ms * 100).to_numpy()
    fig, ax = figure(SIDE)
    x = np.arange(len(LEVELS))
    ax.bar(x, p2, 0.72, color=HCMUS_BLUE, label="P2", **EDGE)
    ax.bar(x, 100 - p2, 0.72, bottom=p2, color="#D5D8DD", label="Các stage khác", **EDGE)
    for xi, v in zip(x, p2):
        ax.text(xi, v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=14, fontweight="bold")
    ax.set_xticks(x, [LABEL[r] for r in LEVELS])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    style(ax, "% E2E")
    legend_above(ax, 2)
    save(fig, "fig_v0.pdf")
    for r, v in zip(LEVELS, p2):
        note(f"fig_v0: {LABEL[r]} E2E {m.loc[r, 'e2e_ms']:.2f} ms, P2 {m.loc[r, 'p2_ms']:.2f} ms = {v:.1f}%")


def fig_v1():
    speed = (MEAN[0].e2e_ms / MEAN[1].e2e_ms).to_numpy()
    fig, ax = figure(SIDE)
    x = np.arange(len(LEVELS))
    ax.bar(x, speed, 0.55, color=fs.VERSION_COLORS[1], **EDGE)
    for xi, s in zip(x, speed):
        ax.annotate(f"×{s:.1f}", (xi, s), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", **VALUE)
    ax.set_xticks(x, [LABEL[r] for r in LEVELS])
    ax.set_ylim(0, speed.max() * 1.25)
    style(ax, "Speedup so V0 (×)")
    save(fig, "fig_v1.pdf")
    for r, s in zip(LEVELS, speed):
        note(f"fig_v1: {LABEL[r]} V0 {MEAN[0].loc[r, 'e2e_ms']:.2f} ms, V1 {MEAN[1].loc[r, 'e2e_ms']:.2f} ms, ×{s:.1f}")


def fig_summary_speedup():
    """Speedup E2E tích luỹ so V0 (slide 13 và phụ lục A0)."""
    fig, ax = figure(WIDE_SPEEDUP)
    versions = list(fs.GPU_VERSIONS)
    top = 0
    for r in LEVELS:
        values = [MEAN[0].loc[r, "e2e_ms"] / MEAN[v].loc[r, "e2e_ms"] for v in versions]
        top = max(top, *values)
        ax.plot(versions, values, marker="o", markersize=5, color=SHADES[r], linewidth=1.8, label=LABEL[r],
                markeredgecolor="#333333", markeredgewidth=0.6)
        ax.annotate(f"×{values[-1]:.1f}", (versions[-1], values[-1]), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", **VALUE)
        note(f"fig_summary_speedup: {LABEL[r]} " + ", ".join(f"V{v} ×{s:.1f}" for v, s in zip(versions, values))
             + "; E2E " + ", ".join(f"V{v} {MEAN[v].loc[r, 'e2e_ms']:.2f}" for v in fs.VERSIONS))
    ax.set_xticks(versions, [f"V{v}" for v in versions])
    ax.set_xlim(0.7, 8.1)
    ax.set_ylim(0, top * 1.1)
    style(ax, "Speedup so V0 (×)")
    legend_above(ax, 3)
    save(fig, "fig_summary_speedup.pdf")


SCENES = {"school_standard": "Tòa F, HCMUS cơ sở 2", "building_standard": "VNG Campus",
          "river_standard": "Cầu Phú Mỹ", "night_challenging": "KTX ĐHQG khu B (challenge)"}


def input_image(pair, side, size=(1920, 1080)):
    """Ảnh đầu vào ở 1080p, cắt giữa 16:9 như prepare_dataset() của notebook."""
    pairs = pd.read_csv(ROOT / "dataset/pairs.csv", keep_default_na=False).set_index("pair_id")
    with Image.open(ROOT / "dataset" / pairs.loc[pair, side]) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def fig_dataset():
    # Lưới 2 × 2 cặp ảnh rộng ≈ 96% \textwidth (14.5 cm); nhãn cách ảnh 0.15 cm; khe giữa hai hàng 0.7 cm.
    width, gap, pair_gap, label_h, row_gap = 14.5, 0.08, 0.35, 0.55, 0.7
    image_w = (width - pair_gap - 2 * gap) / 4
    image_h = image_w * 9 / 16
    height = 2 * (image_h + label_h) + row_gap
    fig = plt.figure(figsize=(width * CM, height * CM))
    for n, pair in enumerate(SCENES):
        row, col = divmod(n, 2)
        x0 = col * (2 * image_w + gap + pair_gap)
        y0 = height - (row + 1) * (image_h + label_h) - row * row_gap
        for s, side in enumerate("ab"):
            thumb = input_image(pair, side).resize((800, 450), Image.Resampling.LANCZOS)
            ax = fig.add_axes([(x0 + s * (image_w + gap)) / width, (y0 + label_h) / height, image_w / width, image_h / height])
            ax.imshow(np.asarray(thumb))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color("#555555")
        fig.text((x0 + image_w + gap / 2) / width, (y0 + label_h - 0.15) / height, SCENES[pair], ha="center", va="top",
                 fontsize=11)
    fig.savefig(FIG / "fig_dataset.pdf", dpi=200)
    plt.close(fig)
    note(f"fig_dataset: {width}×{height:.2f} cm")


def fig_gallery():
    """Ba panorama V7 1080p: hai ở hàng trên, một lớn hơn ở giữa hàng dưới (lấp vùng nội dung); không chữ trong ảnh."""
    pairs = ["school_standard", "building_standard", "river_standard"]
    width, top_w, bottom_w, gap, aspect = 15.1, 7.45, 9.6, 0.2, 2.6
    top_h, bottom_h = top_w / aspect, bottom_w / aspect
    height = top_h + gap + bottom_h
    fig = plt.figure(figsize=(width * CM, height * CM))
    boxes = [(0, bottom_h + gap, top_w, top_h), (top_w + gap, bottom_h + gap, top_w, top_h),
             ((width - bottom_w) / 2, 0, bottom_w, bottom_h)]
    for (x0, y0, cell_w, cell_h), pair in zip(boxes, pairs):
        with Image.open(OUT / pair / "medium/v7/panorama.png") as image:
            pano = image.convert("RGB")
        w, h = pano.size
        note(f"fig_gallery: {pair} 1080p V7 panorama {w}×{h}")
        pano = pano.resize((1200, round(1200 * h / w)), Image.Resampling.LANCZOS)
        ax = fig.add_axes([x0 / width, y0 / height, cell_w / width, cell_h / height])
        ax.imshow(np.asarray(pano))
        ax.axis("off")
    fig.savefig(FIG / "fig_gallery.pdf", dpi=200)
    plt.close(fig)


KP_BLUE, MATCH_ORANGE, INLIER_PINK, LINK_GREEN = "#00BFFF", "#FF8C00", "#FF1493", "#16A34A"
MAX_LINKS = 40  # số cặp inlier được nối tối đa trên hình


def inlier_pairs(metrics, trace, width):
    """Cặp (A, B) của các match có sai số chiếu B→A ≤ ngưỡng RANSAC với H của metrics; cùng công thức fs.inlier_points."""
    if not trace or not trace.get("matches") or not any(metrics.get("H_B_to_A", [])):
        return np.zeros((0, 2)), np.zeros((0, 2))
    a = np.array([trace["a"][i][:2] for i, j, *_ in trace["matches"]], dtype=float)
    b = np.array([trace["b"][j][:2] for i, j, *_ in trace["matches"]], dtype=float)
    p = np.asarray(metrics["H_B_to_A"], dtype=float).reshape(3, 3) @ np.c_[b, np.ones(len(b))].T
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.linalg.norm((p[:2] / p[2]).T - a, axis=1)
    keep = error <= fs.threshold(width)
    assert len(a[keep]) == len(fs.inlier_points(metrics, trace, width))
    return a[keep], b[keep]


def link_sample(a, count=MAX_LINKS, seed=0):
    """Chỉ số các cặp inlier được nối: hết nếu ≤ count; ngược lại chia theo x của A thành count dải, mỗi dải chọn một
    cặp bằng RNG seed cố định, nên mẫu phân bố đều theo x và không đổi giữa các lần chạy."""
    order = np.argsort(a[:, 0], kind="stable")
    if len(order) <= count:
        return order
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(chunk) for chunk in np.array_split(order, count)])


def pair_panel(fig_w, img_w, gap, legend_h, pair, resolution, version=0, gain=1.0, kp_size=7, ring_size=26, x_size=34,
               legend_size=11):
    """Hai ảnh A | B cạnh nhau: keypoint (chấm xanh, mờ), keypoint có match (vòng cam), inlier (× hồng) và đường nối
    xanh lục giữa các cặp inlier (mẫu tối đa MAX_LINKS). Không nhãn trên ảnh; legend một dòng dưới hình."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch
    folder = OUT / pair / resolution / f"v{version}"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    trace = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
    width, height = fs.SIZES[resolution]
    in_a, in_b = inlier_pairs(metrics, trace, width)
    matched = {side: sorted({m[k] for m in trace["matches"]}) for k, side in enumerate("ab")}
    img_h = img_w * 9 / 16
    fig = plt.figure(figsize=(fig_w * CM, (img_h + legend_h) * CM))
    x0 = (fig_w - 2 * img_w - gap) / 2
    axes = {}
    for s, side in enumerate("ab"):
        ax = fig.add_axes([(x0 + s * (img_w + gap)) / fig_w, legend_h / (img_h + legend_h), img_w / fig_w, img_h / (img_h + legend_h)])
        image = np.asarray(input_image(pair, side, (width, height)), dtype=np.float32)
        ax.imshow(np.clip(image * gain, 0, 255).astype(np.uint8)[::2, ::2], extent=(0, width, height, 0))
        points = np.array([k[:2] for k in trace[side]], dtype=float).reshape(-1, 2)
        chosen = np.array([trace[side][i][:2] for i in matched[side]], dtype=float).reshape(-1, 2)
        inl = in_a if side == "a" else in_b
        ax.scatter(points[:, 0], points[:, 1], s=kp_size, color=KP_BLUE, alpha=0.5, linewidths=0)
        ax.scatter(chosen[:, 0], chosen[:, 1], s=ring_size, facecolors="none", edgecolors=MATCH_ORANGE, linewidths=0.9)
        ax.scatter(inl[:, 0], inl[:, 1], s=x_size, marker="x", color=INLIER_PINK, linewidths=1.1)
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.axis("off")
        axes[side] = ax
        note(f"pair_panel {pair} {LABEL[resolution]} V{version}: ảnh {side.upper()}: {len(points)} keypoint, {len(chosen)} có match")
    links = link_sample(in_a)
    for i in links:
        fig.add_artist(ConnectionPatch(xyA=tuple(in_a[i]), coordsA="data", axesA=axes["a"], xyB=tuple(in_b[i]),
                                       coordsB="data", axesB=axes["b"], color=LINK_GREEN, linewidth=0.7, alpha=0.85))
    note(f"pair_panel {pair} {LABEL[resolution]} V{version}: {len(trace['matches'])} match, {len(in_a)} inlier "
         f"(metrics: {metrics['inliers']}), nối {len(links)} cặp")
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=4, markerfacecolor=KP_BLUE, markeredgewidth=0, alpha=0.6),
               Line2D([], [], marker="o", linestyle="none", markersize=6, markerfacecolor="none", markeredgecolor=MATCH_ORANGE, markeredgewidth=1.0),
               Line2D([], [], marker="x", linestyle="none", markersize=6, color=INLIER_PINK, markeredgewidth=1.3),
               Line2D([], [], color=LINK_GREEN, linewidth=1.2)]
    legend = fig.legend(handles, ["keypoint", "có match", "inlier", "cặp inlier được nối"], loc="upper center",
                        bbox_to_anchor=(0.5, -0.02), borderaxespad=0.4, ncol=4, frameon=False, fontsize=legend_size,
                        handlelength=0.7, handletextpad=0.2, columnspacing=0.45)
    fig.canvas.draw()
    width_cm = legend.get_window_extent().width / fig.dpi * 2.54
    note(f"pair_panel {pair}: legend {legend_size} pt, rộng {width_cm:.2f} cm / hình {fig_w} cm")
    return fig, metrics


def fig_pipeline_pair():
    """Slide "Pipeline trên một cặp ảnh": school_standard 1080p, V0 (V1–V7 cho cùng keypoint, match và inlier)."""
    fig, metrics = pair_panel(9.25, 4.525, 0.2, 0.0, "school_standard", "medium", kp_size=3, ring_size=16, x_size=20)
    fig.savefig(FIG / "fig_pipeline_pair.pdf", dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    with Image.open(OUT / "school_standard/medium/v7/panorama.png") as image:
        pano = image.convert("RGB")
    w, h = pano.size
    assert (w, h) == (metrics["canvas_width"], metrics["canvas_height"]), (w, h)
    pano_h = 2.5  # thu panorama (giữ tỷ lệ) để cột hình vừa vùng nội dung; hình cặp ảnh giữ nguyên
    pano_w = pano_h * w / h
    fig = plt.figure(figsize=(pano_w * CM, pano_h * CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.asarray(pano.resize((1200, round(1200 * h / w)), Image.Resampling.LANCZOS)))
    ax.axis("off")
    fig.savefig(FIG / "fig_pipeline_pano.pdf", dpi=200)
    plt.close(fig)
    note(f"fig_pipeline_pano: school_standard 1080p V7 panorama {w}×{h}, {pano_w:.2f}×{pano_h} cm")


def fig_night():
    fig, metrics = pair_panel(14.2, 7.0, 0.2, 0.0, "night_challenging", "medium", gain=fs.DISPLAY_GAIN,
                              kp_size=11, ring_size=40, x_size=50, legend_size=13)
    fig.savefig(FIG / "fig_night.pdf", dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def write_tables():
    """Bảng metric cho slide "Pipeline trên một cặp ảnh" (sections/tables_generated.tex): cặp school_standard 1080p,
    V0, đọc từ output/final/.../metrics.json, không gõ tay."""
    lines = ["% Sinh tự động bởi slides/make_figures.py từ output/final/; không sửa tay.", ""]
    m = json.loads((OUT / "school_standard/medium/v0/metrics.json").read_text(encoding="utf-8"))
    rate = m["inliers"] / m["matches"] * 100
    lines += [r"\newcommand{\pairtable}{%", r"  \begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}Xr@{}}", r"    \toprule",
              r"    Metric & Giá trị\\", r"    \midrule",
              rf"    Keypoint A / B & {m['keypoints_a']} / {m['keypoints_b']}\\",
              rf"    Match (ratio + tương hỗ) & {m['matches']}\\",
              rf"    Inlier RANSAC & \num{{{m['inliers']}}}\\",
              rf"    Inlier / match & {rate:.1f}\%\\",
              rf"    Canvas & {m['canvas_width']}×{m['canvas_height']}\\",
              r"    \bottomrule", r"  \end{tabularx}}", ""]
    note(f"pairtable: school_standard 1080p V0: keypoints {m['keypoints_a']}/{m['keypoints_b']}, matches {m['matches']}, "
         f"inliers {m['inliers']} ({rate:.1f}%), canvas {m['canvas_width']}×{m['canvas_height']}")

    (HERE / "sections/tables_generated.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    for stale in ("fig_v0_breakdown.pdf", "fig_v1_speedup.pdf", "fig_summary_e2e.pdf", "fig_v7_breakdown.pdf"):
        (FIG / stale).unlink(missing_ok=True)  # hình của bản slide trước, không còn được tham chiếu
    fig_dataset()
    fig_v0()
    fig_v1()
    for k in range(2, 8):
        stage_figure(k)
    fig_summary_speedup()
    fig_gallery()
    fig_night()
    fig_pipeline_pair()
    write_tables()
    (FIG / "numbers.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print(f"Font: {FAMILY}")
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
