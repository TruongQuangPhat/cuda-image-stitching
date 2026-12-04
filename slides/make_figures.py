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
    for r in LEVELS:
        values = [MEAN[0].loc[r, "e2e_ms"] / MEAN[v].loc[r, "e2e_ms"] for v in versions]
        ax.plot(versions, values, marker="o", markersize=5, color=SHADES[r], linewidth=1.8, label=LABEL[r],
                markeredgecolor="#333333", markeredgewidth=0.6)
        ax.annotate(f"×{values[-1]:.1f}", (versions[-1], values[-1]), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", **VALUE)
        note(f"fig_summary_speedup: {LABEL[r]} " + ", ".join(f"V{v} ×{s:.1f}" for v, s in zip(versions, values))
             + "; E2E " + ", ".join(f"V{v} {MEAN[v].loc[r, 'e2e_ms']:.2f}" for v in fs.VERSIONS))
    ax.set_xticks(versions, [f"V{v}" for v in versions])
    ax.set_xlim(0.7, 8.1)
    ax.set_ylim(0, 245)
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


def fig_night():
    pair, resolution = "night_challenging", "medium"
    folder = OUT / pair / resolution / "v0"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    trace = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
    width, height = fs.SIZES[resolution]
    inliers = fs.inlier_points(metrics, trace, width)
    matched = {side: sorted({m[k] for m in trace["matches"]}) for k, side in enumerate("ab")}
    fig_w, img_w, gap, legend_h = 14.2, 7.0, 0.2, 0.7
    img_h = img_w * 9 / 16
    fig = plt.figure(figsize=(fig_w * CM, (img_h + legend_h) * CM))
    handles = []
    for s, side in enumerate("ab"):
        ax = fig.add_axes([s * (img_w + gap) / fig_w, legend_h / (img_h + legend_h), img_w / fig_w, img_h / (img_h + legend_h)])
        image = np.asarray(input_image(pair, side, (width, height)), dtype=np.float32)
        ax.imshow(np.clip(image * fs.DISPLAY_GAIN, 0, 255).astype(np.uint8)[::2, ::2], extent=(0, width, height, 0))
        points = np.array([k[:2] for k in trace[side]], dtype=float).reshape(-1, 2)
        chosen = np.array([trace[side][i][:2] for i in matched[side]], dtype=float).reshape(-1, 2)
        h1 = ax.scatter(points[:, 0], points[:, 1], s=11, facecolors="none", edgecolors="#00BFFF", linewidths=0.8)
        h2 = ax.scatter(chosen[:, 0], chosen[:, 1], s=40, facecolors="none", edgecolors="#FF8C00", linewidths=1.3)
        if side == "a":
            h3 = ax.scatter(inliers[:, 0], inliers[:, 1], s=50, marker="x", color="#FF1493", linewidths=1.6)
            handles = [h1, h2, h3]
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.axis("off")
        note(f"fig_night: ảnh {side.upper()} 1080p: {len(points)} keypoint, {len(chosen)} có match")
    note(f"fig_night: inlier của H bị từ chối trên A: {len(inliers)}")
    fig.legend(handles, ["keypoint", "có match", "inlier"], loc="lower center", ncol=3, frameon=False,
               fontsize=12, handletextpad=0.2, columnspacing=1.2, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(FIG / "fig_night.pdf", dpi=200)
    plt.close(fig)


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
    (FIG / "numbers.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print(f"Font: {FAMILY}")
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
