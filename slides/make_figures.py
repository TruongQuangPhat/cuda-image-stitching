"""Build slide figures, tables and number macros from the executed run in ../output/final.

Every number on the slides comes from here, so slides always match the notebook outputs.
Usage: python make_figures.py   (then: latexmk -xelatex main.tex)
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parent.parent / "output/final"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
RES = {"small": "720p", "medium": "1080p", "large": "4K"}
STAGES = [f"p{i}_ms" for i in range(1, 7)]
NAMES = ["1 Ảnh xám", "2 Tìm điểm góc", "3 Mô tả điểm", "4 Ghép cặp", "5 Tìm phép biến đổi", "6 Biến đổi + trộn"]
COLORS = ["#8ecae6", "#219ebc", "#023047", "#ffb703", "#fb8500", "#e4572e", "#bbbbbb"]
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})

data = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("timings_v*.csv"))], ignore_index=True)
versions = sorted(data.version.unique())
last = versions[-1]
per_config = data.groupby(["pair_id", "resolution", "version"]).mean(numeric_only=True)
e2e = per_config.e2e_ms.unstack("version").dropna()          # configs successful in every version
complete = e2e.index
agg = e2e.groupby(level="resolution").mean().reindex(RES)
stages = per_config.loc[per_config.index.droplevel("version").isin(complete)]
stage_mean = stages.groupby(level=["resolution", "version"]).mean()
macros = {}


def fmt(x, digits=1):
    return f"{x:,.{digits}f}".replace(",", "\\,")


# ---- speedup table (ms, xV0, xprev for each resolution)
rows = []
for v in versions:
    cells = [f"V{v}"]
    for r in RES:
        t = agg.loc[r, v]
        cells += [fmt(t), "--" if v == 0 else f"{agg.loc[r, 0] / t:.1f}",
                  "--" if v == 0 else f"{agg.loc[r, v - 1] / t:.2f}"]
    rows.append(" & ".join(cells) + r" \\")
header = " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in RES.values())
table = [r"\begin{tabular}{@{}l" + "rrr" * 3 + "@{}}", r"\toprule", "& " + header + r" \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
         "Ver. " + r" & ms & $\times$V0 & $\times$trước" * 3 + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
(FIG / "speedup_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

# ---- speedup chart (log scale)
fig, ax = plt.subplots(figsize=(10, 5))
width = 0.26
for i, (r, name) in enumerate(RES.items()):
    speed = [agg.loc[r, 0] / agg.loc[r, v] for v in versions[1:]]
    bars = ax.bar([v + (i - 1) * width for v in versions[1:]], speed, width, label=name, color=COLORS[i * 2 + 1])
    ax.bar_label(bars, fmt="%.0f", fontsize=9, padding=2)
ax.set_xticks(versions[1:], [f"V{v}" for v in versions[1:]])
ax.set_ylabel("Nhanh hơn V0 (lần)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(); fig.savefig(FIG / "speedup.pdf", bbox_inches="tight"); plt.close(fig)

# ---- V0 breakdown at 4K
v0 = stage_mean.loc[("large", 0), STAGES]
fig, ax = plt.subplots(figsize=(7, 4.2))
bars = ax.barh(NAMES[::-1], v0.values[::-1], color=COLORS[5::-1])
ax.bar_label(bars, labels=[f"{t:,.0f} ms ({100 * t / v0.sum():.0f}%)" for t in v0.values[::-1]], padding=3, fontsize=10)
ax.set_xlabel("ms (V0, ảnh 4K)"); ax.set_xlim(0, v0.max() * 1.45)
fig.tight_layout(); fig.savefig(FIG / "v0_breakdown.pdf", bbox_inches="tight"); plt.close(fig)

# ---- GPU stages at 4K, plus time outside kernels
gpu = stage_mean.loc["large"].loc[versions[1:]]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
left = pd.Series(0.0, index=gpu.index)
for stage, name, color in zip(STAGES, NAMES, COLORS):
    ax.barh([f"V{v}" for v in gpu.index], gpu[stage], left=left, color=color, label=name); left += gpu[stage]
outside = gpu.e2e_ms - left
ax.barh([f"V{v}" for v in gpu.index], outside, left=left, color=COLORS[6], label="Cấp phát, chép dữ liệu")
for i, v in enumerate(gpu.index):
    ax.text(gpu.e2e_ms[v] + 3, i, f"{gpu.e2e_ms[v]:.0f} ms", va="center", fontsize=10)
ax.invert_yaxis(); ax.set_xlabel("ms, ảnh 4K"); ax.set_xlim(0, gpu.e2e_ms.max() * 1.15)
ax.legend(frameon=False, fontsize=11, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
fig.tight_layout(); fig.savefig(FIG / "stages_4k.pdf", bbox_inches="tight"); plt.close(fig)


# ---- Nsight kernel totals per run, V3..V5
def kernels(version):
    text = (OUT / f"profiling/v{version}_stats.txt").read_text(encoding="utf-8")
    section = text.split("(cuda_gpu_kern_sum):")[1].split("Processing [")[0]
    rows = {}
    for line in section.splitlines():
        # newer nsys prints thousands separators (274,546,184)
        m = re.match(r"\s*([\d.]+)\s+([\d,]+)\s+([\d,]+)\s+.*?\s(\S.*)$", line)
        if m and not line.strip().startswith("Time"):
            name = m.group(4)
            key = "render (P6)" if "render" in name else ("harrisNms (P2)" if "harrisNms" in name else "kernel khác")
            rows[key] = rows.get(key, 0) + int(m.group(2).replace(",", "")) / 1e6
    return rows, sum(rows.values())


profile = json.loads((OUT / "profiling/commands.json").read_text(encoding="utf-8"))
runs = 6  # 1 warm-up + 5 timed runs per trace
nsys = {v: kernels(v) for v in (3, 4, 5)}
fig, ax = plt.subplots(figsize=(6, 4.4))
keys, colors = ["render (P6)", "harrisNms (P2)", "kernel khác"], ["#e4572e", "#219ebc", "#bbbbbb"]
SHOWN_KEY = {"render (P6)": "Biến đổi + trộn (bước 6)", "harrisNms (P2)": "Tìm điểm góc (bước 2)", "kernel khác": "Phần còn lại"}
bottom = [0.0] * 3
for key, color in zip(keys, colors):
    values = [nsys[v][0].get(key, 0) / runs for v in (3, 4, 5)]
    ax.bar(["V3", "V4", "V5"], values, bottom=bottom, color=color, label=SHOWN_KEY[key])
    bottom = [b + x for b, x in zip(bottom, values)]
ax.set_ylabel("ms tính toán GPU / lượt"); ax.legend(frameon=False, fontsize=11, ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(); fig.savefig(FIG / "nsys_v3_v4.pdf", bbox_inches="tight"); plt.close(fig)
macros["NsysRenderPct"] = f"{100 * nsys[3][0]['render (P6)'] / nsys[3][1]:.0f}"
macros["NsysHarrisPct"] = f"{100 * nsys[4][0]['harrisNms (P2)'] / nsys[4][1]:.0f}"
macros["NsysPair"] = profile["pair_id"].replace("_", r"\_") + ", " + RES[profile["resolution"]]


# ---- images
def save(src, name, width=1600):
    with Image.open(src) as im:
        im = im.convert("RGB"); im.thumbnail((width, width)); im.save(FIG / f"{name}.jpg", quality=88)


# Inputs come from dataset/ (same 16:9 fit as the notebook), so the Colab result ZIP is enough.
dataset = OUT.parent.parent / "dataset"
pairs = pd.read_csv(dataset / "pairs.csv").set_index("pair_id")
SHOWN = (("school_standard", "school"), ("building_standard", "building"), ("river_standard", "river"),
         ("facade_challenging", "facade"))
for pair, short in SHOWN:
    for side in ("a", "b"):
        with Image.open(dataset / pairs.loc[pair, side]) as im:
            ImageOps.fit(im.convert("RGB"), (1920, 1080), method=Image.Resampling.LANCZOS).save(FIG / f"tmp_{side}.png")
        save(FIG / f"tmp_{side}.png", f"input_{short}_{side}", 900); (FIG / f"tmp_{side}.png").unlink()
    a, b = Image.open(FIG / f"input_{short}_a.jpg"), Image.open(FIG / f"input_{short}_b.jpg")
    both = Image.new("RGB", (a.width * 2 + 20, a.height), "white"); both.paste(a, (0, 0)); both.paste(b, (a.width + 20, 0))
    both.save(FIG / f"input_{short}.jpg", quality=88)
for pair, short in SHOWN:
    folder = OUT / pair / "medium" / f"v{last}"
    name = short.capitalize() + "Inliers"
    if not (folder / "metrics.json").is_file():
        macros[name] = "--"; continue
    save(folder / "panorama.png", f"pano_{short}")
    m = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    macros[name] = f"{m['inliers']}/{m['matches']}"

# ---- numbers
checks = [c for v in versions[1:] for c in json.loads((OUT / f"checks_v{v}.json").read_text())]
correct = pd.read_csv(OUT / "correctness.csv")
macros["CorrectPass"] = str(sum(c["pass"] for c in checks) + int(correct["pass"].sum()))
macros["CorrectTotal"] = str(len(checks) + len(correct))
mae4 = [c["image_mae"] for c in checks if c["version"] == 4] + list(correct[correct.version == 4].image_mae)
macros["MaxMaeVfour"] = f"{max(mae4):.3f}"
env = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
macros["GPU"] = env["gpu"].split(",")[0].replace("NVIDIA ", "")
macros["VzeroFourK"] = fmt(agg.loc["large", 0], 0)
macros["VzeroPtwoPct"] = f"{100 * v0.p2_ms / v0.sum():.0f}"
macros["VzeroPsixPct"] = f"{100 * v0.p6_ms / v0.sum():.0f}"
macros["VoneSpeedupFourK"] = f"{agg.loc['large', 0] / agg.loc['large', 1]:.1f}"
macros["BestSpeedupFourK"] = f"{agg.loc['large', 0] / agg.loc['large', last]:.0f}"
v5 = stage_mean.loc[("large", last)]
macros["KernelPctVfive"] = f"{100 * v5[STAGES].sum() / v5.e2e_ms:.0f}"
target = {2: "p2_ms", 3: "p5_ms", 4: "p6_ms", 5: "p2_ms"}
for v, word in ((2, "Two"), (3, "Three"), (4, "Four"), (5, "Five")):
    before, after = stage_mean.loc[("large", v - 1)], stage_mean.loc[("large", v)]
    macros[f"Opt{word}Before"] = fmt(before[target[v]])
    macros[f"Opt{word}After"] = fmt(after[target[v]])
    macros[f"Opt{word}Prev"] = f"{agg.loc['large', v - 1] / agg.loc['large', v]:.2f}"
    macros[f"Opt{word}Frac"] = f"{100 * before[target[v]] / before.e2e_ms:.1f}"
facade = {r: json.loads((OUT / "facade_challenging" / r / f"v{last}" / "metrics.json").read_text(encoding="utf-8"))
          for r in RES if (OUT / "facade_challenging" / r / f"v{last}" / "metrics.json").is_file()}
macros["FacadeByRes"] = ", ".join(f"{RES[r]}: {m['inliers']}/{m['matches']}" for r, m in facade.items()) or "--"
(FIG / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
print("\n".join(f"{k} = {v}" for k, v in macros.items()))
