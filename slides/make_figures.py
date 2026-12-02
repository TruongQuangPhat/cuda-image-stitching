"""Build slide figures, tables and number macros from the executed notebook ../Group09_Final.ipynb.

The notebook is committed with its outputs, so every number and image on the slides is read from the
same output cells the report shows (tables and embedded PNGs), not from a separate output/ folder.
Usage: python make_figures.py   (then: latexmk -xelatex main.tex)
"""
import base64
import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT.parent / "Group09_Final.ipynb"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
RES = {"small": "720p", "medium": "1080p", "large": "4K"}
STAGES = [f"p{i}_ms" for i in range(1, 7)]
NAMES = ["1 Ảnh xám", "2 Tìm điểm góc", "3 Mô tả điểm", "4 Ghép cặp", "5 Tìm phép biến đổi", "6 Biến đổi + trộn"]
COLORS = ["#8ecae6", "#219ebc", "#023047", "#ffb703", "#fb8500", "#e4572e", "#bbbbbb"]
VERSIONS = range(8)
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})


class Table(HTMLParser):
    """Rows of every <tr> in a pandas/Colab HTML table, cell text stripped."""
    def __init__(self, html):
        super().__init__(); self.rows, self.row, self.cell = [], None, None; self.feed(html)
    def handle_starttag(self, tag, attrs):
        if tag == "tr": self.row = []
        elif tag in ("td", "th"): self.cell = ""
    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.row is not None: self.row.append(self.cell.strip()); self.cell = None
        elif tag == "tr" and self.row is not None: self.rows.append(self.row); self.row = None
    def handle_data(self, data):
        if self.cell is not None: self.cell += data


cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def cell(title):
    found = [c for c in cells if "".join(c["source"]).lstrip().startswith("# @title " + title)]
    if len(found) != 1:
        raise SystemExit(f"notebook cell '{title}' found {len(found)} times; re-run the notebook first")
    return found[0]


def html(c):
    return ["".join(o["data"]["text/html"]) for o in c.get("outputs", []) if "text/html" in o.get("data", {})]


def tables(c):
    return [Table(h).rows for h in html(c) if "<table" in h]


def num(text):
    return float(text.replace(",", ""))


def by_first_column(rows):
    """Header row + data rows keyed by their first cell (resolution, Mức, kernel name, ...)."""
    header = rows[0]
    return {r[0]: dict(zip(header, r)) for r in rows[1:] if r and r[0] and len(r) == len(header)}


# ---- per-version stage means (first table of each measurement cell): stage[v][res][column]
MEASURE = {0: "Đo V0", 1: "Đo, kiểm chứng với V0 và profile V1"}
MEASURE.update({v: f"(d) Đo, kiểm chứng và profile V{v}" for v in range(2, 8)})
stage = {}
for v, title in MEASURE.items():
    rows = tables(cell(title))[0]
    header = rows[0]
    stage[v] = {r[0]: {h: r[i] for i, h in enumerate(header) if h} for r in rows[2:]}
gpu_name = [r for r in tables(cell(MEASURE[0]))[0][2:]][0][1]


def t(v, res, column="e2e_ms"):
    return num(stage[v][res][column])


# ---- correctness: one comparison table per GPU version + synthetic cases
compare_rows = []
for v in range(1, 8):
    rows = tables(cell(MEASURE[v]))[1]
    header = rows[0]
    compare_rows += [dict(zip(header, r)) for r in rows[1:]]
synthetic = tables(cell("Kiểm tra hình học và CPU–GPU"))[0]
synthetic_pass = [r[synthetic[0].index("pass")] for r in synthetic[1:]]
macros = {
    "GPU": gpu_name.replace("NVIDIA ", ""),
    "CorrectReal": str(len(compare_rows)),
    "CorrectRealPass": str(sum(r["Pass"] == "True" for r in compare_rows)),
    "CorrectSynthetic": str(len(synthetic_pass)),
    "CorrectSyntheticPass": str(sum(p == "True" for p in synthetic_pass)),
    "MaxMae": f"{max(num(r['MAE']) for r in compare_rows):.4f}",
}


def fmt(x, digits=1):
    return f"{x:,.{digits}f}".replace(",", "\\,")


# ---- speedup table: ms, xV0, xprevious for each resolution
rows = []
for v in VERSIONS:
    out = [f"V{v}"]
    for r in RES:
        out += [fmt(t(v, r)), "--" if v == 0 else f"{t(0, r) / t(v, r):.1f}",
                "--" if v == 0 else f"{t(v - 1, r) / t(v, r):.2f}"]
    rows.append(" & ".join(out) + r" \\")
header = " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in RES.values())
table = [r"\begin{tabular}{@{}l" + "rrr" * 3 + "@{}}", r"\toprule", "& " + header + r" \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
         "Ver. " + r" & ms & $\times$V0 & $\times$trước" * 3 + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
(FIG / "speedup_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

# ---- speedup chart
fig, ax = plt.subplots(figsize=(10, 5))
width = 0.26
for i, (r, name) in enumerate(RES.items()):
    speed = [t(0, r) / t(v, r) for v in VERSIONS if v]
    bars = ax.bar([v + (i - 1) * width for v in VERSIONS if v], speed, width, label=name, color=COLORS[i * 2 + 1])
    ax.bar_label(bars, fmt="%.0f", fontsize=9, padding=2)
ax.set_xticks(list(VERSIONS)[1:], [f"V{v}" for v in VERSIONS if v])
ax.set_ylabel("Nhanh hơn V0 (lần)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(); fig.savefig(FIG / "speedup.pdf", bbox_inches="tight"); plt.close(fig)

# ---- V0 breakdown at 4K
v0 = [t(0, "large", s) for s in STAGES]
fig, ax = plt.subplots(figsize=(7, 4.2))
bars = ax.barh(NAMES[::-1], v0[::-1], color=COLORS[5::-1])
ax.bar_label(bars, labels=[f"{x:,.0f} ms ({100 * x / sum(v0):.0f}%)" for x in v0[::-1]], padding=3, fontsize=10)
ax.set_xlabel("ms (V0, ảnh 4K)"); ax.set_xlim(0, max(v0) * 1.45)
fig.tight_layout(); fig.savefig(FIG / "v0_breakdown.pdf", bbox_inches="tight"); plt.close(fig)


# ---- GPU stages per version, plus time outside kernels (transfers, allocation, host output)
def stages_chart(res, name):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = [f"V{v}" for v in VERSIONS if v]
    left = [0.0] * len(labels)
    for s, stage_name, color in zip(STAGES, NAMES, COLORS):
        values = [t(v, res, s) for v in VERSIONS if v]
        ax.barh(labels, values, left=left, color=color, label=stage_name)
        left = [a + b for a, b in zip(left, values)]
    e2e = [t(v, res) for v in VERSIONS if v]
    ax.barh(labels, [e - l for e, l in zip(e2e, left)], left=left, color=COLORS[6], label="Chép dữ liệu, cấp phát")
    for i, e in enumerate(e2e):
        ax.text(e + max(e2e) * 0.015, i, f"{e:.1f} ms", va="center", fontsize=10)
    ax.invert_yaxis(); ax.set_xlabel(f"ms, ảnh {RES[res]}"); ax.set_xlim(0, max(e2e) * 1.18)
    ax.legend(frameon=False, fontsize=11, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout(); fig.savefig(FIG / name, bbox_inches="tight"); plt.close(fig)


stages_chart("large", "stages_4k.pdf")
stages_chart("small", "stages_720p.pdf")

# ---- each optimisation: its (e) table gives target stage before/after, share and E2E speedup per level
LEVEL = {"720p": "small", "1080p": "medium", "4K": "large"}
WORD = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}
SHOW = {2: "4K", 3: "4K", 4: "4K", 5: "4K", 6: "720p", 7: "720p"}  # level where each target matters most
impact = {}
for c in cells:
    for rows in tables(c):
        h = rows[0]
        if len(h) > 3 and "Speedup stage" in h:
            v = int(h[2].rsplit("V", 1)[1])
            impact[v] = by_first_column([h] + rows[2:])
for v, word in WORD.items():
    row = list(impact[v][SHOW[v]].values())  # Mức, before, after, stage x, share %, Amdahl max, Amdahl, E2E prev, E2E, x prev, x V0
    macros[f"Opt{word}Before"] = fmt(num(row[1]), 2 if num(row[1]) < 10 else 1)
    macros[f"Opt{word}After"] = fmt(num(row[2]), 2 if num(row[2]) < 10 else 1)
    macros[f"Opt{word}Stage"] = f"{num(row[3]):.1f}"
    macros[f"Opt{word}Share"] = f"{num(row[4]):.0f}"
    macros[f"Opt{word}Prev"] = f"{num(row[9]):.2f}"
    macros[f"Opt{word}Res"] = SHOW[v]

# ---- Nsight: top kernel (share of kernel time) per GPU version, 4K and (V5+) 720p
for v in range(1, 8):
    nsys = tables(cell(MEASURE[v]))[2:]
    for rows, level in zip(nsys, ("FourK", "Small")):
        name, rank, pct = rows[1][:3]
        word = "One" if v == 1 else WORD[v]
        macros[f"Top{word}{level}"] = name.split(" (")[0].replace("_", r"\_")
        macros[f"Top{word}{level}Pct"] = f"{num(pct):.0f}"

# ---- V5 warm vs cold, V0 / best version headline numbers
cold = by_first_column([r for r in tables(cell("(e) Workspace bền: lượt đo, warm-up và phần tiết kiệm"))[0] if r[0] != "Mức"])
macros["VfiveWarm"] = fmt(num(cold["4K"]["E2E warm V5"]), 2)
macros["VfiveCold"] = fmt(num(cold["4K"]["E2E cold V5"]), 2)
macros["VzeroFourK"] = fmt(t(0, "large"), 0)
macros["VzeroPtwoPct"] = f"{100 * t(0, 'large', 'p2_ms') / t(0, 'large'):.0f}"
macros["VzeroPsixPct"] = f"{100 * t(0, 'large', 'p6_ms') / t(0, 'large'):.0f}"
for r, word in (("small", "Small"), ("medium", "Medium"), ("large", "FourK")):
    macros[f"VoneSpeedup{word}"] = f"{t(0, r) / t(1, r):.1f}"
    macros[f"Best{word}"] = fmt(t(7, r), 2)
    macros[f"BestSpeedup{word}"] = f"{t(0, r) / t(7, r):.0f}"
best4k, best720 = stage[7]["large"], stage[7]["small"]
macros["TransferPctFourK"] = f"{100 * (num(best4k['h2d_ms']) + num(best4k['d2h_ms'])) / num(best4k['e2e_ms']):.0f}"
macros["HtoDFourK"] = fmt(num(best4k["h2d_ms"]), 1)
macros["PtwoFourK"] = fmt(num(best4k["p2_ms"]), 1)
macros["KernelPctSmall"] = f"{100 * sum(num(best720[s]) for s in STAGES) / num(best720['e2e_ms']):.0f}"

# ---- night failure and inlier coverage
pairs, coverage = tables(cell("So sánh bốn cặp và phân tán inlier"))[:2]
head = pairs[0]
night = [dict(zip(head, r)) for r in pairs[1:] if "night" in r[1]]
good = [dict(zip(head, r)) for r in pairs[1:] if r[head.index("Kết quả")] == "thành công"]
kp = [int(num(r[k])) for r in night for k in ("Keypoints A", "Keypoints B")]
macros["NightKeypoints"] = f"{min(kp)}--{max(kp)}"
macros["NightMatches"] = f"{min(int(num(r['Matches'])) for r in night)}--{max(int(num(r['Matches'])) for r in night)}"
cov_head = coverage[0]
cov = {(r[1], r[2]): num(r[cov_head.index("BBox inlier (% ảnh A)")]) for r in coverage[1:]}
night_cov = [x for (p, _), x in cov.items() if "night" in p]
good_cov = [x for (p, _), x in cov.items() if "night" not in p]
macros["NightCoverage"] = f"{min(night_cov):.1f}--{max(night_cov):.1f}"
macros["GoodCoverage"] = f"{min(good_cov):.1f}--{max(good_cov):.1f}"
for r in good:
    if r["Mức"] == "1080p":
        macros[r["Cặp"].split("_")[0].capitalize() + "Inliers"] = f"{r['Inliers']}/{r['Matches']}"


# ---- images embedded in the gallery cell (1080p inputs, V0 and final panoramas) and the night keypoints figure
def save(image, name, width=1600):
    image = image.convert("RGB"); image.thumbnail((width, width)); image.save(FIG / f"{name}.jpg", quality=88)


def decode(data):
    return Image.open(io.BytesIO(base64.b64decode(data)))


for block in html(cell("Các cặp ảnh và panorama")):
    title = re.search(r"<b>(\w+?)_\w+ — ", block)
    if not title:
        continue
    short = title.group(1)
    figures = dict(re.findall(r'<img alt="([^"]+)"[^>]*src="data:image/png;base64,([^"]+)"', block))
    a, b = decode(figures["Ảnh A"]), decode(figures["Ảnh B"])
    save(a, f"input_{short}_a", 900); save(b, f"input_{short}_b", 900)
    a, b = Image.open(FIG / f"input_{short}_a.jpg"), Image.open(FIG / f"input_{short}_b.jpg")
    both = Image.new("RGB", (a.width + b.width + 20, max(a.height, b.height)), "white")
    both.paste(a, (0, 0)); both.paste(b, (a.width + 20, 0)); both.save(FIG / f"input_{short}.jpg", quality=88)
    if "V7" in figures:
        save(decode(figures["V7"]), f"pano_{short}")
pngs = [o["data"]["image/png"] for o in cell("Ảnh đầu vào của cặp ban đêm và keypoints V0")["outputs"]
        if "image/png" in o.get("data", {})]
save(decode(pngs[0]), "night_keypoints", 1800)

(FIG / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
print("\n".join(f"{k} = {v}" for k, v in macros.items()))
