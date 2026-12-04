# Slide thuyết trình (Beamer, XeLaTeX)

```text
slides/
├── main.tex               # preamble, trang tiêu đề, thứ tự section
├── beamerthemeHCMUS.sty   # theme tự viết (xcolor/tikz), phỏng theo khung Madrid của template giảng viên
├── theme_demo.tex         # trang thử theme (không thuộc main.tex)
├── sections/              # 01_problem (slide 2–4), 02_baseline (V0–V1), 03_versions (V2–V7), 04_results (tổng hợp, pipeline trên một cặp ảnh, kết quả ghép, failure), 05_conclusion (kết luận, cảm ơn), tables_generated.tex (bảng metric slide 14, sinh bởi make_figures.py)
├── make_figures.py        # sinh figures/*.pdf từ ../output/final (kết quả chốt của Group09_Final.ipynb)
├── figures/               # hình PDF vector; numbers.txt ghi số dùng trong hình (không commit)
└── script.md              # kịch bản nói theo slide, người trình bày và thời lượng
```

Build (TeX Live/TinyTeX/MiKTeX với XeLaTeX, `beamer`, `mathastext`, `tex-gyre`, `listings`; font code DejaVu Sans Mono):

```bash
python slides/make_figures.py         # cần output/final/ (giải nén Group09_Final.zip) và dataset/raw/
cd slides && latexmk -xelatex main.tex && mv main.pdf Group09_Slides.pdf
```

18 slide, footline ghi số trang hiện tại. Hình được sinh đúng kích thước ô trên slide 16:9, 12pt (scale 1; chữ trục và legend 11–12 pt, nhãn giá trị 14 pt). Đổi sang 4:3 cần sửa `aspectratio` trong `main.tex` và các kích thước cm trong `make_figures.py`.
