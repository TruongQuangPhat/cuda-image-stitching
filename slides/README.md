# Slide thuyết trình (Beamer, XeLaTeX)

```text
slides/
├── main.tex          # preamble, theme metropolis, font TeX Gyre Heros (hỗ trợ tiếng Việt)
├── sections/         # 01_problem, 02_versions, 03_results, 04_conclusion
├── make_figures.py   # sinh figures/ từ ../output/final (số đo thật của lần chạy notebook)
└── figures/          # hình, bảng speedup, numbers.tex (được sinh, không sửa tay)
```

Build (MiKTeX hoặc TeX Live, cần `metropolis`, `tex-gyre`):

```bash
python make_figures.py
latexmk -xelatex main.tex   # hoặc: xelatex main.tex (chạy 2 lần) nếu máy không có Perl
```

Mọi con số trên slide là macro trong `figures/numbers.tex`, nên chạy lại notebook rồi `make_figures.py` là slide tự cập nhật.
