"""Notebook bootstrap: dependencies, working directory and the final_support module.

The setup cell of Group09_Final.ipynb clones the source at the v-final tag first, then calls start().
"""
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def start(root, source_ref=None):
    root = Path(root).resolve()
    if not (root / "src/final_support.py").is_file():
        raise FileNotFoundError(f"Không thấy src/final_support.py trong {root}")
    packages = {"numpy": "numpy", "pandas": "pandas", "PIL": "Pillow", "matplotlib": "matplotlib",
                "nbconvert": "nbconvert", "weasyprint": "weasyprint", "bs4": "beautifulsoup4"}
    missing = [name for module, name in packages.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    if "google.colab" in sys.modules and os.geteuid() == 0:
        import ctypes.util
        if not ctypes.util.find_library("pango-1.0") or not ctypes.util.find_library("pangoft2-1.0"):
            subprocess.run(["apt-get", "update", "-qq"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["apt-get", "install", "-y", "-qq", "libpango-1.0-0", "libpangoft2-1.0-0"],
                           check=True, stdout=subprocess.DEVNULL)
    os.chdir(root)
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    report = importlib.import_module("final_support")
    report.initialize(root, source_ref)
    return report
