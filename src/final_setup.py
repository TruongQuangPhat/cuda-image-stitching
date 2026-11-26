"""Small notebook bootstrap, importable from src/ or the external source ZIP."""
import importlib
import importlib.util
import os
from pathlib import Path
import stat
import subprocess
import sys
import zipfile


def unpack(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Source ZIP lỗi CRC")
        for entry in bundle.infolist():
            target = (destination / entry.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError("Source ZIP chứa đường dẫn không an toàn")
        bundle.extractall(destination)


def start(root, source_pin=None):
    root = Path(root).resolve()
    if source_pin or not (root / "src/final_support.py").is_file():
        archive = root / "Group09_Final_Source.zip"
        if not archive.is_file():
            raise FileNotFoundError("Upload Group09_Final_Source.zip vào Files trên Colab rồi Run all.")
        if source_pin:
            import hashlib
            if not source_pin[0].startswith("https://") or hashlib.sha256(archive.read_bytes()).hexdigest() != source_pin[1]:
                raise ValueError("Source ZIP không khớp URL HTTPS và SHA-256 đã ghim")
        root = root / "cuda-image-stitching-final"
        root.mkdir(exist_ok=True)
        unpack(archive, root)
    packages = {"numpy": "numpy", "pandas": "pandas", "PIL": "Pillow", "matplotlib": "matplotlib",
                "nbconvert": "nbconvert", "weasyprint": "weasyprint"}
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
    sys.path.insert(0, str(root / "src"))
    report = importlib.import_module("final_support")
    report.initialize(root, source_pin)
    return report
