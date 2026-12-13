"""Small integration check: known transforms, CPU/GPU agreement for V0-V7, CLI/failure paths.

Run after building: python src/check_final.py [--cpu-only]. Results are local
verification, not the same-session Colab benchmark required for the final report.
"""
import json
import sys
import numpy as np
from PIL import Image
import final_support as report

folder = report.ROOT / "output/check_final_v2"
folder.mkdir(parents=True, exist_ok=True)
report.OUT = folder
report.runner.command(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                       "-ffp-contract=off", "src/check_primitives.cpp", "src/orb.cpp", "src/matching.cpp",
                       "-o", "build/check_primitives"], folder / "primitives_build.log")
actual_h = np.fromstring(report.runner.command(["./build/check_primitives"], folder / "primitives.log"), sep=" ").reshape(3, 3)


def normalize(points):
    center = points.mean(axis=0)
    scale = np.sqrt(2) / np.linalg.norm(points - center, axis=1).mean()
    transform = np.eye(3)
    transform[:2, :2] *= scale
    transform[:2, 2] = -scale * center
    return (points - center) * scale, transform


i = np.arange(9)
u, v = 100 + 75 * (i % 3), 50 + 70 * (i // 3)
d = 1 + 0.0007 * u - 0.0004 * v
a, ta = normalize(np.column_stack(((1.01*u + 0.08*v + 12)/d + ((i*7) % 5 - 2)*0.1,
                                   (-0.04*u + 0.97*v - 8)/d + ((i*3) % 7 - 3)*0.07)))
b, tb = normalize(np.column_stack((u, v)))
design = []
for (x, y), (u, v) in zip(a, b):
    design += [[u, v, 1, 0, 0, 0, -u*x, -v*x, -x], [0, 0, 0, u, v, 1, -u*y, -v*y, -y]]
_, _, vectors = np.linalg.svd(design, full_matrices=False)
oracle_h = np.linalg.solve(ta, vectors[-1].reshape(3, 3) @ tb)
oracle_h /= oracle_h[2, 2]
np.testing.assert_allclose(actual_h, oracle_h, atol=1e-8, rtol=1e-8)
print("PASS: grayscale, blur, tâm pixel, descriptor, matching tương hỗ, canvas và DLT/SVD")

versions = [0] if "--cpu-only" in sys.argv else sorted(report.VERSIONS)
if versions != [0]:
    report.correctness()
    # Versions that only change device allocation must reproduce the previous version exactly.
    for version, reference in report.IDENTICAL_TO.items():
        cases = sorted((folder / "correctness").glob(f"*/v{version}/metrics.json"))
        assert cases, f"Không có output V{version} trong correctness"
        for metrics in cases:
            result = report.identical(metrics.parent.parent / f"v{reference}", metrics.parent)
            assert result["identical"], f"V{version} khác V{reference} ở {metrics.parent}: {result}"
        print(f"PASS: V{version} giống hệt V{reference} (pixel panorama, H, counts, trace) trên {len(cases)} case synthetic")
    rows = report.pd.read_csv(folder / "correctness.csv")
    # model_equal is informational: on ideal synthetic images CPU/GPU floating point picks a different hypothesis
    # (V1 with the same serial selectModel as V0 too) while the panorama matches V0 (MAE = 0).
    print(f"INFO: model_equal True ở {int(rows.model_equal.sum())}/{len(rows)} dòng correctness (cột thông tin, không thuộc tiêu chí pass)")
image = folder / "flat.ppm"
Image.new("RGB", (64, 64), (0, 0, 0)).save(image)
checks = []
for version in versions:
    try:
        report.runner.pair(image, image, folder / f"flat_v{version}", version, runs=1)
    except RuntimeError:
        checks.append({"test": "no_features", "version": version, "pass": True})
    else:
        raise AssertionError("Ảnh phẳng phải thất bại và không tạo panorama")
# Each case breaks exactly one thing: an argument, the output extension or a missing input file.
for output, args in (("unused.ppm", []), ("unused.ppm", ["--version", "8"]), ("unused.ppm", ["--version", "0.5"]),
                     ("unused.ppm", ["--version", "0", "--runs", "0"]), ("unused.ppm", ["--version", "0", "--warmups", "0"]), ("unused.ppm", ["--version", "0", "--threshold", "nan"]),
                     ("unused.ppm", ["--version", "0", "--unknown", "1"]), ("unused.ppm", ["--version", "0", "--runs"]),
                     ("unused.bmp", ["--version", "0"]), ("unused.ppm", ["--version", "0"])):
    try:
        report.runner.command(["./build/stitch", "missing.ppm", "missing.ppm", output, *args])
    except RuntimeError:
        checks.append({"test": "reject_invalid_cli", "output": output, "arguments": args, "pass": True})
    else:
        raise AssertionError(f"CLI chấp nhận đối số không hợp lệ: {output} {args}")
assert not (report.ROOT / "unused.ppm").exists() and not (report.ROOT / "unused.bmp").exists()
(folder / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
print("PASS: so sánh CPU/GPU trên ảnh tổng hợp, ca thất bại và lỗi CLI" if versions != [0] else "PASS: ca thất bại và lỗi CLI (CPU)")
