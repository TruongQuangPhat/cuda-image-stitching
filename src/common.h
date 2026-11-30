// Authors: HUỲNH TẤN PHƯỚC (23120334), integration.
// Image input/output. readPpm/writePpm serve the Midterm build; readImage/writeImage serve the Final CLI.

#pragma once
#include "warping.h"
#include <string>

namespace stitching::io {
warping::RgbImage readPpm(const std::string& path);
void writePpm(const std::string& path, const warping::RgbImage& image);
// PPM (P6) through readPpm; PNG/JPEG/BMP through stb_image, forced to 8-bit RGB. EXIF orientation is not applied.
warping::RgbImage readImage(const std::string& path);
// Format follows the extension: .ppm (P6), .png, .jpg/.jpeg (quality 95).
void writeImage(const std::string& path, const warping::RgbImage& image);
// Throws when the output extension is not one writeImage supports; lets the CLI fail before any work.
void checkOutputPath(const std::string& path);
}  // namespace stitching::io
