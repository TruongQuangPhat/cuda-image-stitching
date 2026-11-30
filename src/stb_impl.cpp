// Authors: HUỲNH TẤN PHƯỚC (23120334), integration.
// Image I/O. PPM (P6) uses the parser below; PNG/JPEG decoding and PNG/JPEG writing use
// stb_image v2.34 and stb_image_write v1.19 by Sean Barrett (https://github.com/nothings/stb),
// public domain / MIT, vendored unmodified in src/third_party/.

#include "common.h"
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include "third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image_write.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#include <cctype>
#include <memory>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace stitching::io {
namespace {
bool whitespace(int ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' ||
           ch == '\v' || ch == '\f';
}

std::string token(std::istream& stream) {
    std::string value;
    for (;;) {
        if (whitespace(stream.peek())) stream.get();
        else if (stream.peek() == '#') {
            int ch;
            do { ch = stream.get(); } while (ch != '\n' && ch != '\r' && ch != EOF);
        } else break;
    }
    while (stream.peek() != EOF && !whitespace(stream.peek()) && stream.peek() != '#')
        value.push_back(static_cast<char>(stream.get()));
    if (value.empty()) throw std::runtime_error("Incomplete PPM header");
    return value;
}

int decimal(const std::string& text) {
    int value = 0;
    for (char ch : text) {
        if (ch < '0' || ch > '9' ||
            value > (std::numeric_limits<int>::max() - (ch - '0')) / 10)
            throw std::runtime_error("Invalid PPM numeric token");
        value = value * 10 + (ch - '0');
    }
    return value;
}

std::size_t rgbBytes(int width, int height) {
    if (width <= 0 || height <= 0) throw std::runtime_error("Invalid PPM dimensions");
    const auto w = static_cast<std::size_t>(width), h = static_cast<std::size_t>(height);
    const auto limit = std::numeric_limits<std::size_t>::max();
    if (w > limit / h || w * h > limit / 3)
        throw std::runtime_error("PPM dimensions overflow RGB buffer size");
    const auto bytes = w * h * 3;
    if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) ||
        bytes > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
        throw std::runtime_error("PPM buffer size is not representable");
    return bytes;
}

}  // namespace

warping::RgbImage readPpm(const std::string& path) {
    std::ifstream stream(path,std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot open input image "+path);
    if (token(stream) != "P6") throw std::runtime_error("Expected RGB P6 PPM");
    const int width = decimal(token(stream)), height = decimal(token(stream));
    const auto bytes = rgbBytes(width, height);
    if (bytes / 3 > 16777216 || decimal(token(stream)) != 255)
        throw std::runtime_error("Invalid PPM dimensions/range");
    int separator = stream.get();
    if (separator == '#') {
        do { separator = stream.get(); }
        while (separator != '\n' && separator != '\r' && separator != EOF);
    }
    // Do not skip binary whitespace/comments after the one raster separator.
    if (!whitespace(separator))
        throw std::runtime_error("Invalid PPM separator");
    const bool possible_crlf = separator == '\r' && stream.peek() == '\n';
    warping::RgbImage image{width,height,std::vector<std::uint8_t>(bytes)};
    stream.read(reinterpret_cast<char*>(image.pixels.data()),
                static_cast<std::streamsize>(image.pixels.size()));
    if (!stream) throw std::runtime_error("Truncated PPM input");
    if (possible_crlf) {
        // Prefer the conventional CRLF ending when a complete raster follows.
        // With exactly 'bytes' left after CR, LF is instead the first pixel.
        if (stream.peek() != EOF) {
            std::move(image.pixels.begin()+1, image.pixels.end(), image.pixels.begin());
            image.pixels.back() = static_cast<std::uint8_t>(stream.get());
            if (!stream) throw std::runtime_error("Truncated PPM input");
        } else {
            if (stream.bad()) throw std::runtime_error("Cannot read PPM raster");
            stream.clear();  // EOF from lookahead is not an input/close failure.
        }
    }
    stream.close();
    if (!stream) throw std::runtime_error("Failed closing input PPM");
    return image;
}

void writePpm(const std::string& path, const warping::RgbImage& input) {
    const auto bytes = rgbBytes(input.width, input.height);
    if (input.pixels.size() != bytes)
        throw std::runtime_error("PPM image must contain width*height*3 RGB bytes");
    std::ofstream image(path,std::ios::binary);
    if (!image) throw std::runtime_error("Cannot open panorama output");
    image << "P6\n" << input.width << ' ' << input.height << "\n255\n";
    image.write(reinterpret_cast<const char*>(input.pixels.data()),
                static_cast<std::streamsize>(input.pixels.size()));
    if (!image) throw std::runtime_error("Cannot write panorama");
    image.flush();
    if (!image) throw std::runtime_error("Cannot flush panorama");
    image.close();
    if (!image) throw std::runtime_error("Cannot close panorama");
}

namespace {
std::string extension(const std::string& path) {
    const auto dot = path.find_last_of('.');
    const auto slash = path.find_last_of("/\\");
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return "";
    std::string ext = path.substr(dot+1);
    for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return ext;
}
}  // namespace

warping::RgbImage readImage(const std::string& path) {
    if (extension(path) == "ppm") return readPpm(path);
    int width = 0, height = 0, channels = 0;
    std::unique_ptr<unsigned char, void(*)(void*)> data(stbi_load(path.c_str(),&width,&height,&channels,3), stbi_image_free);
    if (!data) throw std::runtime_error("Cannot read image "+path+": "+stbi_failure_reason());
    const auto bytes = rgbBytes(width, height);
    if (bytes / 3 > 16777216) throw std::runtime_error("Image exceeds 16777216 pixels: "+path);
    return {width,height,std::vector<std::uint8_t>(data.get(),data.get()+bytes)};
}

void checkOutputPath(const std::string& path) {
    const auto ext = extension(path);
    if (ext != "ppm" && ext != "png" && ext != "jpg" && ext != "jpeg")
        throw std::runtime_error("Unsupported output extension for "+path+" (use .ppm, .png, .jpg or .jpeg)");
}

void writeImage(const std::string& path, const warping::RgbImage& image) {
    checkOutputPath(path);
    const auto ext = extension(path);
    if (ext == "ppm") { writePpm(path,image); return; }
    if (image.pixels.size() != rgbBytes(image.width,image.height))
        throw std::runtime_error("Image must contain width*height*3 RGB bytes");
    const int ok = ext == "png" ? stbi_write_png(path.c_str(),image.width,image.height,3,image.pixels.data(),image.width*3)
                                : stbi_write_jpg(path.c_str(),image.width,image.height,3,image.pixels.data(),95);
    if (!ok) throw std::runtime_error("Cannot write panorama "+path);
}
}  // namespace stitching::io
