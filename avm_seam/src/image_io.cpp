#include "avm/image_io.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#if AVM_WITH_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif

namespace avm {
namespace {

std::string lowerExtension(const std::string& path) {
    const std::size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) {
        return std::string();
    }
    std::string extension = path.substr(dot);
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension;
}

#if !AVM_WITH_OPENCV
bool writePpm(const std::string& path, const cv::Mat& bgr, std::string* error) {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        *error = "writePpm: expected a non-empty CV_8UC3 image";
        return false;
    }
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        *error = "cannot open output image: " + path;
        return false;
    }
    stream << "P6\n" << bgr.cols << " " << bgr.rows << "\n255\n";
    // PPM stores R, G, B; the Mat is BGR, so swap per pixel row by row.
    std::vector<unsigned char> row(static_cast<std::size_t>(bgr.cols) * 3U);
    for (int y = 0; y < bgr.rows; ++y) {
        const unsigned char* source = bgr.ptr<unsigned char>(y);
        for (int x = 0; x < bgr.cols; ++x) {
            row[static_cast<std::size_t>(x) * 3U + 0U] = source[x * 3 + 2];
            row[static_cast<std::size_t>(x) * 3U + 1U] = source[x * 3 + 1];
            row[static_cast<std::size_t>(x) * 3U + 2U] = source[x * 3 + 0];
        }
        stream.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(row.size()));
    }
    if (!stream) {
        *error = "writePpm: write failed: " + path;
        return false;
    }
    return true;
}
#endif

#if !AVM_WITH_OPENCV
bool readPpm(const std::string& path, cv::Mat* out, std::string* error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        *error = "cannot open image: " + path;
        return false;
    }
    std::string magic;
    int width = 0;
    int height = 0;
    int maxval = 0;
    stream >> magic >> width >> height >> maxval;
    if (magic != "P6" || width <= 0 || height <= 0 || maxval != 255) {
        *error = "readPpm: only binary P6 with maxval 255 is supported: " + path;
        return false;
    }
    stream.get();  // single whitespace after maxval
    cv::Mat image(height, width, CV_8UC3);
    std::vector<unsigned char> row(static_cast<std::size_t>(width) * 3U);
    for (int y = 0; y < height; ++y) {
        stream.read(reinterpret_cast<char*>(row.data()),
                    static_cast<std::streamsize>(row.size()));
        if (!stream) {
            *error = "readPpm: truncated pixel data: " + path;
            return false;
        }
        unsigned char* destination = image.ptr<unsigned char>(y);
        for (int x = 0; x < width; ++x) {
            destination[x * 3 + 0] = row[static_cast<std::size_t>(x) * 3U + 2U];
            destination[x * 3 + 1] = row[static_cast<std::size_t>(x) * 3U + 1U];
            destination[x * 3 + 2] = row[static_cast<std::size_t>(x) * 3U + 0U];
        }
    }
    *out = image;
    return true;
}
#endif

}  // namespace

const char* imageIoName() {
#if AVM_WITH_OPENCV
    return "opencv(imgcodecs)";
#else
    return "builtin-ppm";
#endif
}

bool readImageBgr(const std::string& path, cv::Mat* out, std::string* error) {
    if (out == nullptr) {
        *error = "readImageBgr: null output";
        return false;
    }
#if AVM_WITH_OPENCV
    cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
    if (image.empty()) {
        *error = "cannot read image (or it is not a supported format): " + path;
        return false;
    }
    if (image.type() != CV_8UC3) {
        image.convertTo(image, CV_8UC3);
    }
    *out = image;
    return true;
#else
    if (lowerExtension(path) != ".ppm") {
        *error = "AVM_WITH_OPENCV=OFF only reads binary PPM (P6): " + path;
        return false;
    }
    return readPpm(path, out, error);
#endif
}

bool writeImageBgr(const std::string& path, const cv::Mat& bgr, std::string* error) {
    if (bgr.empty()) {
        *error = "writeImageBgr: empty image";
        return false;
    }
#if AVM_WITH_OPENCV
    std::vector<int> parameters;
    parameters.push_back(cv::IMWRITE_PNG_COMPRESSION);
    parameters.push_back(3);
    if (!cv::imwrite(path, bgr, parameters)) {
        *error = "cannot write image: " + path;
        return false;
    }
    return true;
#else
    if (lowerExtension(path) != ".ppm") {
        *error = "AVM_WITH_OPENCV=OFF only writes PPM; use a .ppm output path: " + path;
        return false;
    }
    return writePpm(path, bgr, error);
#endif
}

bool hasImageExtension(const std::string& path) {
    const std::string extension = lowerExtension(path);
    return extension == ".png" || extension == ".jpg" || extension == ".jpeg" ||
           extension == ".bmp" || extension == ".ppm" || extension == ".tif" ||
           extension == ".tiff";
}

}  // namespace avm
