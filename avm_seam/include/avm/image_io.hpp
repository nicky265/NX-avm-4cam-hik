// Image file IO for the standalone tools.
//
// The packaged project must build without OpenCV's imgcodecs (the live
// pipeline links the full OpenCV anyway). Two backends exist behind this
// interface, selected at configure time by AVM_WITH_OPENCV:
//   * ON  (default, AVM_WITH_OPENCV=1): cv::imread / cv::imwrite, so
//     png/jpg/bmp files work directly;
//   * OFF (AVM_WITH_OPENCV=0): a built-in binary PPM (P6) reader/writer; the
//     tools then require PPM input and write PPM output.
// cv::Mat itself stays the image container in both cases (OpenCV core is the
// hard dependency of the engine code, seeded by the live pipeline).
#pragma once

#include <string>

#include <opencv2/core.hpp>

namespace avm {

/// Name of the active backend, for logs and the README ("opencv" / "ppm").
const char* imageIoName();

/// Read `path` as 8-bit BGR (3 channels). Returns false and fills `error`.
bool readImageBgr(const std::string& path, cv::Mat* out, std::string* error);

/// Write an 8-bit BGR image. The format is chosen from the file extension
/// (opencv backend) or forced to PPM (built-in backend).
bool writeImageBgr(const std::string& path, const cv::Mat& bgr, std::string* error);

/// True when `path` looks like an image the active backend can read.
bool hasImageExtension(const std::string& path);

}  // namespace avm
