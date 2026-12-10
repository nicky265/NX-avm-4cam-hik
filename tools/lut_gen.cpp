// Rebuilds lut.bin/weight.bin for a calibration directory without re-detecting
// the board.  Used to audit the shipped LUTs and to try alternative blend
// weights (smaller sigma) on the same geometry.
//
//   lut_gen --calib DIR --out DIR [--width 3072] [--height 768]
//           [--sigma 35] [--fov 360] [--cameras 4]
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "hikquad/calib_io.hpp"
#include "hikquad/lut.hpp"

namespace fs = std::filesystem;

namespace {

std::string argValue(int argc, char** argv, const std::string& flag, const std::string& fallback) {
    for (int i = 0; i + 1 < argc; ++i) {
        if (flag == argv[i]) {
            return argv[i + 1];
        }
    }
    return fallback;
}

int argInt(int argc, char** argv, const std::string& flag, int fallback) {
    const std::string value = argValue(argc, argv, flag, "");
    return value.empty() ? fallback : std::stoi(value);
}

double argDouble(int argc, char** argv, const std::string& flag, double fallback) {
    const std::string value = argValue(argc, argv, flag, "");
    return value.empty() ? fallback : std::stod(value);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string calib = argValue(argc, argv, "--calib", "");
        const std::string out = argValue(argc, argv, "--out", "");
        if (calib.empty() || out.empty()) {
            std::cerr << "usage: lut_gen --calib DIR --out DIR [--width W] [--height H]"
                         " [--sigma DEG] [--fov DEG] [--cameras N]\n";
            return 2;
        }
        const int cameras = argInt(argc, argv, "--cameras", 4);
        const int width = argInt(argc, argv, "--width", 3072);
        const int height = argInt(argc, argv, "--height", 768);
        const double sigma = argDouble(argc, argv, "--sigma", 35.0);
        const double fov = argDouble(argc, argv, "--fov", 360.0);

        for (int camera = 0; camera < cameras; ++camera) {
            const fs::path src = fs::path(calib) / ("camera_" + std::to_string(camera));
            const fs::path dst = fs::path(out) / ("camera_" + std::to_string(camera));
            fs::create_directories(dst);
            const hikquad::Intrinsics intrinsics =
                hikquad::readIntrinsicsYml((src / "intrinsics.yml").string());
            const hikquad::Extrinsics extrinsics =
                hikquad::readExtrinsicsYml((src / "extrinsics.yml").string());
            const hikquad::Lut lut =
                hikquad::buildCylindricalLut(intrinsics, extrinsics, width, height, fov, sigma);
            hikquad::writeLutBin((dst / "lut.bin").string(), lut, camera);
            hikquad::writeWeightBin((dst / "weight.bin").string(), lut.weight, camera);
            fs::copy_file(src / "intrinsics.yml", dst / "intrinsics.yml",
                          fs::copy_options::overwrite_existing);
            fs::copy_file(src / "extrinsics.yml", dst / "extrinsics.yml",
                          fs::copy_options::overwrite_existing);
            std::cout << "camera " << camera << " " << lut.width << "x" << lut.height
                      << " -> " << dst.string() << "\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "lut_gen failed: " << error.what() << "\n";
        return 1;
    }
}
