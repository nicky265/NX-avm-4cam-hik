// Optional JPEG encoders for the MJPEG display sink.
//
// The live panorama is 3072x768 BGR (CV_8UC3). cv::imencode takes ~21.6 ms
// (p50) per frame on the Orin NX, which caps the encoder thread at ~46 fps and
// wastes CPU that the stitch path needs. nvJPEG's CUDA (GPU) backend encodes
// the same frame in ~5 ms and leaves the JPEG bitstream byte-compatible with
// the existing HTTP contract (baseline JPEG + multipart/x-mixed-replace).
//
// This interface keeps both paths available so the display sink can fall back
// to OpenCV when nvJPEG is missing, its parameters are unsupported, or an
// encode fails at runtime. Nothing here changes the wire format.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace hikquad::live {

/// "nvjpeg" (default) or "opencv".
struct JpegEncoderConfig {
    std::string backend = "nvjpeg";
    /// "420" (default), "422" or "444".
    std::string subsampling = "420";
    int quality = 82;
};

class JpegEncoder {
public:
    virtual ~JpegEncoder() = default;

    /// Stable backend name: "nvjpeg" or "opencv".
    virtual const char* name() const = 0;

    /// Encode one frame as a baseline JPEG. `frame` must be CV_8UC3 (BGR) or
    /// CV_8UC4 (BGRX); the alpha byte is dropped. Returns false and fills
    /// `error` on failure. Must be called from a single thread.
    virtual bool encode(const cv::Mat& frame, std::vector<unsigned char>* jpeg,
                        std::string* error) = 0;

    /// Never returns null: if the requested backend cannot be initialised,
    /// `warn` is filled with the reason and an OpenCV encoder is returned.
    /// `warn` stays empty when the requested backend is available (and when
    /// OpenCV is requested explicitly).
    static std::unique_ptr<JpegEncoder> create(const JpegEncoderConfig& config,
                                               std::string* warn);
};

/// True when this build linked libnvjpeg (CUDA build only).
bool nvJpegCompiled();

}  // namespace hikquad::live
