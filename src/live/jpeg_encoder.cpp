// JPEG encoder backends: nvJPEG (CUDA GPU) with an OpenCV fallback.
//
// Timing measured by the caller (MjpegSink) wraps the whole encode() call, so
// it includes H2D, the nvJPEG kernel, bitstream retrieval and the stream sync.
// That is the number shown as /status encode_ms.
#include "hikquad/live/jpeg_encoder.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifdef HIKQUAD_HAVE_NVJPEG
#include <cuda_runtime.h>
#include <nvjpeg.h>

#include "jpeg_encoder_bgrx.hpp"
#endif

namespace hikquad::live {
namespace {

int clampQuality(int quality) { return std::clamp(quality <= 0 ? 82 : quality, 1, 100); }

const char* normalizedBackend(const std::string& backend) {
    if (backend == "opencv") {
        return "opencv";
    }
    return "nvjpeg";
}

// OpenCV's IMWRITE_JPEG_SAMPLING_FACTOR uses the libjpeg four-component
// "H1V1|H2V2|..." nibble mask, NOT 0x420: 0x221111 = 4:2:0, 0x211111 = 4:2:2,
// 0x111111 = 4:4:4. A wrong value is silently ignored.
int openCvSamplingFactor(const std::string& css) {
    if (css == "422") {
        return 0x211111;
    }
    if (css == "444") {
        return 0x111111;
    }
    return 0x221111;
}

class OpenCvEncoder final : public JpegEncoder {
public:
    explicit OpenCvEncoder(const JpegEncoderConfig& config)
        : quality_(clampQuality(config.quality)),
          sampling_(openCvSamplingFactor(config.subsampling)) {}

    const char* name() const override { return "opencv"; }

    bool encode(const cv::Mat& frame, std::vector<unsigned char>* jpeg,
                std::string* error) override {
        if (jpeg == nullptr) {
            if (error) *error = "opencv encoder: null output";
            return false;
        }
        if (frame.empty() || (frame.type() != CV_8UC3 && frame.type() != CV_8UC4)) {
            if (error) *error = "opencv encoder: frame must be CV_8UC3 or CV_8UC4";
            return false;
        }
        try {
            const std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, quality_,
                                          cv::IMWRITE_JPEG_SAMPLING_FACTOR, sampling_};
            jpeg->clear();
            if (!cv::imencode(".jpg", frame, *jpeg, params) || jpeg->empty()) {
                if (error) *error = "cv::imencode returned no data";
                return false;
            }
            return true;
        } catch (const std::exception& e) {
            if (error) *error = std::string("cv::imencode: ") + e.what();
            return false;
        }
    }

private:
    int quality_ = 82;
    int sampling_ = 0x221111;
};

#ifdef HIKQUAD_HAVE_NVJPEG

const char* nvStatusName(nvjpegStatus_t status) {
    switch (status) {
        case NVJPEG_STATUS_SUCCESS: return "SUCCESS";
        case NVJPEG_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
        case NVJPEG_STATUS_INVALID_PARAMETER: return "INVALID_PARAMETER";
        case NVJPEG_STATUS_BAD_JPEG: return "BAD_JPEG";
        case NVJPEG_STATUS_JPEG_NOT_SUPPORTED: return "JPEG_NOT_SUPPORTED";
        case NVJPEG_STATUS_ALLOCATOR_FAILURE: return "ALLOCATOR_FAILURE";
        case NVJPEG_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case NVJPEG_STATUS_ARCH_MISMATCH: return "ARCH_MISMATCH";
        case NVJPEG_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
        case NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED: return "IMPLEMENTATION_NOT_SUPPORTED";
        default: return "UNKNOWN";
    }
}

nvjpegChromaSubsampling_t nvSubsampling(const std::string& css) {
    if (css == "422") {
        return NVJPEG_CSS_422;
    }
    if (css == "444") {
        return NVJPEG_CSS_444;
    }
    return NVJPEG_CSS_420;
}

/// Copy a possibly-strided cv::Mat into a contiguous pinned staging buffer.
void copyToPinned(unsigned char* dst, const cv::Mat& frame, std::size_t row_bytes) {
    if (frame.isContinuous()) {
        std::memcpy(dst, frame.data, row_bytes * static_cast<std::size_t>(frame.rows));
        return;
    }
    for (int y = 0; y < frame.rows; ++y) {
        std::memcpy(dst + static_cast<std::size_t>(y) * row_bytes,
                    frame.ptr(y), row_bytes);
    }
}

class NvjpegEncoder final : public JpegEncoder {
public:
    explicit NvjpegEncoder(const JpegEncoderConfig& config)
        : quality_(clampQuality(config.quality)), css_name_(config.subsampling) {
        nvjpegStatus_t status =
            nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, NVJPEG_FLAGS_DEFAULT,
                           &handle_);
        if (status != NVJPEG_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("nvjpegCreateEx: ") + nvStatusName(status));
        }
        cudaError_t cuda_status = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (cuda_status != cudaSuccess) {
            cleanup();
            throw std::runtime_error(std::string("cudaStreamCreateWithFlags: ") +
                                     cudaGetErrorString(cuda_status));
        }
        status = nvjpegEncoderStateCreateWithBackend(handle_, &state_, NVJPEG_ENC_BACKEND_GPU,
                                                     stream_);
        if (status != NVJPEG_STATUS_SUCCESS) {
            cleanup();
            throw std::runtime_error(std::string("nvjpegEncoderStateCreateWithBackend(GPU): ") +
                                     nvStatusName(status));
        }
        status = nvjpegEncoderParamsCreate(handle_, &params_, stream_);
        if (status != NVJPEG_STATUS_SUCCESS) {
            cleanup();
            throw std::runtime_error(std::string("nvjpegEncoderParamsCreate: ") +
                                     nvStatusName(status));
        }
        struct Call {
            nvjpegStatus_t status;
            const char* what;
        };
        const Call calls[] = {
            {nvjpegEncoderParamsSetQuality(params_, quality_, stream_),
             "nvjpegEncoderParamsSetQuality"},
            {nvjpegEncoderParamsSetSamplingFactors(params_, nvSubsampling(css_name_), stream_),
             "nvjpegEncoderParamsSetSamplingFactors"},
            {nvjpegEncoderParamsSetOptimizedHuffman(params_, 1, stream_),
             "nvjpegEncoderParamsSetOptimizedHuffman"},
        };
        for (const Call& call : calls) {
            if (call.status != NVJPEG_STATUS_SUCCESS) {
                cleanup();
                throw std::runtime_error(std::string(call.what) + ": " +
                                         nvStatusName(call.status));
            }
        }
    }

    ~NvjpegEncoder() override { cleanup(); }

    NvjpegEncoder(const NvjpegEncoder&) = delete;
    NvjpegEncoder& operator=(const NvjpegEncoder&) = delete;

    const char* name() const override { return "nvjpeg"; }

    bool encode(const cv::Mat& frame, std::vector<unsigned char>* jpeg,
                std::string* error) override {
        if (jpeg == nullptr) {
            if (error) *error = "nvjpeg encoder: null output";
            return false;
        }
        if (frame.empty() || (frame.type() != CV_8UC3 && frame.type() != CV_8UC4)) {
            if (error) *error = "nvjpeg encoder: frame must be CV_8UC3 or CV_8UC4";
            return false;
        }
        if (error) error->clear();
        if (frame.cols != width_ || frame.rows != height_) {
            width_ = frame.cols;
            height_ = frame.rows;
        }
        if (!ensureBuffers(error)) {
            return false;
        }

        const std::size_t row_bytes = static_cast<std::size_t>(width_) * 3;
        cudaError_t cuda_status = cudaSuccess;
        if (frame.type() == CV_8UC3) {
            copyToPinned(h_pinned_, frame, row_bytes);
            cuda_status = cudaMemcpyAsync(d_bgr_, h_pinned_, row_bytes * frame.rows,
                                          cudaMemcpyHostToDevice, stream_);
        } else if (frame.type() == CV_8UC4) {
            // Upload BGRX, then let the CUDA kernel drop the alpha byte into
            // the 3-channel device buffer that nvJPEG reads. Both run on the
            // same stream, so ordering is implicit.
            const std::size_t bgrx_row = static_cast<std::size_t>(width_) * 4;
            copyToPinned(h_pinned_, frame, bgrx_row);
            cuda_status = cudaMemcpyAsync(d_bgrx_, h_pinned_, bgrx_row * frame.rows,
                                          cudaMemcpyHostToDevice, stream_);
            if (cuda_status != cudaSuccess) {
                if (error) *error = std::string("cudaMemcpy2D(BGRX): ") +
                                    cudaGetErrorString(cuda_status);
                return false;
            }
            if (!detail::bgrxToBgrGpu(d_bgrx_, d_bgr_, width_, height_, stream_)) {
                if (error) *error = "nvjpeg encoder: BGRX->BGR CUDA kernel launch failed";
                return false;
            }
            cuda_status = cudaSuccess;
        } else {
            if (error) *error = "nvjpeg encoder: unsupported Mat type";
            return false;
        }
        if (cuda_status != cudaSuccess) {
            if (error) *error = std::string("cudaMemcpy(H2D): ") +
                                cudaGetErrorString(cuda_status);
            return false;
        }

        nvjpegImage_t image;
        std::memset(&image, 0, sizeof(image));
        image.channel[0] = d_bgr_;
        image.pitch[0] = row_bytes;

        // Interleaved BGR (3 bytes/pixel): nvJPEG calls this input format
        // NVJPEG_INPUT_BGRI; the "I" means interleaved, not 4-channel BGRX.
        nvjpegStatus_t status =
            nvjpegEncodeImage(handle_, state_, params_, &image, NVJPEG_INPUT_BGRI, width_,
                              height_, stream_);
        if (status != NVJPEG_STATUS_SUCCESS) {
            if (error) *error = std::string("nvjpegEncodeImage: ") + nvStatusName(status);
            return false;
        }
        std::size_t length = 0;
        status = nvjpegEncodeRetrieveBitstream(handle_, state_, nullptr, &length, stream_);
        if (status != NVJPEG_STATUS_SUCCESS) {
            if (error) *error = std::string("nvjpegEncodeRetrieveBitstream(size): ") +
                                nvStatusName(status);
            return false;
        }
        jpeg->resize(length);
        status = nvjpegEncodeRetrieveBitstream(handle_, state_, jpeg->data(), &length, stream_);
        if (status != NVJPEG_STATUS_SUCCESS) {
            if (error) *error = std::string("nvjpegEncodeRetrieveBitstream: ") +
                                nvStatusName(status);
            return false;
        }
        cuda_status = cudaStreamSynchronize(stream_);
        if (cuda_status != cudaSuccess) {
            if (error) *error = std::string("cudaStreamSynchronize: ") +
                                cudaGetErrorString(cuda_status);
            return false;
        }
        jpeg->resize(length);
        if (jpeg->empty()) {
            if (error) *error = "nvjpeg returned an empty bitstream";
            return false;
        }
        return true;
    }

private:
    bool ensureBuffers(std::string* error) {
        const std::size_t bgr_bytes = static_cast<std::size_t>(width_) * height_ * 3;
        const std::size_t bgrx_bytes = static_cast<std::size_t>(width_) * height_ * 4;
        if (d_bgr_ == nullptr || bgr_bytes > d_bgr_cap_) {
            if (d_bgr_ != nullptr) cudaFree(d_bgr_);
            d_bgr_ = nullptr;
            d_bgr_cap_ = 0;
            cudaError_t status = cudaMalloc(&d_bgr_, bgr_bytes);
            if (status != cudaSuccess) {
                d_bgr_ = nullptr;
                if (error) *error = std::string("cudaMalloc(BGR): ") +
                                    cudaGetErrorString(status);
                return false;
            }
            d_bgr_cap_ = bgr_bytes;
        }
        const std::size_t pinned_bytes = std::max(bgr_bytes, bgrx_bytes);
        if (h_pinned_ == nullptr || pinned_bytes > h_pinned_cap_) {
            if (h_pinned_ != nullptr) cudaFreeHost(h_pinned_);
            h_pinned_ = nullptr;
            h_pinned_cap_ = 0;
            cudaError_t status = cudaHostAlloc(reinterpret_cast<void**>(&h_pinned_),
                                               pinned_bytes, cudaHostAllocDefault);
            if (status != cudaSuccess) {
                h_pinned_ = nullptr;
                if (error) *error = std::string("cudaHostAlloc(staging): ") +
                                    cudaGetErrorString(status);
                return false;
            }
            h_pinned_cap_ = pinned_bytes;
        }
        if (d_bgrx_ == nullptr || bgrx_bytes > d_bgrx_cap_) {
            if (d_bgrx_ != nullptr) cudaFree(d_bgrx_);
            d_bgrx_ = nullptr;
            d_bgrx_cap_ = 0;
            cudaError_t status = cudaMalloc(&d_bgrx_, bgrx_bytes);
            if (status != cudaSuccess) {
                d_bgrx_ = nullptr;
                if (error) *error = std::string("cudaMalloc(BGRX): ") +
                                    cudaGetErrorString(status);
                return false;
            }
            d_bgrx_cap_ = bgrx_bytes;
        }
        return true;
    }

    void cleanup() {
        if (d_bgr_ != nullptr) cudaFree(d_bgr_);
        if (d_bgrx_ != nullptr) cudaFree(d_bgrx_);
        if (h_pinned_ != nullptr) cudaFreeHost(h_pinned_);
        d_bgr_ = nullptr;
        d_bgrx_ = nullptr;
        h_pinned_ = nullptr;
        d_bgr_cap_ = 0;
        d_bgrx_cap_ = 0;
        h_pinned_cap_ = 0;
        if (params_ != nullptr) nvjpegEncoderParamsDestroy(params_);
        if (state_ != nullptr) nvjpegEncoderStateDestroy(state_);
        if (stream_ != nullptr) cudaStreamDestroy(stream_);
        if (handle_ != nullptr) nvjpegDestroy(handle_);
        params_ = nullptr;
        state_ = nullptr;
        stream_ = nullptr;
        handle_ = nullptr;
    }

    int quality_ = 82;
    std::string css_name_;
    int width_ = 0;
    int height_ = 0;
    nvjpegHandle_t handle_ = nullptr;
    nvjpegEncoderState_t state_ = nullptr;
    nvjpegEncoderParams_t params_ = nullptr;
    cudaStream_t stream_ = nullptr;
    unsigned char* d_bgr_ = nullptr;
    std::size_t d_bgr_cap_ = 0;
    unsigned char* d_bgrx_ = nullptr;
    std::size_t d_bgrx_cap_ = 0;
    unsigned char* h_pinned_ = nullptr;
    std::size_t h_pinned_cap_ = 0;
};

#endif  // HIKQUAD_HAVE_NVJPEG

}  // namespace

bool nvJpegCompiled() {
#ifdef HIKQUAD_HAVE_NVJPEG
    return true;
#else
    return false;
#endif
}

std::unique_ptr<JpegEncoder> JpegEncoder::create(const JpegEncoderConfig& config,
                                                 std::string* warn) {
    if (warn != nullptr) {
        warn->clear();
    }
    const std::string backend = normalizedBackend(config.backend);
    if (backend == "nvjpeg") {
#ifdef HIKQUAD_HAVE_NVJPEG
        try {
            return std::make_unique<NvjpegEncoder>(config);
        } catch (const std::exception& e) {
            if (warn != nullptr) {
                *warn = std::string("nvJPEG init failed (") + e.what() +
                        "); falling back to OpenCV";
            }
        }
#else
        if (warn != nullptr) {
            *warn = "this build has no nvJPEG support; falling back to OpenCV";
        }
#endif
    }
    return std::make_unique<OpenCvEncoder>(config);
}

}  // namespace hikquad::live
