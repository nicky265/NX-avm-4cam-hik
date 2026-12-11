// Real CUDA implementation of the optional stitch backend (dir03).
//
// Pipeline per frame (see docs/DESIGN_03_GPU.md):
//   BayerRG8 : pinned input -> cudaMemcpyAsync H2D (ROI only) -> demosaic
//              kernel -> BGRx device image (texture / __ldg source)
//   BGR8     : pinned input -> cudaMemcpy2DAsync H2D (ROI only) -> BGRx device
//              image (no demosaic)
//   then, on the compute stream: fused remap+weighted-blend kernel -> BGR8
//   output -> cudaMemcpyAsync D2H into a pinned slot -> sync the output event
//   only, then a 3 MiB memcpy into the caller's cv::Mat.
//
// All per-camera maps/weights/images live on the device for the whole lifetime
// of the engine; nothing but the input frame and the output travels per frame.
#include "avm/stitch_gpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "avm/calib_io.hpp"
#include "avm/gain.hpp"
#include "avm/stitch_validate.hpp"
#include "avm/lut.hpp"

#include "gpu_dynamic_seam.hpp"
#include "gpu_stitch_internal.hpp"

namespace avm {
namespace {

namespace fs = std::filesystem;

// ---- process-wide timing hook (bench only; single-threaded access) ----------

std::atomic<bool> g_timing_enabled{false};
gpu::GpuStageTimers g_last_timers{};

// ---- small helpers ---------------------------------------------------------

std::string cudaErrorText(cudaError_t status) {
    return std::string(cudaGetErrorName(status)) + ": " + cudaGetErrorString(status);
}

void setError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

std::string cameraDir(const StitchConfig& config, int camera) {
    return (fs::path(config.calibration_dir) / ("camera_" + std::to_string(camera))).string();
}

std::string lutRoot(const StitchConfig& config) {
    return config.lut_dir.empty() ? config.calibration_dir : config.lut_dir;
}

cv::Mat weightFromLut(const avm::Lut& lut) {
    const cv::Mat mask = lut.mapx >= 0.0F;
    cv::Mat weight;
    mask.convertTo(weight, CV_32F, 1.0 / 255.0);
    return weight;
}

/// weight_motion.bin lives next to weight.bin (lut_dir when set); an absolute
/// alt_weight_file is shared by all cameras.
std::string altWeightPath(const StitchConfig& config, int camera) {
    const fs::path alt(config.adaptive_feather.alt_weight_file);
    if (alt.is_absolute()) {
        return alt.string();
    }
    return (fs::path(lutRoot(config)) / ("camera_" + std::to_string(camera)) / alt).string();
}

/// Maps PixerFormat Bayer names to the physical 2x2 layout used by the kernel.
int bayerPattern(PixelFormat format) {
    switch (format) {
        case PixelFormat::BayerRG8: return gpu::kRggb;
        case PixelFormat::BayerGR8: return gpu::kGrbg;
        case PixelFormat::BayerGB8: return gpu::kGbrg;
        case PixelFormat::BayerBG8: return gpu::kBggr;
        default: return -1;
    }
}

bool hostPointerIsPinned(const void* pointer) {
    if (pointer == nullptr) {
        return false;
    }
    cudaPointerAttributes attributes{};
    const cudaError_t status = cudaPointerGetAttributes(&attributes, pointer);
    if (status != cudaSuccess) {
        (void)cudaGetLastError();  // not a registered/pinned pointer
        return false;
    }
    return attributes.type == cudaMemoryTypeHost;
}

bool envFlag(const char* name, bool fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') {
        return fallback;
    }
    return !(std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 ||
             std::strcmp(raw, "off") == 0);
}

constexpr int kMaxRingSlots = 3;

}  // namespace

// ---- timing hook implementation (declared in gpu_stitch_internal.hpp) ------

namespace gpu {

void gpuInternalSetTimingEnabled(bool enabled) noexcept {
    g_timing_enabled.store(enabled, std::memory_order_relaxed);
}

bool gpuInternalLastTimers(GpuStageTimers* out) noexcept {
    if (out == nullptr || !g_last_timers.valid) {
        return false;
    }
    *out = g_last_timers;
    return true;
}

}  // namespace gpu

// ---- engine ----------------------------------------------------------------

/// Concrete CUDA stitch engine. Kept private to this translation unit: the
/// frozen public header only exposes the factory and runtime probe.
class GpuStitchEngine final : public StitchEngine {
public:
    explicit GpuStitchEngine(const GpuStitchConfig& config);
    ~GpuStitchEngine() override;
    GpuStitchEngine(const GpuStitchEngine&) = delete;
    GpuStitchEngine& operator=(const GpuStitchEngine&) = delete;

    std::string name() const override;
    bool available() const override;
    bool configure(const StitchConfig& config, std::string* error) override;
    bool stitch(const SyncedSet& set, cv::Mat& out_bgr, std::string* error) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct GpuStitchEngine::Impl {
    explicit Impl(const GpuStitchConfig& config_in) : gpu(config_in) {}

    GpuStitchConfig gpu;
    StitchConfig config;
    bool device_ready = false;
    bool configured = false;
    int device_id = 0;

    // Chosen once per configure().
    bool use_texture = true;
    bool use_roi = true;
    bool divide_weights = false;
    bool divide_weights_motion = false;
    int num_streams = 1;
    int ring_slots = 2;
    // Which upload/demosaic stream each camera runs on (balanced by ROI area).
    int stream_index[gpu::kMaxCameras] = {0, 0, 0, 0, 0, 0, 0, 0};

    int camera_count = 0;
    int src_w = 0;
    int src_h = 0;
    int out_w = 0;
    int out_h = 0;

    struct Camera {
        ushort2* d_map = nullptr;
        float* d_weight = nullptr;         // rest set (weight.bin)
        float* d_weight_motion = nullptr;  // adaptive set (weight_motion.bin), or null
        uchar4* d_image = nullptr;
        std::size_t image_pitch = 0;
        cudaTextureObject_t texture = 0;
        std::uint8_t* d_gain = nullptr;   // 768-byte BGR gain table (gain.json), or null
        std::uint8_t* d_bayer = nullptr;  // full-frame demosaic staging, pitch == src_w
        std::uint8_t* d_bgr = nullptr;    // 3-byte ROI staging for BGR inputs
        std::size_t bgr_pitch = 0;
        int x0 = 0;
        int y0 = 0;
        int x1 = 0;
        int y1 = 0;  // upload/demosaic ROI: [x0,x1) x [y0,y1)
        // Pinned ring for pageable inputs (allocated on first pageable frame).
        std::uint8_t* pin[kMaxRingSlots] = {};
        std::size_t pin_bytes = 0;
        // Cheap cache so the per-frame pinned probe costs one call at most.
        const void* last_input = nullptr;
        bool last_pinned = false;
    };
    std::vector<Camera> cameras;
    std::vector<cv::Mat> rgb_scratch;  // RGB8 input -> BGR conversion buffer
    // Linear-light per-camera gain from the offline optimizer (gain.json).
    // All-identity when the file is absent, so the no-gain path is unchanged.
    GainTables gain;
    // Debug: HIKQUAD_GPU_DUMP_IMAGE=<path> writes camera 0's texture-ready BGRX
    // buffer (post demosaic / post bgr->bgrx) on the first stitch call.
    const char* debug_dump_image = nullptr;
    bool debug_dumped = false;

    gpu::CameraBuffers* d_cam_buffers = nullptr;
    float* d_inv_weight_sum = nullptr;
    float* d_inv_weight_sum_motion = nullptr;
    // Host mirror of the kernel's per-camera table. adaptive-feather switches
    // rewrite the weight pointer for the affected frame and re-upload only this
    // tiny table; the map/image/texture pointers never change.
    std::vector<gpu::CameraBuffers> cam_table;
    std::unique_ptr<MotionFeatherGate> gate;
    bool adaptive_active = false;
    // Optional per-frame seam solving (stitch.dynamic_seam.enabled).
    std::unique_ptr<gpu::DynamicSeamRuntime> seam;
    long long frame_index = 0;

    uchar3* d_out = nullptr;
    std::size_t out_bytes = 0;

    cudaStream_t streams[2] = {nullptr, nullptr};
    cudaEvent_t ev_cam[gpu::kMaxCameras] = {};
    cudaEvent_t ev_out[2] = {};
    cudaEvent_t ev_up0[gpu::kMaxCameras] = {};
    cudaEvent_t ev_up1[gpu::kMaxCameras] = {};
    cudaEvent_t ev_demosaic[gpu::kMaxCameras] = {};
    cudaEvent_t ev_fused_begin = nullptr;
    cudaEvent_t ev_fused_end = nullptr;
    cudaEvent_t ev_d2h_end = nullptr;

    std::uint8_t* h_out[2] = {};
    int out_slot = 0;
    int ring_slot = 0;

    // ---- lifecycle ---------------------------------------------------------

    void release() noexcept {
        if (device_ready) {
            (void)cudaSetDevice(device_id);
        }
        if (seam != nullptr) {
            seam.reset();  // restores the static weight pointers before we free
        }
        for (Camera& cam : cameras) {
            gpu::destroyTexture(cam.texture);
            cam.texture = 0;
            if (cam.d_map != nullptr) {
                (void)cudaFree(cam.d_map);
                cam.d_map = nullptr;
            }
            if (cam.d_weight != nullptr) {
                (void)cudaFree(cam.d_weight);
                cam.d_weight = nullptr;
            }
            if (cam.d_weight_motion != nullptr) {
                (void)cudaFree(cam.d_weight_motion);
                cam.d_weight_motion = nullptr;
            }
            if (cam.d_image != nullptr) {
                (void)cudaFree(cam.d_image);
                cam.d_image = nullptr;
            }
            if (cam.d_gain != nullptr) {
                (void)cudaFree(cam.d_gain);
                cam.d_gain = nullptr;
            }
            if (cam.d_bayer != nullptr) {
                (void)cudaFree(cam.d_bayer);
                cam.d_bayer = nullptr;
            }
            if (cam.d_bgr != nullptr) {
                (void)cudaFree(cam.d_bgr);
                cam.d_bgr = nullptr;
            }
            for (std::uint8_t*& slot : cam.pin) {
                if (slot != nullptr) {
                    (void)cudaFreeHost(slot);
                    slot = nullptr;
                }
            }
            cam.pin_bytes = 0;
        }
        cameras.clear();
        rgb_scratch.clear();
        if (d_cam_buffers != nullptr) {
            (void)cudaFree(d_cam_buffers);
            d_cam_buffers = nullptr;
        }
        if (d_inv_weight_sum != nullptr) {
            (void)cudaFree(d_inv_weight_sum);
            d_inv_weight_sum = nullptr;
        }
        if (d_inv_weight_sum_motion != nullptr) {
            (void)cudaFree(d_inv_weight_sum_motion);
            d_inv_weight_sum_motion = nullptr;
        }
        cam_table.clear();
        gate.reset();
        adaptive_active = false;
        divide_weights = false;
        divide_weights_motion = false;
        if (d_out != nullptr) {
            (void)cudaFree(d_out);
            d_out = nullptr;
        }
        for (std::uint8_t*& slot : h_out) {
            if (slot != nullptr) {
                (void)cudaFreeHost(slot);
                slot = nullptr;
            }
        }
        for (cudaEvent_t& event : ev_cam) {
            if (event != nullptr) {
                (void)cudaEventDestroy(event);
                event = nullptr;
            }
        }
        for (cudaEvent_t& event : ev_out) {
            if (event != nullptr) {
                (void)cudaEventDestroy(event);
                event = nullptr;
            }
        }
        for (cudaEvent_t& event : ev_up0) {
            if (event != nullptr) {
                (void)cudaEventDestroy(event);
                event = nullptr;
            }
        }
        for (cudaEvent_t& event : ev_up1) {
            if (event != nullptr) {
                (void)cudaEventDestroy(event);
                event = nullptr;
            }
        }
        for (cudaEvent_t& event : ev_demosaic) {
            if (event != nullptr) {
                (void)cudaEventDestroy(event);
                event = nullptr;
            }
        }
        if (ev_fused_begin != nullptr) {
            (void)cudaEventDestroy(ev_fused_begin);
            ev_fused_begin = nullptr;
        }
        if (ev_fused_end != nullptr) {
            (void)cudaEventDestroy(ev_fused_end);
            ev_fused_end = nullptr;
        }
        if (ev_d2h_end != nullptr) {
            (void)cudaEventDestroy(ev_d2h_end);
            ev_d2h_end = nullptr;
        }
        for (cudaStream_t& stream : streams) {
            if (stream != nullptr) {
                (void)cudaStreamDestroy(stream);
                stream = nullptr;
            }
        }
        device_ready = false;
        configured = false;
    }

    /// Select the device and cache its properties. Cheap after the first call.
    bool probeDevice(std::string* error) {
        const cudaError_t set = cudaSetDevice(gpu.device_id);
        if (set != cudaSuccess) {
            setError(error, "GpuStitchEngine: cannot select CUDA device " +
                                std::to_string(gpu.device_id) + " (" + cudaErrorText(set) + ")");
            return false;
        }
        int count = 0;
        const cudaError_t counted = cudaGetDeviceCount(&count);
        if (counted != cudaSuccess || count <= 0) {
            setError(error, "GpuStitchEngine: no CUDA device available (" +
                                cudaErrorText(counted) + ")");
            return false;
        }
        cudaDeviceProp properties{};
        const cudaError_t got = cudaGetDeviceProperties(&properties, gpu.device_id);
        if (got != cudaSuccess) {
            setError(error, "GpuStitchEngine: cudaGetDeviceProperties failed (" +
                                cudaErrorText(got) + ")");
            return false;
        }
        device_ready = true;
        return true;
    }

    // ---- resource helpers --------------------------------------------------

    static bool cudaOk(cudaError_t status, const char* what, std::string* error) {
        if (status == cudaSuccess) {
            return true;
        }
        setError(error, std::string("GpuStitchEngine: ") + what + " failed (" +
                            cudaErrorText(status) + ")");
        (void)cudaGetLastError();
        return false;
    }

    bool ensurePinnedRing(Camera& cam, std::size_t bytes, std::string* error) {
        if (cam.pin[0] != nullptr && cam.pin_bytes >= bytes && bytes > 0) {
            return true;
        }
        for (std::uint8_t*& slot : cam.pin) {
            if (slot != nullptr) {
                (void)cudaFreeHost(slot);
                slot = nullptr;
            }
        }
        cam.pin_bytes = 0;
        if (bytes == 0) {
            return true;
        }
        for (int i = 0; i < ring_slots; ++i) {
            std::uint8_t*& slot = cam.pin[i];
            const cudaError_t status = cudaHostAlloc(reinterpret_cast<void**>(&slot), bytes,
                                                     cudaHostAllocDefault);
            if (status != cudaSuccess) {
                for (std::uint8_t*& allocated : cam.pin) {
                    if (allocated != nullptr) {
                        (void)cudaFreeHost(allocated);
                        allocated = nullptr;
                    }
                }
                setError(error, "GpuStitchEngine: cudaHostAlloc(" + std::to_string(bytes) +
                                    " bytes) failed (" + cudaErrorText(status) + ")");
                (void)cudaGetLastError();
                return false;
            }
        }
        cam.pin_bytes = bytes;
        return true;
    }

    // ---- configure ---------------------------------------------------------

    bool validateConfig(std::string* error) {
        if (config.calibration_dir.empty()) {
            setError(error, "GpuStitchEngine: calibration_dir is empty");
            return false;
        }
        if (config.camera_count <= 0 || config.camera_count > gpu::kMaxCameras) {
            setError(error, "GpuStitchEngine: camera_count must be 1..8");
            return false;
        }
        if (config.out_width <= 0 || config.out_height <= 0) {
            setError(error, "GpuStitchEngine: output size must be positive");
            return false;
        }
        if (gpu.streams > 2) {
            gpu.streams = 2;  // only two camera streams are implemented
        }
        num_streams = std::max(1, std::min(gpu.streams, 2));
        use_texture = envFlag("HIKQUAD_GPU_SAMPLE_TEXTURE", true);
        use_roi = envFlag("HIKQUAD_GPU_ROI", true);
        const char* slots = std::getenv("HIKQUAD_GPU_RING_SLOTS");
        if (slots != nullptr) {
            ring_slots = std::max(1, std::min(std::atoi(slots), kMaxRingSlots));
        }
        return true;
    }

    bool build(std::string* error) {
        if (!probeDevice(error)) {
            return false;
        }
        camera_count = config.camera_count;
        out_w = config.out_width;
        out_h = config.out_height;

        // 1. Resolve the source geometry from the intrinsics, exactly like the
        //    CPU engine so both backends accept the same calibration.
        int source_width = config.source_width;
        int source_height = config.source_height;
        for (int camera = 0; camera < camera_count; ++camera) {
            const std::string path =
                (fs::path(cameraDir(config, camera)) / "intrinsics.yml").string();
            avm::Intrinsics intrinsics;
            try {
                intrinsics = avm::readIntrinsicsYml(path);
            } catch (const std::exception& e) {
                setError(error, "GpuStitchEngine: cannot read " + path + ": " + e.what());
                return false;
            }
            if (source_width == 0 && source_height == 0) {
                source_width = intrinsics.width;
                source_height = intrinsics.height;
            }
            if (intrinsics.width != source_width || intrinsics.height != source_height) {
                std::ostringstream message;
                message << "GpuStitchEngine: " << path << " is " << intrinsics.width << "x"
                        << intrinsics.height << " but frames are " << source_width << "x"
                        << source_height;
                setError(error, message.str());
                return false;
            }
        }
        if (source_width <= 0 || source_height <= 0) {
            setError(error, "GpuStitchEngine: source size could not be determined from calibration");
            return false;
        }
        src_w = source_width;
        src_h = source_height;

        const std::size_t pixels = static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h);
        const int64_t src_bytes = static_cast<int64_t>(src_w) * src_h;

        // Adaptive feather: a second, wider weight set from weight_motion.bin.
        // Missing files are not fatal: warn and keep the single rest set.
        bool adaptive_enabled = config.adaptive_feather.enabled;
        if (adaptive_enabled) {
            for (int camera = 0; camera < camera_count; ++camera) {
                const std::string alt_path = altWeightPath(config, camera);
                if (!fs::exists(alt_path)) {
                    std::fprintf(stderr,
                                 "WARN GpuStitchEngine: stitch.adaptive_feather: %s is missing; "
                                 "falling back to the single rest weight set\n",
                                 alt_path.c_str());
                    adaptive_enabled = false;
                    break;
                }
            }
        }

        cameras.resize(static_cast<std::size_t>(camera_count));
        rgb_scratch.resize(static_cast<std::size_t>(camera_count));
        InvalidWeightMapReport invalid_weights;
        cv::Mat weight_sum = cv::Mat::zeros(out_h, out_w, CV_32F);
        cv::Mat weight_sum_motion = cv::Mat::zeros(out_h, out_w, CV_32F);
        std::vector<cv::Mat> host_weights(static_cast<std::size_t>(camera_count));
        // Geometric support of each camera: 255 where its LUT coordinate lands
        // inside the source frame. The dynamic seam corridor is derived from the
        // intersection of two of these, not from the baked weight>0 band.
        std::vector<cv::Mat> host_map_masks(static_cast<std::size_t>(camera_count));
        std::vector<cv::Mat> host_motion_weights(
            adaptive_enabled ? static_cast<std::size_t>(camera_count) : 0);

        // 2. Load every LUT/weight, upload it once, derive the source ROI the
        //    maps can actually touch.
        for (int camera = 0; camera < camera_count; ++camera) {
            Camera& cam = cameras[static_cast<std::size_t>(camera)];
            const std::string root = lutRoot(config);
            const std::string dir = (fs::path(root) / ("camera_" + std::to_string(camera))).string();
            const std::string lut_path = (fs::path(dir) / "lut.bin").string();
            avm::Lut lut;
            try {
                lut = avm::readLutBin(lut_path, camera);
            } catch (const std::exception& e) {
                setError(error, "GpuStitchEngine: cannot read " + lut_path + ": " + e.what());
                return false;
            }
            if (lut.width != out_w || lut.height != out_h) {
                std::ostringstream message;
                message << "GpuStitchEngine: " << lut_path << " is " << lut.width << "x"
                        << lut.height << " but output is " << out_w << "x" << out_h;
                setError(error, message.str());
                return false;
            }
            if (lut.mapx.type() != CV_32F || lut.mapy.type() != CV_32F) {
                setError(error, "GpuStitchEngine: " + lut_path + " maps must be CV_32F");
                return false;
            }
            if (!cv::checkRange(lut.mapx) || !cv::checkRange(lut.mapy)) {
                setError(error, "GpuStitchEngine: " + lut_path + " contains non-finite coordinates");
                return false;
            }
            double min_x = 0.0;
            double max_x = 0.0;
            double min_y = 0.0;
            double max_y = 0.0;
            cv::minMaxLoc(lut.mapx, &min_x, &max_x);
            cv::minMaxLoc(lut.mapy, &min_y, &max_y);
            (void)min_x;
            (void)min_y;
            if (max_x < 0.0 || max_y < 0.0 || max_x > static_cast<double>(src_w) ||
                max_y > static_cast<double>(src_h)) {
                std::ostringstream message;
                message << "GpuStitchEngine: " << lut_path << " maps up to (" << max_x << ", "
                        << max_y << ") but source is " << src_w << "x" << src_h
                        << " (LUT was built for another resolution)";
                setError(error, message.str());
                return false;
            }

            cv::Mat& weight = host_weights[static_cast<std::size_t>(camera)];
            const std::string weight_path = (fs::path(dir) / "weight.bin").string();
            if (fs::exists(weight_path)) {
                try {
                    weight = avm::readWeightBin(weight_path, camera);
                } catch (const std::exception& e) {
                    setError(error, "GpuStitchEngine: cannot read " + weight_path + ": " +
                                        e.what());
                    return false;
                }
            } else {
                weight = weightFromLut(lut);
            }
            if (weight.size() != cv::Size(out_w, out_h)) {
                setError(error, "GpuStitchEngine: weight geometry mismatch for camera " +
                                    std::to_string(camera));
                return false;
            }
            if (weight.type() != CV_32F) {
                weight.convertTo(weight, CV_32F);
            }
            if (!cv::checkRange(weight)) {
                setError(error, "GpuStitchEngine: " + weight_path + " contains non-finite weights");
                return false;
            }
            double weight_min = 0.0;
            double weight_max = 0.0;
            cv::minMaxLoc(weight, &weight_min, &weight_max);
            if (weight_min < 0.0) {
                setError(error, "GpuStitchEngine: " + weight_path +
                                    " contains negative weights (unsupported on GPU)");
                return false;
            }
            if (config.require_normalized_weights) {
                const double total = cv::sum(weight)[0];
                if (total < 0.5 || total > 1.5) {
                    std::ostringstream message;
                    message << "GpuStitchEngine: camera " << camera << " weight sum is " << total
                            << " (expected ~1.0 per camera)";
                    setError(error, message.str());
                    return false;
                }
            }
            // Hardening: a positive weight naming an out-of-range sample would
            // be clamped to the sensor border and leak border colour into the
            // seam. Scan before the maps are quantized/ROI-limited.
            scanInvalidWeightMap(camera, lut.mapx, lut.mapy, &weight,
                                 config.allow_invalid_weight_map, &invalid_weights);
            cv::add(weight_sum, weight, weight_sum);

            if (adaptive_enabled) {
                const std::string alt_path = altWeightPath(config, camera);
                cv::Mat& alt = host_motion_weights[static_cast<std::size_t>(camera)];
                try {
                    alt = avm::readWeightBin(alt_path, camera);
                } catch (const std::exception& e) {
                    setError(error, "GpuStitchEngine: cannot read " + alt_path + ": " + e.what());
                    return false;
                }
                if (alt.size() != cv::Size(out_w, out_h)) {
                    setError(error, "GpuStitchEngine: motion weight geometry mismatch for camera " +
                                        std::to_string(camera));
                    return false;
                }
                if (alt.type() != CV_32F) {
                    alt.convertTo(alt, CV_32F);
                }
                if (!cv::checkRange(alt)) {
                    setError(error, "GpuStitchEngine: " + alt_path +
                                        " contains non-finite weights");
                    return false;
                }
                double alt_min = 0.0;
                double alt_max = 0.0;
                cv::minMaxLoc(alt, &alt_min, &alt_max);
                if (alt_min < 0.0) {
                    setError(error, "GpuStitchEngine: " + alt_path +
                                        " contains negative weights (unsupported on GPU)");
                    return false;
                }
                scanInvalidWeightMap(camera, lut.mapx, lut.mapy, &alt,
                                     config.allow_invalid_weight_map, &invalid_weights);
                cv::add(weight_sum_motion, alt, weight_sum_motion);
            }

            // Interleaved float2 map + weight upload, plus the ROI the maps use.
            std::vector<float2> map(pixels);
            int roi_min_x = std::numeric_limits<int>::max();
            int roi_min_y = std::numeric_limits<int>::max();
            int roi_max_x = std::numeric_limits<int>::min();
            int roi_max_y = std::numeric_limits<int>::min();
            cv::Mat& map_mask = host_map_masks[static_cast<std::size_t>(camera)];
            map_mask.create(out_h, out_w, CV_8U);
            for (int y = 0; y < out_h; ++y) {
                const float* mapx = lut.mapx.ptr<float>(y);
                const float* mapy = lut.mapy.ptr<float>(y);
                std::uint8_t* mask_row = map_mask.ptr<std::uint8_t>(y);
                float2* row = map.data() + static_cast<std::size_t>(y) * out_w;
                for (int x = 0; x < out_w; ++x) {
                    const float fx = mapx[x];
                    const float fy = mapy[x];
                    row[x] = make_float2(fx, fy);
                    mask_row[x] = (fx >= 0.0F && fy >= 0.0F && fx < static_cast<float>(src_w) &&
                                   fy < static_cast<float>(src_h))
                                      ? 255U
                                      : 0U;
                    if (fx >= 0.0F) {
                        const int ix = static_cast<int>(std::floor(fx));
                        const int iy = static_cast<int>(std::floor(fy));
                        roi_min_x = std::min(roi_min_x, ix);
                        roi_min_y = std::min(roi_min_y, iy);
                        roi_max_x = std::max(roi_max_x, ix);
                        roi_max_y = std::max(roi_max_y, iy);
                    }
                }
            }
            if (use_roi && roi_min_x <= roi_max_x && roi_min_y <= roi_max_y) {
                // Bilinear sampling needs one extra texel; add a second one as
                // safety margin so the CPU/GPU results can be compared exactly.
                // Even alignment: the demosaic kernel derives each 2x2 site's
                // colour from (x0,y0) parity at compile time, so both edges
                // must sit on even source coordinates. The LUT ROI box is
                // expanded by up to one pixel; the fused pass only samples the
                // pixels the maps name, so the extra margin is never visible.
                cam.x0 = std::max(0, roi_min_x - 3) & ~1;
                cam.y0 = std::max(0, roi_min_y - 3) & ~1;
                cam.x1 = std::min(src_w, ((roi_max_x + 4) + 1) & ~1);
                cam.y1 = std::min(src_h, ((roi_max_y + 4) + 1) & ~1);
            } else {
                cam.x0 = 0;
                cam.y0 = 0;
                cam.x1 = src_w;
                cam.y1 = src_h;
            }

            // The fused pass reads the map once per output pixel, so it is
            // uploaded in 1/16-pixel fixed point: half the bytes, a 0.06 px
            // quantisation error (0.02 LSB after bilinear) and still exact for
            // the "is this pixel valid" test via kMapInvalid.
            std::vector<ushort2> map_q(pixels);
            for (std::size_t i = 0; i < pixels; ++i) {
                map_q[i].x = gpu::encodeMapCoord(map[i].x);
                map_q[i].y = gpu::encodeMapCoord(map[i].y);
            }
            if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&cam.d_map), pixels * sizeof(ushort2)),
                        "cudaMalloc(map)", error)) {
                return false;
            }
            if (!cudaOk(cudaMemcpy(cam.d_map, map_q.data(), pixels * sizeof(ushort2),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy(map)", error)) {
                return false;
            }
            if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&cam.d_weight), pixels * sizeof(float)),
                        "cudaMalloc(weight)", error)) {
                return false;
            }
            if (!cudaOk(cudaMemcpy(cam.d_weight, weight.data, pixels * sizeof(float),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy(weight)", error)) {
                return false;
            }
            if (adaptive_enabled) {
                const cv::Mat& alt = host_motion_weights[static_cast<std::size_t>(camera)];
                if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&cam.d_weight_motion),
                                       pixels * sizeof(float)),
                            "cudaMalloc(weight_motion)", error)) {
                    return false;
                }
                if (!cudaOk(cudaMemcpy(cam.d_weight_motion, alt.data, pixels * sizeof(float),
                                       cudaMemcpyHostToDevice),
                            "cudaMemcpy(weight_motion)", error)) {
                    return false;
                }
            }
            if (!cudaOk(cudaMallocPitch(reinterpret_cast<void**>(&cam.d_image), &cam.image_pitch,
                                        static_cast<std::size_t>(src_w) * 4U,
                                        static_cast<std::size_t>(src_h)),
                        "cudaMallocPitch(image)", error)) {
                return false;
            }
            if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&cam.d_bayer),
                                   static_cast<std::size_t>(std::max<int64_t>(src_bytes, 1))),
                        "cudaMalloc(bayer)", error)) {
                return false;
            }
            const int roi_w = cam.x1 - cam.x0;
            const int roi_h = cam.y1 - cam.y0;
            if (!cudaOk(cudaMallocPitch(reinterpret_cast<void**>(&cam.d_bgr), &cam.bgr_pitch,
                                        static_cast<std::size_t>(std::max(src_w, 1)) * 3U,
                                        static_cast<std::size_t>(std::max(roi_h, 1))),
                        "cudaMallocPitch(bgr)", error)) {
                return false;
            }
            if (use_texture) {
                cam.texture = gpu::createImageTexture(cam.d_image, cam.image_pitch, src_w, src_h);
                if (cam.texture == 0) {
                    setError(error, "GpuStitchEngine: cudaCreateTextureObject failed for camera " +
                                        std::to_string(camera) + " (" +
                                        cudaErrorText(cudaGetLastError()) + ")");
                    return false;
                }
            }
        }

        // 2b. Hardening verdict: refusing to start is the safe default; the
        //     opt-in downgrade zeroed those weights above and renormalizes below.
        if (invalid_weights.total != 0) {
            if (!config.allow_invalid_weight_map) {
                setError(error, "GpuStitchEngine: " + describeInvalidWeightMap(invalid_weights) +
                                    ". Refusing to stitch: an out-of-range sample would be "
                                    "clamped to the sensor border and corrupt the seam. Set "
                                    "stitch.allow_invalid_weight_map=true to zero those weights "
                                    "and renormalize instead.");
                return false;
            }
            std::fprintf(stderr,
                         "WARN GpuStitchEngine: allow_invalid_weight_map: zeroed weights for %s\n",
                         describeInvalidWeightMap(invalid_weights).c_str());
        }

        // 2c. Per-camera linear-light gain table (gain.json), uploaded once.
        //     config.apply_gain=false keeps the LUT-only path (legacy parity).
        if (config.apply_gain) {
            std::string gain_error;
            if (!loadGainTables(lutRoot(config), camera_count, &gain, &gain_error)) {
                setError(error, "GpuStitchEngine: " + gain_error);
                return false;
            }
            for (int camera = 0; camera < camera_count; ++camera) {
                const CameraGain& table = gain.cameras[static_cast<std::size_t>(camera)];
                if (table.identity) {
                    continue;
                }
                Camera& cam = cameras[static_cast<std::size_t>(camera)];
                if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&cam.d_gain), 768U),
                            "cudaMalloc(gain table)", error)) {
                    return false;
                }
                if (!cudaOk(cudaMemcpy(cam.d_gain, table.data(), 768U, cudaMemcpyHostToDevice),
                            "cudaMemcpy(gain table)", error)) {
                    return false;
                }
            }
        }

        // 3. The kernel skips zero weights and does not divide when the LUT
        //    weights already sum to 1 for every output pixel.
        double sum_min = 0.0;
        double sum_max = 0.0;
        cv::minMaxLoc(weight_sum, &sum_min, &sum_max);
        const std::size_t holes = countWeightHoles(weight_sum);
        if (holes != 0) {
            std::fprintf(stderr,
                         "WARN GpuStitchEngine: %zu output pixels are not covered by any camera "
                         "(rendered black)\n",
                         holes);
        }
        if (std::fabs(sum_min - 1.0) <= 1e-4 && std::fabs(sum_max - 1.0) <= 1e-4) {
            divide_weights = false;
        } else {
            divide_weights = true;
            std::vector<float> inv(pixels);
            for (int y = 0; y < out_h; ++y) {
                const float* sums = weight_sum.ptr<float>(y);
                for (int x = 0; x < out_w; ++x) {
                    const float sum = sums[x];
                    inv[static_cast<std::size_t>(y) * out_w + x] =
                        (sum > 1e-6F) ? (1.0F / sum) : 0.0F;
                }
            }
            if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_inv_weight_sum),
                                   pixels * sizeof(float)),
                        "cudaMalloc(inv_weight_sum)", error)) {
                return false;
            }
            if (!cudaOk(cudaMemcpy(d_inv_weight_sum, inv.data(), pixels * sizeof(float),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy(inv_weight_sum)", error)) {
                return false;
            }
        }

        if (adaptive_enabled) {
            double motion_min = 0.0;
            double motion_max = 0.0;
            cv::minMaxLoc(weight_sum_motion, &motion_min, &motion_max);
            const std::size_t motion_holes = countWeightHoles(weight_sum_motion);
            if (motion_holes != 0) {
                std::fprintf(stderr,
                             "WARN GpuStitchEngine: %zu output pixels are not covered by the "
                             "adaptive motion weights (rendered black)\n",
                             motion_holes);
            }
            if (std::fabs(motion_min - 1.0) <= 1e-4 && std::fabs(motion_max - 1.0) <= 1e-4) {
                divide_weights_motion = false;
            } else {
                divide_weights_motion = true;
                std::vector<float> inv(pixels);
                for (int y = 0; y < out_h; ++y) {
                    const float* sums = weight_sum_motion.ptr<float>(y);
                    for (int x = 0; x < out_w; ++x) {
                        const float sum = sums[x];
                        inv[static_cast<std::size_t>(y) * out_w + x] =
                            (sum > 1e-6F) ? (1.0F / sum) : 0.0F;
                    }
                }
                if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_inv_weight_sum_motion),
                                       pixels * sizeof(float)),
                            "cudaMalloc(inv_weight_sum_motion)", error)) {
                    return false;
                }
                if (!cudaOk(cudaMemcpy(d_inv_weight_sum_motion, inv.data(),
                                       pixels * sizeof(float), cudaMemcpyHostToDevice),
                            "cudaMemcpy(inv_weight_sum_motion)", error)) {
                    return false;
                }
            }
        }

        // 3b. Balance the upload/demosaic streams by ROI area: the four ROIs
        // are very unequal (the first camera usually sees a small slice of the
        // stitched image), so a plain round-robin leaves one stream idle. Greedy
        // largest-first onto the least loaded stream keeps both busy.
        if (num_streams > 1) {
            std::vector<int> order(static_cast<std::size_t>(camera_count));
            for (int i = 0; i < camera_count; ++i) {
                order[static_cast<std::size_t>(i)] = i;
            }
            std::sort(order.begin(), order.end(), [this](int a, int b) {
                const Camera& ca = cameras[static_cast<std::size_t>(a)];
                const Camera& cb = cameras[static_cast<std::size_t>(b)];
                const std::int64_t area_a =
                    static_cast<std::int64_t>(ca.x1 - ca.x0) * (ca.y1 - ca.y0);
                const std::int64_t area_b =
                    static_cast<std::int64_t>(cb.x1 - cb.x0) * (cb.y1 - cb.y0);
                return area_a > area_b;
            });
            std::vector<std::int64_t> load(static_cast<std::size_t>(num_streams), 0);
            for (const int camera : order) {
                const Camera& cam = cameras[static_cast<std::size_t>(camera)];
                int best = 0;
                for (int i = 1; i < num_streams; ++i) {
                    if (load[static_cast<std::size_t>(i)] < load[static_cast<std::size_t>(best)]) {
                        best = i;
                    }
                }
                stream_index[camera] = best;
                load[static_cast<std::size_t>(best)] +=
                    static_cast<std::int64_t>(cam.x1 - cam.x0) * (cam.y1 - cam.y0);
            }
        }

        // 4. Static per-camera descriptor array consumed by the fused kernel.
        if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_cam_buffers),
                               sizeof(gpu::CameraBuffers) * static_cast<std::size_t>(camera_count)),
                    "cudaMalloc(camera table)", error)) {
            return false;
        }
        {
            cam_table.assign(static_cast<std::size_t>(camera_count), gpu::CameraBuffers{});
            for (int camera = 0; camera < camera_count; ++camera) {
                const Camera& cam = cameras[static_cast<std::size_t>(camera)];
                gpu::CameraBuffers& entry = cam_table[static_cast<std::size_t>(camera)];
                entry.map = cam.d_map;
                entry.weight = cam.d_weight;
                entry.image = cam.d_image;
                entry.image_pitch = cam.image_pitch;
                entry.texture = cam.texture;
            }
            if (!cudaOk(cudaMemcpy(d_cam_buffers, cam_table.data(),
                                   sizeof(gpu::CameraBuffers) * cam_table.size(),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy(camera table)", error)) {
                return false;
            }
        }

        // 5. Output buffers: device BGR8 + two pinned host slots.
        out_bytes = static_cast<std::size_t>(out_w) * out_h * 3U;
        if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_out), out_bytes), "cudaMalloc(output)",
                    error)) {
            return false;
        }
        for (std::uint8_t*& slot : h_out) {
            if (!cudaOk(cudaHostAlloc(reinterpret_cast<void**>(&slot), out_bytes,
                                      cudaHostAllocDefault),
                        "cudaHostAlloc(output)", error)) {
                return false;
            }
        }

        // 6. Streams and events. Per-camera completion events let the compute
        //    stream join the two upload/demosaic streams without a device sync.
        for (int i = 0; i < num_streams; ++i) {
            if (!cudaOk(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking),
                        "cudaStreamCreate", error)) {
                return false;
            }
        }
        for (int camera = 0; camera < gpu::kMaxCameras; ++camera) {
            if (!cudaOk(cudaEventCreateWithFlags(&ev_cam[camera], cudaEventDisableTiming),
                        "cudaEventCreate", error)) {
                return false;
            }
            if (!cudaOk(cudaEventCreate(&ev_up0[camera]), "cudaEventCreate", error) ||
                !cudaOk(cudaEventCreate(&ev_up1[camera]), "cudaEventCreate", error) ||
                !cudaOk(cudaEventCreate(&ev_demosaic[camera]), "cudaEventCreate", error)) {
                return false;
            }
        }
        for (cudaEvent_t& event : ev_out) {
            if (!cudaOk(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                        "cudaEventCreate", error)) {
                return false;
            }
        }
        for (cudaEvent_t* event : {&ev_fused_begin, &ev_fused_end, &ev_d2h_end}) {
            if (!cudaOk(cudaEventCreate(event), "cudaEventCreate", error)) {
                return false;
            }
        }

        if (envFlag("HIKQUAD_GPU_VERBOSE", false)) {
            cudaDeviceProp properties{};
            (void)cudaGetDeviceProperties(&properties, gpu.device_id);
            std::fprintf(stderr,
                         "GPUSTITCH: device=%s cc=%d.%d sm=%d sample=%s roi=%d streams=%d "
                         "divide=%d ring=%d src=%dx%d out=%dx%d cams=%d adaptive=%d\n",
                         properties.name, properties.major, properties.minor,
                         properties.multiProcessorCount, use_texture ? "texture" : "ldg",
                         use_roi ? 1 : 0, num_streams, divide_weights ? 1 : 0, ring_slots, src_w,
                         src_h, out_w, out_h, camera_count, adaptive_enabled ? 1 : 0);
        }
        adaptive_active = adaptive_enabled;
        gate.reset();
        if (adaptive_enabled) {
            gate = std::make_unique<MotionFeatherGate>(config.adaptive_feather);
        }

        // 7. Optional per-frame dynamic seam. Any failure here only disables
        //    the feature: configure() still succeeds on the static weights.
        if (config.dynamic_seam.enabled) {
            if (adaptive_enabled) {
                (void)dynamicSeamWarnOnce(
                    "adaptive_feather and dynamic_seam are both enabled; dynamic_seam wins and "
                    "the static rest weights are used as the base");
            }
            gpu::DynamicSeamRuntime::Params params;
            params.config = config.dynamic_seam;
            params.camera_count = camera_count;
            params.out_w = out_w;
            params.out_h = out_h;
            params.src_w = src_w;
            params.src_h = src_h;
            params.static_weights = host_weights;
            // Map support, not weight>0: the baked hard cut is already welded
            // in place, so its >0 band is only the ~feather width wide and
            // would confine the DP to a handful of pixels.
            params.valid_masks = host_map_masks;
            params.host_table = cam_table.data();
            params.device_table = d_cam_buffers;
            auto runtime = std::make_unique<gpu::DynamicSeamRuntime>();
            if (runtime->init(params)) {
                if (adaptive_enabled) {
                    gate.reset();
                    adaptive_active = false;
                }
                seam = std::move(runtime);
                std::fprintf(stderr,
                             "INFO GpuStitchEngine: dynamic_seam enabled (grid_div=%d, "
                             "corridor=%d, feather=%d, interval=%d, delay=%d)\n",
                             config.dynamic_seam.grid_div, config.dynamic_seam.corridor_px,
                             config.dynamic_seam.feather_px,
                             config.dynamic_seam.interval_frames,
                             config.dynamic_seam.delay_frames);
            } else {
                seam.reset();
            }
        }
        return true;
    }

    // ---- per-frame ---------------------------------------------------------

    bool stitch(const SyncedSet& set, cv::Mat& out_bgr, std::string* error) {
        const auto wall_begin = std::chrono::steady_clock::now();
        const bool timing = g_timing_enabled.load(std::memory_order_relaxed);
        float upload_cpu_ms = 0.0F;

        if (!configured) {
            setError(error, "GpuStitchEngine: stitch() called before configure()");
            return false;
        }
        if (static_cast<int>(set.frames.size()) != camera_count) {
            setError(error, "GpuStitchEngine: expected " + std::to_string(camera_count) +
                                " frames, got " + std::to_string(set.frames.size()));
            return false;
        }
        if (out_bgr.empty()) {
            out_bgr.create(cv::Size(out_w, out_h), CV_8UC3);
        }
        if (out_bgr.type() != CV_8UC3 || out_bgr.cols != out_w || out_bgr.rows != out_h) {
            setError(error, "GpuStitchEngine: out_bgr must be a preallocated CV_8UC3 " +
                                std::to_string(out_w) + "x" + std::to_string(out_h) + " image");
            return false;
        }

        const Frame* ordered[gpu::kMaxCameras] = {};
        for (const Frame& frame : set.frames) {
            if (frame.camera_index < 0 || frame.camera_index >= camera_count) {
                setError(error, "GpuStitchEngine: frame camera_index " +
                                    std::to_string(frame.camera_index) + " out of range");
                return false;
            }
            if (ordered[frame.camera_index] != nullptr) {
                setError(error, "GpuStitchEngine: duplicate frame for camera " +
                                    std::to_string(frame.camera_index));
                return false;
            }
            ordered[frame.camera_index] = &frame;
        }
        for (int camera = 0; camera < camera_count; ++camera) {
            const Frame* frame = ordered[camera];
            if (frame == nullptr) {
                setError(error, "GpuStitchEngine: missing frame for camera " +
                                    std::to_string(camera));
                return false;
            }
            if (frame->raw.empty()) {
                setError(error, "GpuStitchEngine: camera " + std::to_string(camera) +
                                    " has empty raw");
                return false;
            }
            if (frame->raw.cols != src_w || frame->raw.rows != src_h) {
                setError(error, "GpuStitchEngine: camera " + std::to_string(camera) + " frame is " +
                                    std::to_string(frame->raw.cols) + "x" +
                                    std::to_string(frame->raw.rows) + " but calibration expects " +
                                    std::to_string(src_w) + "x" + std::to_string(src_h));
                return false;
            }
            if (frame->raw.channels() == 1) {
                if (bayerPattern(frame->format) < 0) {
                    setError(error, "GpuStitchEngine: camera " + std::to_string(camera) +
                                        " has unsupported single-channel format " +
                                        std::string(pixelFormatName(frame->format)));
                    return false;
                }
            } else if (frame->raw.channels() == 3) {
                // BGR8 and RGB8 (converted below) are both accepted; any other
                // 3-channel layout is treated as BGR, matching the CPU engine.
            } else {
                setError(error, "GpuStitchEngine: camera " + std::to_string(camera) +
                                    " raw has unsupported channel count");
                return false;
            }
        }

        // Adaptive feather: decide the weight set before the fused launch. A
        // transition rewrites the per-camera weight pointer in the tiny host
        // table and re-uploads only that table (64 bytes/camera); the map,
        // image and texture pointers are untouched.
        if (gate && !(seam != nullptr && seam->requested())) {
            MotionSample sample;
            if (gate->update(set, &sample) && sample.valid && sample.switched) {
                const bool motion = sample.motion_active;
                for (int camera = 0; camera < camera_count; ++camera) {
                    const Camera& cam = cameras[static_cast<std::size_t>(camera)];
                    cam_table[static_cast<std::size_t>(camera)].weight =
                        motion ? cam.d_weight_motion : cam.d_weight;
                }
                if (!cudaOk(cudaMemcpy(d_cam_buffers, cam_table.data(),
                                       sizeof(gpu::CameraBuffers) * cam_table.size(),
                                       cudaMemcpyHostToDevice),
                            "cudaMemcpy(camera table switch)", error)) {
                    return false;
                }
                std::fprintf(stderr,
                             "INFO GpuStitchEngine: adaptive_feather -> %s (motion=%.5f, "
                             "threshold=%.5f, baseline=%.5f, hysteresis=%d)\n",
                             motion ? "motion" : "rest", sample.mean,
                             sample.threshold, sample.baseline,
                             config.adaptive_feather.hysteresis_frames);
            }
        }

        // Dynamic seam: apply the weights solved on a previous frame (delay=1)
        // or the synchronous solve of this frame (delay=0). The runtime owns
        // the camera-table switch and re-uploads only the changed bands.
        if (seam != nullptr && seam->ready()) {
            (void)seam->beginFrame(streams[0]);
        }

        (void)cudaGetLastError();  // clear any stale status from a previous frame

        for (int camera = 0; camera < camera_count; ++camera) {
            Camera& cam = cameras[static_cast<std::size_t>(camera)];
            const Frame& frame = *ordered[camera];
            cudaStream_t stream = streams[stream_index[camera]];
            const bool is_bayer = frame.raw.channels() == 1;
            const cv::Mat* source = &frame.raw;
            if (!is_bayer && frame.format == PixelFormat::RGB8) {
                cv::cvtColor(frame.raw, rgb_scratch[static_cast<std::size_t>(camera)],
                             cv::COLOR_RGB2BGR);
                source = &rgb_scratch[static_cast<std::size_t>(camera)];
            }
            const int roi_w = cam.x1 - cam.x0;
            const int roi_h = cam.y1 - cam.y0;
            if (roi_w <= 0 || roi_h <= 0) {
                setError(error, "GpuStitchEngine: empty ROI for camera " +
                                    std::to_string(camera));
                return false;
            }
            const std::size_t src_step = source->step[0];
            const std::uint8_t* src_base = source->data;
            if (src_base == nullptr) {
                setError(error, "GpuStitchEngine: camera " + std::to_string(camera) +
                                    " has null pixel data");
                return false;
            }
            if (src_base == cam.last_input) {
                // cached probe result
            } else {
                cam.last_pinned = hostPointerIsPinned(src_base);
                cam.last_input = src_base;
            }
            const bool pinned = cam.last_pinned && gpu.use_pinned_host;

            if (timing) {
                (void)cudaEventRecord(ev_up0[camera], stream);
            }
            cudaError_t status = cudaSuccess;
            if (is_bayer) {
                // A narrow (roi_w byte) strided 2D copy is throttled by the copy
                // engine on this platform (~4 GB/s measured). Bayer source rows
                // are 1 byte/pixel, so upload the full-width row band that
                // contains the ROI instead: contiguous bytes when src_step ==
                // src_w, otherwise one full-width row per line.
                const std::size_t band_pitch = static_cast<std::size_t>(src_w);
                const std::size_t band_bytes = band_pitch * static_cast<std::size_t>(roi_h);
                std::uint8_t* band_dst = cam.d_bayer + band_pitch * static_cast<std::size_t>(cam.y0);
                const std::uint8_t* band_src =
                    src_base + static_cast<std::size_t>(cam.y0) * src_step;
                const bool contiguous = src_step == band_pitch;
                const auto copy_band = [&](const std::uint8_t* host, std::size_t host_pitch) {
                    if (contiguous && host_pitch == band_pitch) {
                        return cudaMemcpyAsync(band_dst, host, band_bytes,
                                               cudaMemcpyHostToDevice, stream);
                    }
                    return cudaMemcpy2DAsync(band_dst, band_pitch, host, host_pitch, band_pitch,
                                             static_cast<std::size_t>(roi_h),
                                             cudaMemcpyHostToDevice, stream);
                };
                if (pinned) {
                    status = copy_band(band_src, src_step);
                } else {
                    if (!ensurePinnedRing(cam, band_bytes, error)) {
                        return false;
                    }
                    std::uint8_t* ring = cam.pin[ring_slot % ring_slots];
                    const auto copy_begin = std::chrono::steady_clock::now();
                    for (int y = 0; y < roi_h; ++y) {
                        std::memcpy(ring + static_cast<std::size_t>(y) * band_pitch,
                                    band_src + static_cast<std::size_t>(y) * src_step, band_pitch);
                    }
                    upload_cpu_ms += std::chrono::duration<float, std::milli>(
                                         std::chrono::steady_clock::now() - copy_begin)
                                         .count();
                    status = copy_band(ring, band_pitch);
                }
                if (!cudaOk(status, "cudaMemcpy(bayer band)", error)) {
                    return false;
                }
                if (timing) {
                    (void)cudaEventRecord(ev_up1[camera], stream);
                }
                status = gpu::launchDemosaic(
                    cam.d_bayer, src_w, src_h, static_cast<std::size_t>(src_w), cam.d_image,
                    cam.image_pitch, cam.x0, cam.y0, roi_w, roi_h,
                    bayerPattern(frame.format), cam.d_gain, stream);
                if (!cudaOk(status, "demosaic kernel", error)) {
                    return false;
                }
                if (timing) {
                    (void)cudaEventRecord(ev_demosaic[camera], stream);
                }
                if (camera == 0 && debug_dump_image && !debug_dumped) {
                    debug_dumped = true;
                    (void)cudaStreamSynchronize(stream);
                    std::vector<std::uint8_t> host_image(
                        static_cast<std::size_t>(cam.image_pitch) * src_h);
                    (void)cudaMemcpy2D(host_image.data(), cam.image_pitch, cam.d_image,
                                       cam.image_pitch, static_cast<std::size_t>(src_w) * 4U,
                                       static_cast<std::size_t>(src_h), cudaMemcpyDeviceToHost);
                    cv::Mat rgba(src_h, src_w, CV_8UC4, host_image.data(), cam.image_pitch);
                    cv::Mat bgr;
                    cv::cvtColor(rgba, bgr, cv::COLOR_BGRA2BGR);
                    (void)cv::imwrite(debug_dump_image, bgr);
                    if (std::getenv("HIKQUAD_GPU_VERBOSE") != nullptr) {
                        std::printf("GPUSTITCH: dumped d_image to %s\n", debug_dump_image);
                    }
                }
            } else {
                // A BGR8 row is 3 bytes/texel, so it cannot be copied straight
                // into the 4-byte-texel texture buffer. The staging buffer holds
                // the full-width row band of the ROI (same reason as the Bayer
                // path: narrow strided copies are slow); a kernel expands the ROI
                // into BGRx at the absolute source offset.
                const std::size_t band_pitch = static_cast<std::size_t>(src_w) * 3U;
                const std::size_t band_bytes = band_pitch * static_cast<std::size_t>(roi_h);
                const std::uint8_t* band_src =
                    src_base + static_cast<std::size_t>(cam.y0) * src_step;
                const bool contiguous = src_step == band_pitch;
                // cudaMallocPitch pads the staging rows, so the contiguous fast
                // path is only valid when the padded pitch equals the band pitch
                // (true for 3072-wide frames, false for arbitrary sizes).
                const bool rows_packed = cam.bgr_pitch == band_pitch;
                const auto copy_band = [&](const std::uint8_t* host, std::size_t host_pitch) {
                    if (contiguous && rows_packed && host_pitch == band_pitch) {
                        return cudaMemcpyAsync(cam.d_bgr, host, band_bytes,
                                               cudaMemcpyHostToDevice, stream);
                    }
                    return cudaMemcpy2DAsync(cam.d_bgr, cam.bgr_pitch, host, host_pitch, band_pitch,
                                             static_cast<std::size_t>(roi_h),
                                             cudaMemcpyHostToDevice, stream);
                };
                if (pinned) {
                    status = copy_band(band_src, src_step);
                } else {
                    if (!ensurePinnedRing(cam, band_bytes, error)) {
                        return false;
                    }
                    std::uint8_t* ring = cam.pin[ring_slot % ring_slots];
                    const auto copy_begin = std::chrono::steady_clock::now();
                    for (int y = 0; y < roi_h; ++y) {
                        std::memcpy(ring + static_cast<std::size_t>(y) * band_pitch,
                                    band_src + static_cast<std::size_t>(y) * src_step, band_pitch);
                    }
                    upload_cpu_ms += std::chrono::duration<float, std::milli>(
                                         std::chrono::steady_clock::now() - copy_begin)
                                         .count();
                    status = copy_band(ring, band_pitch);
                }
                if (!cudaOk(status, "cudaMemcpy(bgr band)", error)) {
                    return false;
                }
                if (timing) {
                    (void)cudaEventRecord(ev_up1[camera], stream);
                }
                status = gpu::launchBgrToBgrx(cam.d_bgr, cam.bgr_pitch, cam.d_image,
                                              cam.image_pitch, cam.x0, cam.y0, roi_w, roi_h,
                                              cam.x0, cam.d_gain, stream);
                if (!cudaOk(status, "bgr->bgrx kernel", error)) {
                    return false;
                }
                if (timing) {
                    (void)cudaEventRecord(ev_demosaic[camera], stream);
                }
                if (camera == 0 && debug_dump_image && !debug_dumped) {
                    debug_dumped = true;
                    (void)cudaStreamSynchronize(stream);
                    std::vector<std::uint8_t> host_image(
                        static_cast<std::size_t>(cam.image_pitch) * src_h);
                    (void)cudaMemcpy2D(host_image.data(), cam.image_pitch, cam.d_image,
                                       cam.image_pitch, static_cast<std::size_t>(src_w) * 4U,
                                       static_cast<std::size_t>(src_h), cudaMemcpyDeviceToHost);
                    cv::Mat rgba(src_h, src_w, CV_8UC4, host_image.data(), cam.image_pitch);
                    cv::Mat bgr;
                    cv::cvtColor(rgba, bgr, cv::COLOR_BGRA2BGR);
                    (void)cv::imwrite(debug_dump_image, bgr);
                    if (std::getenv("HIKQUAD_GPU_VERBOSE") != nullptr) {
                        std::printf("GPUSTITCH: dumped d_image to %s\n", debug_dump_image);
                    }
                }
            }
            status = cudaEventRecord(ev_cam[camera], stream);
            if (!cudaOk(status, "cudaEventRecord(camera)", error)) {
                return false;
            }
        }
        ring_slot = (ring_slot + 1) % ring_slots;

        cudaStream_t compute = streams[0];
        if (seam != nullptr && seam->ready()) {
            seam->afterImages(static_cast<int>(frame_index), compute, ev_cam);
        }
        ++frame_index;
        for (int camera = 0; camera < camera_count; ++camera) {
            const cudaError_t status = cudaStreamWaitEvent(compute, ev_cam[camera], 0);
            if (!cudaOk(status, "cudaStreamWaitEvent", error)) {
                return false;
            }
        }
        if (timing) {
            (void)cudaEventRecord(ev_fused_begin, compute);
        }
        const bool motion_weights_active = gate != nullptr && gate->motionActive();
        const float* inv = motion_weights_active
                               ? (divide_weights_motion ? d_inv_weight_sum_motion : nullptr)
                               : (divide_weights ? d_inv_weight_sum : nullptr);
        cudaError_t status = gpu::launchFusedRemapBlend(
            d_cam_buffers, camera_count, out_w, out_h, src_w, src_h, use_texture, inv, d_out,
            compute);
        if (!cudaOk(status, "fused remap+blend kernel", error)) {
            return false;
        }
        if (timing) {
            (void)cudaEventRecord(ev_fused_end, compute);
        }
        const int slot = out_slot;
        status = cudaMemcpyAsync(h_out[slot], d_out, out_bytes, cudaMemcpyDeviceToHost, compute);
        if (!cudaOk(status, "cudaMemcpyAsync(output)", error)) {
            return false;
        }
        if (timing) {
            (void)cudaEventRecord(ev_d2h_end, compute);
        }
        status = cudaEventRecord(ev_out[slot], compute);
        if (!cudaOk(status, "cudaEventRecord(output)", error)) {
            return false;
        }
        status = cudaEventSynchronize(ev_out[slot]);
        if (!cudaOk(status, "cudaEventSynchronize(output)", error)) {
            return false;
        }
        out_slot = (out_slot + 1) % 2;

        if (out_bgr.isContinuous()) {
            std::memcpy(out_bgr.data, h_out[slot], out_bytes);
        } else {
            const std::size_t row = static_cast<std::size_t>(out_w) * 3U;
            for (int y = 0; y < out_h; ++y) {
                std::memcpy(out_bgr.ptr<std::uint8_t>(y), h_out[slot] + row * y, row);
            }
        }

        if (timing) {
            gpu::GpuStageTimers timers{};
            timers.valid = true;
            for (int camera = 0; camera < camera_count; ++camera) {
                float stage = 0.0F;
                if (cudaEventElapsedTime(&stage, ev_up0[camera], ev_up1[camera]) == cudaSuccess) {
                    timers.h2d_ms += stage;
                }
                stage = 0.0F;
                if (cudaEventElapsedTime(&stage, ev_up1[camera], ev_demosaic[camera]) ==
                    cudaSuccess) {
                    timers.demosaic_ms += stage;
                }
            }
            (void)cudaEventElapsedTime(&timers.fused_ms, ev_fused_begin, ev_fused_end);
            (void)cudaEventElapsedTime(&timers.d2h_ms, ev_fused_end, ev_d2h_end);
            const auto wall_end = std::chrono::steady_clock::now();
            timers.total_ms =
                std::chrono::duration<float, std::milli>(wall_end - wall_begin).count();
            timers.upload_cpu_ms = upload_cpu_ms;
            if (seam != nullptr && seam->ready()) {
                const gpu::SeamStageTimers& stages = seam->lastTimers();
                timers.seam_active = stages.solved;
                timers.seam_downsample_ms = stages.downsample_ms;
                timers.seam_energy_ms = stages.energy_ms;
                timers.seam_dp_ms = stages.dp_ms;
                timers.seam_smooth_ms = stages.smooth_ms;
                timers.seam_weight_ms = stages.weight_write_ms;
                timers.seam_upload_ms = stages.upload_ms;
                timers.seam_wait_ms = stages.wait_ms;
            }
            g_last_timers = timers;
        }
        return true;
    }
};

namespace {

/// Process-wide probe used by gpuStitchAvailable(): the answer only depends on
/// the driver/device being present, not on the per-call GpuStitchConfig.
struct ProbeResult {
    bool ok = false;
    std::string reason = "GPU stitch backend was not built";
};

ProbeResult probeDevice(int device_id) {
    ProbeResult result;
    const cudaError_t set = cudaSetDevice(device_id);
    if (set != cudaSuccess) {
        result.reason = std::string("cannot select CUDA device ") + std::to_string(device_id) +
                        " (" + cudaErrorText(set) + ")";
        (void)cudaGetLastError();
        return result;
    }
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count <= 0) {
        result.reason = std::string("no CUDA device available (") + cudaErrorText(status) + ")";
        (void)cudaGetLastError();
        return result;
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device_id) != cudaSuccess) {
        result.reason = "cudaGetDeviceProperties failed";
        (void)cudaGetLastError();
        return result;
    }
    result.ok = true;
    result.reason.clear();
    return result;
}

ProbeResult& defaultProbe() {
    static ProbeResult cached = probeDevice(0);
    return cached;
}

std::string& lastFailureReason() {
    static std::string reason;
    return reason;
}

}  // namespace

GpuStitchEngine::GpuStitchEngine(const GpuStitchConfig& config)
    : impl_(std::make_unique<Impl>(config)) {
    impl_->device_ready = probeDevice(config.device_id).ok;
}

GpuStitchEngine::~GpuStitchEngine() { impl_->release(); }

std::string GpuStitchEngine::name() const { return "gpu"; }

bool GpuStitchEngine::available() const { return impl_->device_ready; }

bool GpuStitchEngine::configure(const StitchConfig& config, std::string* error) {
    Impl& state = *impl_;
    state.configured = false;
    state.release();
    state.debug_dump_image = std::getenv("HIKQUAD_GPU_DUMP_IMAGE");
    state.debug_dumped = false;
    state.config = config;
    if (!state.validateConfig(error)) {
        return false;
    }
    std::string detail;
    if (!state.build(&detail)) {
        state.release();
        setError(error, detail);
        return false;
    }
    state.configured = true;
    return true;
}

bool GpuStitchEngine::stitch(const SyncedSet& set, cv::Mat& out_bgr, std::string* error) {
    return impl_->stitch(set, out_bgr, error);
}

bool gpuStitchAvailable() noexcept { return defaultProbe().ok; }

std::string gpuStitchUnavailableReason() {
    if (defaultProbe().ok) {
        return {};
    }
    if (!lastFailureReason().empty()) {
        return lastFailureReason();
    }
    return defaultProbe().reason;
}

std::unique_ptr<StitchEngine> createGpuStitchEngine(const GpuStitchConfig& config) {
    const ProbeResult probe = probeDevice(config.device_id);
    if (!probe.ok) {
        lastFailureReason() = probe.reason;
        return nullptr;
    }
    return std::make_unique<GpuStitchEngine>(config);
}

}  // namespace avm
