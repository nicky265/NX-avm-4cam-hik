// Internal diagnostics for the persistent capture threads (dir01).
//
// The public live interface (include/hikquad/live/*.hpp) is frozen, so counter
// snapshots are exposed through this internal header instead. Only the capture
// bench and the capture tests include it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hikquad::live {
class FrameSource;
namespace capture {

struct ChannelDiagnostics {
    int camera_index = -1;
    std::string serial;
    std::uint64_t frames = 0;        ///< frames published to the ring
    std::uint64_t incomplete = 0;    ///< truncated USB3 frames dropped
    std::uint64_t timeouts = 0;      ///< grab timeouts (no frame within 150 ms)
    std::uint64_t grab_errors = 0;   ///< exceptions/SDK errors that forced a reconnect
    std::uint64_t reconnects = 0;    ///< successful re-opens
    std::uint64_t watchdog_reconnects = 0;  ///< soft reconnects forced by the watchdog
    std::uint64_t incomplete_run = 0;       ///< current consecutive truncated frames
    std::uint64_t last_transport = 0;       ///< transport bytes of the last truncated frame
    std::uint64_t last_expected = 0;        ///< expected bytes of the last truncated frame
    double tick_hz = 0.0;
    bool open = false;
    bool failed = false;
    std::string last_error;
};

/// Snapshot of every capture channel. Returns false if `source` is not a
/// CameraFrameSource.
bool snapshotCameraChannels(const FrameSource& source,
                            std::vector<ChannelDiagnostics>* out);

}  // namespace capture
}  // namespace hikquad::live
