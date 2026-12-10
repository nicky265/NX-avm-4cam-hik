#include "hikquad/live/gain.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hikquad::live {
namespace {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Minimal JSON reader.
//
// The offline optimizer writes JSON `null` values (`"flat_field": null`), which
// OpenCV 4.8's JSON parser rejects outright, so this module carries its own
// small reader. It supports the whole JSON surface the schema can use and is
// deliberately strict: anything unparsable is an error, never a silent 1.0.
// ---------------------------------------------------------------------------

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> members;

    const JsonValue* member(const char* key) const {
        if (type != Type::Object) {
            return nullptr;
        }
        for (const auto& entry : members) {
            if (entry.first == key) {
                return &entry.second;
            }
        }
        return nullptr;
    }
};

class JsonReader {
public:
    JsonReader(const std::string& text, std::string* error) : text_(text), error_(error) {}

    bool readDocument(JsonValue* out) {
        skipSpace();
        if (!readValue(out, 0)) {
            return false;
        }
        skipSpace();
        if (pos_ != text_.size()) {
            return fail("trailing characters after the JSON value");
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 32;

    bool fail(const std::string& message) {
        if (error_ != nullptr && error_->empty()) {
            std::ostringstream stream;
            stream << "JSON parse error at byte " << pos_ << ": " << message;
            *error_ = stream.str();
        }
        return false;
    }

    void skipSpace() {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool consume(char expected) {
        if (pos_ >= text_.size() || text_[pos_] != expected) {
            return fail(std::string("expected '") + expected + "'");
        }
        ++pos_;
        return true;
    }

    bool readValue(JsonValue* out, int depth) {
        if (depth > kMaxDepth) {
            return fail("nesting is too deep");
        }
        skipSpace();
        if (pos_ >= text_.size()) {
            return fail("unexpected end of input");
        }
        const char c = text_[pos_];
        if (c == '{') {
            return readObject(out, depth);
        }
        if (c == '[') {
            return readArray(out, depth);
        }
        if (c == '"') {
            out->type = JsonValue::Type::String;
            return readString(&out->text);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return readNumber(out);
        }
        if (text_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out->type = JsonValue::Type::Bool;
            out->boolean = true;
            return true;
        }
        if (text_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out->type = JsonValue::Type::Bool;
            out->boolean = false;
            return true;
        }
        if (text_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out->type = JsonValue::Type::Null;
            return true;
        }
        return fail("unrecognised value");
    }

    bool readObject(JsonValue* out, int depth) {
        out->type = JsonValue::Type::Object;
        if (!consume('{')) {
            return false;
        }
        skipSpace();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skipSpace();
            std::string key;
            if (!readString(&key)) {
                return false;
            }
            skipSpace();
            if (!consume(':')) {
                return false;
            }
            JsonValue value;
            if (!readValue(&value, depth + 1)) {
                return false;
            }
            out->members.emplace_back(std::move(key), std::move(value));
            skipSpace();
            if (pos_ < text_.size() && text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            return consume('}');
        }
    }

    bool readArray(JsonValue* out, int depth) {
        out->type = JsonValue::Type::Array;
        if (!consume('[')) {
            return false;
        }
        skipSpace();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            JsonValue value;
            if (!readValue(&value, depth + 1)) {
                return false;
            }
            out->array.push_back(std::move(value));
            skipSpace();
            if (pos_ < text_.size() && text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            return consume(']');
        }
    }

    bool readString(std::string* out) {
        if (!consume('"')) {
            return false;
        }
        out->clear();
        while (pos_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c != '\\') {
                out->push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= text_.size()) {
                return fail("unterminated escape sequence");
            }
            const char escape = text_[pos_++];
            switch (escape) {
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    unsigned int code = 0;
                    if (!readHex4(&code)) {
                        return false;
                    }
                    // Surrogate pair: combine when the low half follows.
                    if (code >= 0xD800 && code <= 0xDBFF && pos_ + 1 < text_.size() &&
                        text_[pos_] == '\\' && text_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        unsigned int low = 0;
                        if (!readHex4(&low)) {
                            return false;
                        }
                        if (low >= 0xDC00 && low <= 0xDFFF) {
                            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                        } else {
                            return fail("malformed surrogate pair");
                        }
                    }
                    appendUtf8(code, out);
                    break;
                }
                default:
                    return fail("unknown escape sequence");
            }
        }
        return fail("unterminated string");
    }

    bool readHex4(unsigned int* out) {
        if (pos_ + 4 > text_.size()) {
            return fail("truncated \\u escape");
        }
        unsigned int value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            value <<= 4U;
            if (c >= '0' && c <= '9') {
                value |= static_cast<unsigned int>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<unsigned int>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<unsigned int>(c - 'A' + 10);
            } else {
                return fail("bad hex digit in \\u escape");
            }
        }
        *out = value;
        return true;
    }

    static void appendUtf8(unsigned int code, std::string* out) {
        if (code <= 0x7FU) {
            out->push_back(static_cast<char>(code));
        } else if (code <= 0x7FFU) {
            out->push_back(static_cast<char>(0xC0U | (code >> 6U)));
            out->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
        } else if (code <= 0xFFFFU) {
            out->push_back(static_cast<char>(0xE0U | (code >> 12U)));
            out->push_back(static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)));
            out->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
        } else {
            out->push_back(static_cast<char>(0xF0U | (code >> 18U)));
            out->push_back(static_cast<char>(0x80U | ((code >> 12U) & 0x3FU)));
            out->push_back(static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)));
            out->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
        }
    }

    bool readNumber(JsonValue* out) {
        const std::size_t begin = pos_;
        if (pos_ < text_.size() && text_[pos_] == '-') {
            ++pos_;
        }
        while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
            ++pos_;
        }
        if (pos_ < text_.size() && text_[pos_] == '.') {
            ++pos_;
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) {
                ++pos_;
            }
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ == begin) {
            return fail("expected a number");
        }
        const std::string token = text_.substr(begin, pos_ - begin);
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (end == nullptr || *end != '\0') {
            return fail("malformed number '" + token + "'");
        }
        out->type = JsonValue::Type::Number;
        out->number = value;
        return true;
    }

    const std::string& text_;
    std::string* error_ = nullptr;
    std::size_t pos_ = 0;
};

bool readJsonFile(const std::string& path, JsonValue* out, std::string* error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        if (error != nullptr) {
            *error = "cannot open " + path;
        }
        return false;
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    const std::string text = buffer.str();
    JsonReader reader(text, error);
    if (!reader.readDocument(out)) {
        if (error != nullptr) {
            *error = path + ": " + *error;
        }
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// gain.json field extraction
// ---------------------------------------------------------------------------

bool readOptionalNumber(const JsonValue& object, const char* key, const std::string& path,
                        bool* present, double* out, std::string* error) {
    *present = false;
    const JsonValue* value = object.member(key);
    if (value == nullptr || value->type == JsonValue::Type::Null) {
        return true;
    }
    if (value->type != JsonValue::Type::Number) {
        if (error != nullptr) {
            *error = path + ": '" + key + "' must be a number";
        }
        return false;
    }
    *present = true;
    *out = value->number;
    return true;
}

/// `gain_bgr_linear` is an array of exactly three numbers in B, G, R order.
bool readOptionalBgr(const JsonValue& object, const std::string& path, bool* present,
                     double bgr[3], std::string* error) {
    *present = false;
    const JsonValue* value = object.member("gain_bgr_linear");
    if (value == nullptr || value->type == JsonValue::Type::Null) {
        return true;
    }
    if (value->type != JsonValue::Type::Array || value->array.size() != 3) {
        if (error != nullptr) {
            *error = path + ": 'gain_bgr_linear' must be an array of 3 numbers (B, G, R)";
        }
        return false;
    }
    for (std::size_t i = 0; i < 3; ++i) {
        if (value->array[i].type != JsonValue::Type::Number) {
            if (error != nullptr) {
                *error = path + ": 'gain_bgr_linear' entries must be numbers";
            }
            return false;
        }
        bgr[i] = value->array[i].number;
    }
    *present = true;
    return true;
}

/// Locate the entry for `camera` inside one document.
///
/// Accepted shapes:
///   * `{"per_camera": [{"camera": k, ...}, ...], ...}`  (the spec's schema)
///   * a bare entry object `{"gain_luma_linear": ..., "gain_bgr_linear": [...]}`
///     (what a per-camera `camera_k/gain.json` may contain)
const JsonValue* findCameraEntry(const JsonValue& document, int camera) {
    if (document.type != JsonValue::Type::Object) {
        return nullptr;
    }
    const JsonValue* per_camera = document.member("per_camera");
    if (per_camera != nullptr && per_camera->type == JsonValue::Type::Array) {
        const JsonValue* fallback = nullptr;
        for (const JsonValue& entry : per_camera->array) {
            if (entry.type != JsonValue::Type::Object) {
                continue;
            }
            const JsonValue* index = entry.member("camera");
            if (index != nullptr && index->type == JsonValue::Type::Number &&
                static_cast<int>(index->number) == camera) {
                return &entry;
            }
            if (fallback == nullptr) {
                fallback = &entry;
            }
        }
        // A per-camera file that only carries its own entry (no "camera" key).
        if (per_camera->array.size() == 1) {
            return fallback;
        }
        return nullptr;
    }
    if (document.member("gain_luma_linear") != nullptr ||
        document.member("gain_bgr_linear") != nullptr) {
        return &document;
    }
    return nullptr;
}

bool validateGains(double luma, const double bgr[3], const std::string& where,
                   std::string* error) {
    const double values[4] = {luma, bgr[0], bgr[1], bgr[2]};
    const char* names[4] = {"gain_luma_linear", "gain_bgr_linear[0] (B)",
                            "gain_bgr_linear[1] (G)", "gain_bgr_linear[2] (R)"};
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(values[i])) {
            if (error != nullptr) {
                *error = where + ": " + names[i] + " is not finite";
            }
            return false;
        }
        if (!(values[i] > 0.0)) {
            if (error != nullptr) {
                *error = where + ": " + names[i] + " must be > 0 (got " +
                         std::to_string(values[i]) + ")";
            }
            return false;
        }
    }
    return true;
}

}  // namespace

double gainSrgbToLinear(double srgb) noexcept {
    if (srgb <= 0.0) {
        return 0.0;
    }
    if (srgb <= 0.04045) {
        return srgb / 12.92;
    }
    return std::pow((srgb + 0.055) / 1.055, 2.4);
}

double gainLinearToSrgb(double linear) noexcept {
    if (linear <= 0.0) {
        return 0.0;
    }
    if (linear <= 0.0031308) {
        return 12.92 * linear;
    }
    return 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
}

std::uint8_t gainTableEntry(double g, int value) noexcept {
    const int clamped = value < 0 ? 0 : (value > 255 ? 255 : value);
    const double linear = gainSrgbToLinear(static_cast<double>(clamped) / 255.0);
    const double gained = g * linear;
    const double bounded = gained < 0.0 ? 0.0 : (gained > 1.0 ? 1.0 : gained);
    const double srgb = gainLinearToSrgb(bounded);
    const long rounded = std::lround(srgb * 255.0);
    if (rounded < 0) {
        return 0;
    }
    if (rounded > 255) {
        return 255;
    }
    return static_cast<std::uint8_t>(rounded);
}

bool loadGainTables(const std::string& lut_root, int camera_count, GainTables* tables,
                    std::string* error) {
    if (tables == nullptr) {
        return true;
    }
    *tables = GainTables{};
    if (camera_count < 0 || camera_count > kMaxGainCameras) {
        if (error != nullptr) {
            *error = "gain: camera_count must be 0.." + std::to_string(kMaxGainCameras);
        }
        return false;
    }
    tables->count = camera_count;

    // Identity tables first: an absent gain.json keeps the previous behaviour
    // bit for bit.
    for (int camera = 0; camera < camera_count; ++camera) {
        CameraGain& gain = tables->cameras[camera];
        gain = CameraGain{};
        for (int channel = 0; channel < 3; ++channel) {
            for (int value = 0; value < 256; ++value) {
                gain.table[channel][value] = static_cast<std::uint8_t>(value);
            }
        }
        gain.identity = true;
        gain.configured = false;
        gain.luma = 1.0;
        gain.bgr[0] = gain.bgr[1] = gain.bgr[2] = 1.0;
    }

    if (lut_root.empty()) {
        std::fprintf(stderr, "GAIN: no LUT root configured; identity gains\n");
        return true;
    }
    std::error_code ec;
    if (!fs::exists(lut_root, ec)) {
        std::fprintf(stderr, "GAIN: %s does not exist; identity gains\n", lut_root.c_str());
        return true;
    }

    // Optional root-level document holding every camera's entry.
    JsonValue root_document;
    bool have_root = false;
    const std::string root_path = (fs::path(lut_root) / "gain.json").string();
    if (fs::exists(root_path, ec)) {
        std::string detail;
        if (!readJsonFile(root_path, &root_document, &detail)) {
            if (error != nullptr) {
                *error = "gain: " + detail;
            }
            return false;
        }
        have_root = true;
        tables->found = true;
    }

    for (int camera = 0; camera < camera_count; ++camera) {
        CameraGain& gain = tables->cameras[camera];
        const std::string camera_path =
            (fs::path(lut_root) / ("camera_" + std::to_string(camera)) / "gain.json").string();

        JsonValue camera_document;
        const JsonValue* entry = nullptr;
        std::string where = camera_path;
        if (fs::exists(camera_path, ec)) {
            std::string detail;
            if (!readJsonFile(camera_path, &camera_document, &detail)) {
                if (error != nullptr) {
                    *error = "gain: " + detail;
                }
                return false;
            }
            tables->found = true;
            entry = findCameraEntry(camera_document, camera);
            if (entry == nullptr) {
                if (error != nullptr) {
                    *error = "gain: " + camera_path + " has no entry for camera " +
                             std::to_string(camera) + " (expected a 'per_camera' array with " +
                             "that camera index, or a bare gain object)";
                }
                return false;
            }
        } else if (have_root) {
            entry = findCameraEntry(root_document, camera);
            where = root_path;
        }
        if (entry == nullptr) {
            continue;  // identity for this camera
        }

        double luma = 1.0;
        double bgr[3] = {1.0, 1.0, 1.0};
        bool has_luma = false;
        bool has_bgr = false;
        if (!readOptionalNumber(*entry, "gain_luma_linear", where, &has_luma, &luma, error)) {
            return false;
        }
        if (!readOptionalBgr(*entry, where, &has_bgr, bgr, error)) {
            return false;
        }
        if (!validateGains(luma, bgr, where, error)) {
            return false;
        }

        gain.luma = luma;
        gain.bgr[0] = bgr[0];
        gain.bgr[1] = bgr[1];
        gain.bgr[2] = bgr[2];
        bool identity = true;
        for (int channel = 0; channel < 3; ++channel) {
            for (int value = 0; value < 256; ++value) {
                const std::uint8_t mapped = gainTableEntry(bgr[channel], value);
                gain.table[channel][value] = mapped;
                if (mapped != static_cast<std::uint8_t>(value)) {
                    identity = false;
                }
            }
        }
        gain.configured = true;
        gain.identity = identity;
        if (!identity) {
            tables->any = true;
        }
    }

    if (!tables->found) {
        std::fprintf(stderr, "GAIN: no gain.json under %s; identity gains (1.000)\n",
                     lut_root.c_str());
        return true;
    }
    for (int camera = 0; camera < camera_count; ++camera) {
        const CameraGain& gain = tables->cameras[camera];
        std::fprintf(stderr,
                     "GAIN: camera %d gain_luma=%.3f gain_bgr=(B %.3f, G %.3f, R %.3f) "
                     "source=%s\n",
                     camera, gain.luma, gain.bgr[0], gain.bgr[1], gain.bgr[2],
                     gain.configured ? (gain.identity ? "identity" : "gain.json") : "absent");
    }
    return true;
}

}  // namespace hikquad::live
