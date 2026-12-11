// Minimal dependency-free JSON reader used by the standalone AVM seam tools.
//
// The packaged project must build without the live pipeline's hand-rolled
// config parser and without a third-party JSON library, but the config files
// are plain JSON, so a ~250 line recursive-descent parser is enough. It
// implements exactly the JSON subset the configs use (objects, arrays,
// strings with the standard escapes, numbers, true/false/null) and rejects
// trailing garbage so a typo cannot be silently ignored.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace avm {
namespace json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Value> array;
    std::vector<std::pair<std::string, Value>> object;

    bool isNull() const { return type == Type::Null; }
    bool isBool() const { return type == Type::Bool; }
    bool isNumber() const { return type == Type::Number; }
    bool isString() const { return type == Type::String; }
    bool isArray() const { return type == Type::Array; }
    bool isObject() const { return type == Type::Object; }

    /// Object member, or nullptr when this is not an object / key is absent.
    const Value* find(const std::string& key) const;
};

/// Parse `text`. On failure returns a Null value and fills `error` with the
/// byte offset and reason. `source` only appears in messages.
Value parse(const std::string& text, std::string* error);
Value parseFile(const std::string& path, std::string* error);

// Typed helpers used by the config loader. All of them fall back to `fallback`
// when the member is absent or has the wrong type, and append a `WARN` line to
// stderr when a present member has the wrong type (typos must be visible).
const Value* member(const Value& object, const char* key);
bool getBool(const Value& object, const char* key, bool fallback);
double getNumber(const Value& object, const char* key, double fallback);
int getInt(const Value& object, const char* key, int fallback);
std::string getString(const Value& object, const char* key, const std::string& fallback);

}  // namespace json
}  // namespace avm
