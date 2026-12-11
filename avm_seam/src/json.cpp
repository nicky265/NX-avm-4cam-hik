#include "avm/json.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace avm {
namespace json {
namespace {

struct Parser {
    const std::string& text;
    std::size_t pos = 0;
    std::string error;

    explicit Parser(const std::string& input) : text(input) {}

    bool fail(const char* what) {
        if (error.empty()) {
            error = std::string(what) + " at byte " + std::to_string(pos);
        }
        return false;
    }

    void skipSpace() {
        while (pos < text.size()) {
            const char c = text[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos;
            } else {
                break;
            }
        }
    }

    bool parseValue(Value* out, int depth) {
        if (depth > 64) {
            return fail("nesting too deep");
        }
        skipSpace();
        if (pos >= text.size()) {
            return fail("unexpected end of input");
        }
        const char c = text[pos];
        if (c == '{') {
            return parseObject(out, depth);
        }
        if (c == '[') {
            return parseArray(out, depth);
        }
        if (c == '"') {
            out->type = Value::Type::String;
            return parseString(&out->string);
        }
        if (c == 't') {
            return parseLiteral("true", out, true);
        }
        if (c == 'f') {
            return parseLiteral("false", out, false);
        }
        if (c == 'n') {
            return parseNull(out);
        }
        return parseNumber(out);
    }

    bool parseLiteral(const char* literal, Value* out, bool value) {
        const std::string expected(literal);
        if (text.compare(pos, expected.size(), expected) != 0) {
            return fail("invalid literal");
        }
        pos += expected.size();
        out->type = Value::Type::Bool;
        out->boolean = value;
        return true;
    }

    bool parseNull(Value* out) {
        if (text.compare(pos, 4, "null") != 0) {
            return fail("invalid literal");
        }
        pos += 4;
        out->type = Value::Type::Null;
        return true;
    }

    bool parseNumber(Value* out) {
        const std::size_t start = pos;
        if (pos < text.size() && (text[pos] == '-' || text[pos] == '+')) {
            ++pos;
        }
        bool digits = false;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
            ++pos;
            digits = true;
        }
        if (pos < text.size() && text[pos] == '.') {
            ++pos;
            while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
                ++pos;
                digits = true;
            }
        }
        if (!digits) {
            return fail("invalid number");
        }
        if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
            ++pos;
            if (pos < text.size() && (text[pos] == '-' || text[pos] == '+')) {
                ++pos;
            }
            bool exp_digits = false;
            while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
                ++pos;
                exp_digits = true;
            }
            if (!exp_digits) {
                return fail("invalid exponent");
            }
        }
        const std::string token = text.substr(start, pos - start);
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (end == nullptr || *end != '\0' || !std::isfinite(value)) {
            return fail("invalid number value");
        }
        out->type = Value::Type::Number;
        out->number = value;
        return true;
    }

    static int hexDigit(char c) {
        if (c >= '0' && c <= '9') {
            return c - '0';
        }
        if (c >= 'a' && c <= 'f') {
            return c - 'a' + 10;
        }
        if (c >= 'A' && c <= 'F') {
            return c - 'A' + 10;
        }
        return -1;
    }

    void appendUtf8(std::string* out, unsigned code) {
        if (code <= 0x7F) {
            out->push_back(static_cast<char>(code));
        } else if (code <= 0x7FF) {
            out->push_back(static_cast<char>(0xC0 | (code >> 6)));
            out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else {
            out->push_back(static_cast<char>(0xE0 | (code >> 12)));
            out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
    }

    bool parseString(std::string* out) {
        if (pos >= text.size() || text[pos] != '"') {
            return fail("expected string");
        }
        ++pos;
        out->clear();
        while (pos < text.size()) {
            const char c = text[pos++];
            if (c == '"') {
                return true;
            }
            if (c != '\\') {
                out->push_back(c);
                continue;
            }
            if (pos >= text.size()) {
                return fail("truncated escape");
            }
            const char escape = text[pos++];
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
                    if (pos + 4 > text.size()) {
                        return fail("truncated \\u escape");
                    }
                    unsigned code = 0;
                    for (int i = 0; i < 4; ++i) {
                        const int digit = hexDigit(text[pos + static_cast<std::size_t>(i)]);
                        if (digit < 0) {
                            return fail("invalid \\u escape");
                        }
                        code = code * 16U + static_cast<unsigned>(digit);
                    }
                    pos += 4;
                    appendUtf8(out, code);
                    break;
                }
                default:
                    return fail("unknown escape");
            }
        }
        return fail("unterminated string");
    }

    bool parseArray(Value* out, int depth) {
        out->type = Value::Type::Array;
        ++pos;  // '['
        skipSpace();
        if (pos < text.size() && text[pos] == ']') {
            ++pos;
            return true;
        }
        while (true) {
            Value element;
            if (!parseValue(&element, depth + 1)) {
                return false;
            }
            out->array.push_back(std::move(element));
            skipSpace();
            if (pos >= text.size()) {
                return fail("unterminated array");
            }
            if (text[pos] == ',') {
                ++pos;
                continue;
            }
            if (text[pos] == ']') {
                ++pos;
                return true;
            }
            return fail("expected ',' or ']'");
        }
    }

    bool parseObject(Value* out, int depth) {
        out->type = Value::Type::Object;
        ++pos;  // '{'
        skipSpace();
        if (pos < text.size() && text[pos] == '}') {
            ++pos;
            return true;
        }
        while (true) {
            skipSpace();
            std::string key;
            if (!parseString(&key)) {
                return false;
            }
            skipSpace();
            if (pos >= text.size() || text[pos] != ':') {
                return fail("expected ':'");
            }
            ++pos;
            Value value;
            if (!parseValue(&value, depth + 1)) {
                return false;
            }
            out->object.emplace_back(std::move(key), std::move(value));
            skipSpace();
            if (pos >= text.size()) {
                return fail("unterminated object");
            }
            if (text[pos] == ',') {
                ++pos;
                continue;
            }
            if (text[pos] == '}') {
                ++pos;
                return true;
            }
            return fail("expected ',' or '}'");
        }
    }
};

void warnWrongType(const char* key, const char* expected) {
    std::fprintf(stderr, "WARN config: '%s' is not %s; keeping the default\n", key, expected);
}

}  // namespace

const Value* Value::find(const std::string& key) const {
    if (type != Type::Object) {
        return nullptr;
    }
    for (const auto& entry : object) {
        if (entry.first == key) {
            return &entry.second;
        }
    }
    return nullptr;
}

Value parse(const std::string& text, std::string* error) {
    Parser parser(text);
    Value root;
    if (!parser.parseValue(&root, 0)) {
        if (error != nullptr) {
            *error = parser.error.empty() ? "parse error" : parser.error;
        }
        return Value{};
    }
    parser.skipSpace();
    if (parser.pos != text.size()) {
        if (error != nullptr) {
            *error = "trailing data at byte " + std::to_string(parser.pos);
        }
        return Value{};
    }
    return root;
}

Value parseFile(const std::string& path, std::string* error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        if (error != nullptr) {
            *error = "cannot open config: " + path;
        }
        return Value{};
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return parse(buffer.str(), error);
}

const Value* member(const Value& object, const char* key) {
    return object.find(key);
}

bool getBool(const Value& object, const char* key, bool fallback) {
    const Value* value = object.find(key);
    if (value == nullptr) {
        return fallback;
    }
    if (!value->isBool()) {
        warnWrongType(key, "a boolean");
        return fallback;
    }
    return value->boolean;
}

double getNumber(const Value& object, const char* key, double fallback) {
    const Value* value = object.find(key);
    if (value == nullptr) {
        return fallback;
    }
    if (!value->isNumber()) {
        warnWrongType(key, "a number");
        return fallback;
    }
    return value->number;
}

int getInt(const Value& object, const char* key, int fallback) {
    const double value = getNumber(object, key, static_cast<double>(fallback));
    return static_cast<int>(std::llround(value));
}

std::string getString(const Value& object, const char* key, const std::string& fallback) {
    const Value* value = object.find(key);
    if (value == nullptr) {
        return fallback;
    }
    if (!value->isString()) {
        warnWrongType(key, "a string");
        return fallback;
    }
    return value->string;
}

}  // namespace json
}  // namespace avm
