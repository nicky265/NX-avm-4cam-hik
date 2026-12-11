#pragma once

#include <iostream>
#include <stdexcept>
#include <string>

namespace test {

inline int& failures() {
    static int count = 0;
    return count;
}

inline void reportFailure(const char* file, int line, const std::string& message) {
    std::cerr << file << ":" << line << ": FAIL: " << message << "\n";
    ++failures();
}

inline int finish(const char* name) {
    if (failures() != 0) {
        std::cerr << name << ": " << failures() << " failure(s)\n";
        return 1;
    }
    std::cout << name << ": ok\n";
    return 0;
}

}  // namespace test

#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition)) {                                                           \
            test::reportFailure(__FILE__, __LINE__, "CHECK failed: " #condition);      \
        }                                                                             \
    } while (0)

#define CHECK_MSG(condition, message)                                                 \
    do {                                                                              \
        if (!(condition)) {                                                           \
            test::reportFailure(__FILE__, __LINE__,                                    \
                                std::string("CHECK failed: " #condition " (") +        \
                                    (message) + ")");                                  \
        }                                                                             \
    } while (0)

#define CHECK_THROWS_AS(expression, exception_type)                                   \
    do {                                                                              \
        bool threw = false;                                                           \
        try {                                                                         \
            (void)(expression);                                                       \
        } catch (const exception_type&) {                                              \
            threw = true;                                                             \
        } catch (...) {                                                               \
        }                                                                             \
        if (!threw) {                                                                 \
            test::reportFailure(__FILE__, __LINE__,                                   \
                                "expected " #exception_type " from " #expression);     \
        }                                                                             \
    } while (0)

#define CHECK_THROWS_WITH(expression, needle)                                         \
    do {                                                                              \
        bool matched = false;                                                         \
        try {                                                                         \
            (void)(expression);                                                       \
        } catch (const std::exception& e) {                                            \
            matched = std::string(e.what()).find(needle) != std::string::npos;         \
        }                                                                             \
        if (!matched) {                                                               \
            test::reportFailure(__FILE__, __LINE__,                                   \
                                "expected exception containing '" + std::string(needle) + \
                                    "' from " #expression);                            \
        }                                                                             \
    } while (0)

/// One entry point per test file; tests/main.cpp dispatches by name so the
/// whole suite is a single `avm_seam_tests` executable with one CTest entry
/// per case.
#define AVM_TEST_MAIN(tag)                                                            \
    int avm_test_##tag() {                                                            \
        try {                                                                         \
            run();                                                                    \
        } catch (const std::exception& e) {                                           \
            test::reportFailure(__FILE__, __LINE__,                                   \
                                std::string("uncaught exception: ") + e.what());       \
        }                                                                             \
        return test::finish("test_" #tag);                                            \
    }
