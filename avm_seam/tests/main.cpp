// avm_seam_tests: single test binary, one CTest case per argument.
//
// Keeping one executable keeps the CMake surface small and lets CTest run the
// cases independently (`ctest -R dynamic_seam`) while sharing one link.
#include <cstdio>
#include <cstring>
#include <string>

int avm_test_dynamic_seam();
int avm_test_gain();
int avm_test_validate();
int avm_test_config();

namespace {

struct Case {
    const char* name;
    int (*entry)();
};

const Case kCases[] = {
    {"dynamic_seam", &avm_test_dynamic_seam},
    {"gain", &avm_test_gain},
    {"validate", &avm_test_validate},
    {"config", &avm_test_config},
};

void usage(const char* program) {
    std::printf("usage: %s <case>\n", program);
    std::printf("cases:\n");
    for (const Case& item : kCases) {
        std::printf("  %s\n", item.name);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        usage(argc > 0 ? argv[0] : "avm_seam_tests");
        return 2;
    }
    for (const Case& item : kCases) {
        if (std::strcmp(argv[1], item.name) == 0) {
            return item.entry();
        }
    }
    std::fprintf(stderr, "avm_seam_tests: unknown case '%s'\n", argv[1]);
    usage(argc > 0 ? argv[0] : "avm_seam_tests");
    return 2;
}
