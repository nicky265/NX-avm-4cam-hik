# Shared warning flags for first-party C++ targets.
#
# Kept in its own INTERFACE target so subdirectory CMakeLists can link it
# without repeating the flag list.  CUDA translation units normally do not
# link it: nvcc's host stubs emit many "line directive" warnings under
# -Wpedantic, so src/live/CMakeLists.txt sets per-language flags instead.

add_library(hikquad_warnings INTERFACE)

if(NOT MSVC)
  target_compile_options(hikquad_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()
