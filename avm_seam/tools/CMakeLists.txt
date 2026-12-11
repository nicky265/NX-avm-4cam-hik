# Offline tools: the stitcher CLI and the latency benchmark.
#
# Both link only avm_seam_core: no camera SDK, no display, no sync loop.
add_executable(avm_stitch avm_stitch.cpp)
target_link_libraries(avm_stitch PRIVATE avm_seam_core)

add_executable(avm_bench avm_bench.cpp)
target_link_libraries(avm_bench PRIVATE avm_seam_core)

foreach(target avm_stitch avm_bench)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
endforeach()

install(TARGETS avm_stitch avm_bench RUNTIME DESTINATION bin)
