# tests/CMakeLists.txt — Catch2 v3 verification suite.
# Requires SUBMARK_BUILD_TESTS=ON at the root (handled by the parent CMakeLists).

find_package(Catch2 REQUIRED)

function(submark_add_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE submark::core Catch2::Catch2WithMain)
  target_compile_features(${name} PRIVATE cxx_std_20)
endfunction()

submark_add_test(test_radial test_radial.cpp)
submark_add_test(test_invariance test_invariance.cpp)
submark_add_test(test_animation test_animation.cpp)
submark_add_test(test_kdf test_kdf.cpp)

if(SUBMARK_BUILD_GLB)
  add_executable(test_glb_patcher test_glb_patcher.cpp)
  target_link_libraries(test_glb_patcher
    PRIVATE submark::glb Catch2::Catch2WithMain)
  target_compile_features(test_glb_patcher PRIVATE cxx_std_20)
endif()

list(APPEND SUBMARK_TEST_NAMES test_radial test_invariance test_animation test_kdf)
if(SUBMARK_BUILD_GLB)
  list(APPEND SUBMARK_TEST_NAMES test_glb_patcher)
endif()

foreach(_t IN LISTS SUBMARK_TEST_NAMES)
  add_test(NAME ${_t} COMMAND ${_t})
endforeach()
