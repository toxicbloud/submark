# pysubmark — nanobind extension module `_submark`.
# Imported by python/submark/__init__.py as `from ._submark import ...`;
# the hand-written type stub is python/submark/_submark.pyi.

# pip-first: prefer an installed nanobind, fall back to CPM.
find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE NANOBIND_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET RESULT_VARIABLE _nb_ret)
if(_nb_ret EQUAL 0 AND EXISTS "${NANOBIND_DIR}/nanobindConfig.cmake")
  find_package(nanobind CONFIG REQUIRED HINTS "${NANOBIND_DIR}")
else()
  CPMAddPackage(
    NAME nanobind
    GITHUB_REPOSITORY wjakob/nanobind
    GIT_TAG v2.15.0
    OPTIONS "NANOBIND_INSTALL OFF")
endif()

nanobind_add_module(_submark module.cpp)
target_link_libraries(_submark PRIVATE submark::core)
if(SUBMARK_BUILD_GLB)
  target_link_libraries(_submark PRIVATE submark::glb)
  target_compile_definitions(_submark PRIVATE SUBMARK_HAS_GLB=1)
endif()

# Wheel layout (scikit-build-core collects the install prefix):
#   submark/__init__.py, submark/_submark.pyi, submark/py.typed  (from source)
#   submark/_submark.<abi>.so|.pyd|.dylib                        (this target)
install(TARGETS _submark LIBRARY DESTINATION submark)