cmake_minimum_required(VERSION 3.22)
project(submark VERSION 0.1.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# submark — blind, key-driven statistical watermarking for 3D assets.
# Conventions:
#   namespace C++   : submark:: (submark::mesh, submark::anim, submark::texture,
#                     submark::audio, submark::glb)
#   CMake targets   : submark::core, submark::glb, submark::texture, submark::audio,
#                     submark::assimp, submark::cli, submark::python
#   ABI C prefix    : sm_  (sm_status_t, sm_embed_hybrid, SUBMARK_API)
#   BLAKE2b domains : "submark:<channel>:v1:"
# ---------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Never force -march=native on exported targets (breaks portable wheels).

# Options (README, p89): tests/CLI/docs default OFF when consumed as subproject.
include(GNUInstallDirs)
if(PROJECT_IS_TOP_LEVEL)
  set(_submark_top DEFAULT ON)
else()
  set(_submark_top DEFAULT OFF)
endif()

option(SUBMARK_BUILD_GLB      "In-place .glb mesh and animation patcher (cgltf)"   ON)
option(SUBMARK_BUILD_TEXTURE  "PBR albedo / normal-map DCT channel (stb)"          OFF)
option(SUBMARK_BUILD_AUDIO    "O(1) RAM streaming WAV channel (dr_libs+PocketFFT)" OFF)
option(SUBMARK_BUILD_ASSIMP   "Multi-format detection backend via Assimp"          OFF)
option(SUBMARK_BUILD_BENCH    "Attack-survival benchmark executable"               ${_submark_top})
option(SUBMARK_BUILD_PYTHON   "Python extension + .pyi stubs (nanobind)"           OFF)
option(SUBMARK_BUILD_CLI      "Standalone submark CLI binary"                      ${_submark_top})
option(SUBMARK_BUILD_TESTS    "Catch2 v3 verification suite"                       ${_submark_top})
option(SUBMARK_BUILD_DOCS     "Doxygen HTML reference"                             OFF)
option(SUBMARK_ENABLE_OPENMP  "Parallel strip/batch loops (no hidden thread pools)" OFF)

if(SUBMARK_ENABLE_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
endif()

# ---------------------------------------------------------------------------
# Dependencies (CPM, pinned versions). Third-party includes stay PRIVATE and
# SYSTEM so warnings only apply to project code.
# ---------------------------------------------------------------------------
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CPM.cmake")
  file(DOWNLOAD
    "https://github.com/cpm-cmake/CPM.cmake/releases/download/v0.40.2/CPM.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CPM.cmake"
    TLS_VERIFY ON)
endif()
include(cmake/CPM.cmake)

CPMAddPackage("gh:LocoDidier/Eigen#3.4.0" OPTIONS "EIGEN_BUILD_DOC OFF")
CPMAddPackage("gh:jezs/Spectra#1.0.1")
CPMAddPackage("gh:jkivic/pocketfft#v1.0")

if(SUBMARK_BUILD_GLB)
  CPMAddPackage("gh:jkan/cgltf#v1.14")
endif()

if(SUBMARK_BUILD_TEXTURE)
  CPMAddPackage("gh:nothings/stb#80c853d")   # pinned by commit
endif()

if(SUBMARK_BUILD_AUDIO)
  CPMAddPackage("gh:mackron/dr_libs#latest") # pinned by commit in CI
endif()

if(SUBMARK_BUILD_ASSIMP)
  CPMAddPackage("gh:assimp/assimp#v5.4.3"
    OPTIONS "ASSIMP_BUILD_ASSIMP_TOOLS OFF"
            "ASSIMP_BUILD_TESTS OFF"
            "ASSIMP_BUILD_ZLIB ON")
endif()

if(SUBMARK_BUILD_PYTHON)
  # pip-first: prefer an installed nanobind, fall back to CPM.
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE NANOBIND_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET RESULT_VARIABLE _nb_ret)
  if(_nb_ret EQUAL 0 AND EXISTS "${NANOBIND_DIR}/nanobindConfig.cmake")
    find_package(nanobind CONFIG REQUIRED HINTS "${NANOBIND_DIR}")
  else()
    CPMAddPackage("gh:wjakka/nanobind#v2.4.0" OPTIONS "nanobind_INSTALL OFF")
  endif()
endif()

if(SUBMARK_BUILD_TESTS)
  CPMAddPackage("gh:catchorg/Catch2#v3.7.1")
  list(APPEND CMAKE_MODULE_PATH ${Catch2_SOURCE_DIR}/extras)
  include(Catch)
endif()

# ---------------------------------------------------------------------------
# Core library: submark::core
# Public headers must have ZERO third-party includes (ABI golden rule).
# ---------------------------------------------------------------------------
add_library(submark_core STATIC
  src/core/hash.cpp
  src/core/whitening.cpp
  src/core/radial.cpp
  src/core/spectral.cpp
  src/core/hybrid.cpp
  src/core/animation.cpp
)
add_library(submark::core ALIAS submark_core)

target_include_directories(submark_core
  PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_link_libraries(submark_core
  PUBLIC  Eigen3::Eigen          # INTERFACE here only for downstream convenience;
  PRIVATE Spectra::Spectra)      # kept out of public headers via pimpl/internal headers

if(OpenMP_CXX_FOUND)
  target_link_libraries(submark_core PUBLIC OpenMP::OpenMP_CXX)
endif()

target_compile_features(submark_core PUBLIC cxx_std_20)

# ---------------------------------------------------------------------------
if(SUBMARK_BUILD_GLB)
  add_library(submark_glb STATIC src/glb/glb_patcher.cpp)
  add_library(submark::glb ALIAS submark_glb)
  target_link_libraries(submark_glb
    PUBLIC  submark::core
    PRIVATE cgltf)
  target_include_directories(submark_glb
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

if(SUBMARK_BUILD_TEXTURE)
  add_library(submark_texture STATIC src/texture/texture_dct.cpp)
  add_library(submark::texture ALIAS submark_texture)
  target_link_libraries(submark_texture
    PUBLIC  submark::core
    PRIVATE stb)
  target_include_directories(submark_texture
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

if(SUBMARK_BUILD_AUDIO)
  add_library(submark_audio STATIC src/audio/audio_stream.cpp)
  add_library(submark::audio ALIAS submark_audio)
  target_link_libraries(submark_audio
    PUBLIC  submark::core
    PRIVATE pocketfft dr_libs)
  target_include_directories(submark_audio
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

if(SUBMARK_BUILD_ASSIMP)
  add_library(submark_assimp STATIC src/io/mesh_synthid.cpp)
  add_library(submark::assimp ALIAS submark_assimp)
  target_link_libraries(submark_assimp
    PUBLIC  submark::core
    PRIVATE assimp)
  target_include_directories(submark_assimp
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

# ---------------------------------------------------------------------------
if(SUBMARK_BUILD_CLI)
  add_executable(submark_cli cli/main.cpp)
  set_target_properties(submark_cli PROPERTIES OUTPUT_NAME submark)
  target_link_libraries(submark_cli PRIVATE submark::core)
  if(SUBMARK_BUILD_GLB)
    target_link_libraries(submark_cli PRIVATE submark::glb)
    target_compile_definitions(submark_cli PRIVATE SUBMARK_HAS_GLB=1)
  endif()
endif()

if(SUBMARK_BUILD_BENCH)
  # Standalone attack-survival benchmark: links only Eigen + cgltf, not submark.
  add_executable(submark_bench bench/attack_bench.cpp)
  # cgltf is fetched unconditionally above, so the bench always links it.
  target_link_libraries(submark_bench PRIVATE Eigen3::Eigen cgltf)
endif()

if(SUBMARK_BUILD_PYTHON)
  nanobind_add_module(pysubmark bindings/python/module.cpp)
  target_link_libraries(pysubmark PRIVATE submark::core)
  if(SUBMARK_BUILD_GLB)
    target_link_libraries(pysubmark PRIVATE submark::glb)
    target_compile_definitions(pysubmark PRIVATE SUBMARK_HAS_GLB=1)
  endif()
  # Extension is _pysubmark.* inside python/submark so `import submark` works.
  set_target_properties(pysubmark PROPERTIES
    OUTPUT_NAME _pysubmark
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/submark")
endif()

if(SUBMARK_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(SUBMARK_BUILD_DOCS)
  find_package(Doxygen REQUIRED)
  doxygen_add_docs(docs ${CMAKE_CURRENT_SOURCE_DIR}/include
    COMMENT "Generate Doxygen HTML reference")
endif()