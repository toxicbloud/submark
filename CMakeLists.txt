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
  set(_submark_top ON)
else()
  set(_submark_top OFF)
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

# Eigen lives on GitLab (libeigen/eigen); the gh: mirror is not the upstream.
CPMAddPackage(
  NAME Eigen3
  GITLAB_REPOSITORY libeigen/eigen
  GIT_TAG 3.4.0
  OPTIONS
    "EIGEN_BUILD_DOC OFF"
    "BUILD_TESTING OFF"
    "EIGEN_BUILD_PKGCONFIG OFF")

# Spectra (yixuan/spectra) is an INTERFACE target that already links Eigen3::Eigen,
# so it must come after Eigen is available.
CPMAddPackage(
  NAME Spectra
  GITHUB_REPOSITORY yixuan/spectra
  GIT_TAG v1.0.1
  OPTIONS "SPECTRA_INSTALL OFF")

# Spectra exposes a plain `Spectra` INTERFACE target in the build tree (the
# `Spectra::Spectra` alias only exists after install/export), so create the
# namespaced alias consumers expect.
if(TARGET Spectra AND NOT TARGET Spectra::Spectra)
  add_library(Spectra::Spectra ALIAS Spectra)
endif()

if(SUBMARK_BUILD_GLB)
  # cgltf: single-header glTF loader (cgltf.h). No upstream CMake, so fetch the
  # headers and expose an INTERFACE target. The consumer TU defines
  # CGLTF_IMPLEMENTATION before including <cgltf.h>.
  CPMAddPackage(
    NAME cgltf
    GITHUB_REPOSITORY jkuhlmann/cgltf
    GIT_TAG v1.14
    DOWNLOAD_ONLY ON)
  if(NOT TARGET cgltf)
    add_library(cgltf INTERFACE)
    target_include_directories(cgltf SYSTEM INTERFACE ${cgltf_SOURCE_DIR})
  endif()
endif()

if(SUBMARK_BUILD_TEXTURE)
  # stb is header-only with no CMake; fetch sources and expose an INTERFACE target.
  CPMAddPackage(
    NAME stb
    GITHUB_REPOSITORY nothings/stb
    GIT_TAG 80c853d663f9359b9e898a8f49d1f0fbf1a6a2d6
    DOWNLOAD_ONLY ON)
  if(NOT TARGET stb)
    add_library(stb INTERFACE)
    target_include_directories(stb SYSTEM INTERFACE ${stb_SOURCE_DIR})
  endif()
endif()

if(SUBMARK_BUILD_AUDIO)
  # dr_libs is header-only (dr_wav/dr_flac/dr_mp3). Fetch and expose an INTERFACE
  # target named `dr_libs` pointing at the headers' directory.
  CPMAddPackage(
    NAME dr_libs
    GITHUB_REPOSITORY mackron/dr_libs
    GIT_TAG master
    DOWNLOAD_ONLY ON)
  if(NOT TARGET dr_libs)
    add_library(dr_libs INTERFACE)
    target_include_directories(dr_libs SYSTEM INTERFACE ${dr_libs_SOURCE_DIR})
  endif()
  # pocketfft (header-only, no upstream CMake) provides pocketfft_hdronly.h.
  CPMAddPackage(
    NAME pocketfft
    GITHUB_REPOSITORY mreineck/pocketfft
    GIT_TAG release_for_eigen
    DOWNLOAD_ONLY ON)
  if(NOT TARGET pocketfft)
    add_library(pocketfft INTERFACE)
    target_include_directories(pocketfft SYSTEM INTERFACE ${pocketfft_SOURCE_DIR})
  endif()
endif()

if(SUBMARK_BUILD_ASSIMP)
  CPMAddPackage(
    NAME assimp
    GITHUB_REPOSITORY assimp/assimp
    GIT_TAG v5.4.3
    OPTIONS
      "ASSIMP_BUILD_ASSIMP_TOOLS OFF"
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
    CPMAddPackage(
      NAME nanobind
      GITHUB_REPOSITORY wjakob/nanobind
      GIT_TAG v2.15.0
      OPTIONS "NANOBIND_INSTALL OFF")
  endif()
endif()

if(SUBMARK_BUILD_TESTS)
  CPMAddPackage(
    NAME Catch2
    GITHUB_REPOSITORY catchorg/Catch2
    GIT_TAG v3.7.1
    OPTIONS
      "CATCH2_BUILD_TESTS OFF"
      "CATCH2_INSTALL OFF")
  list(APPEND CMAKE_MODULE_PATH ${Catch2_SOURCE_DIR}/extras)
  include(Catch)
endif()

# ---------------------------------------------------------------------------
# Core library: submark::core
# Public headers must have ZERO third-party includes (ABI golden rule).
# ---------------------------------------------------------------------------
add_library(submark_core STATIC
  src/core/hash.cpp
  src/core/kdf.cpp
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