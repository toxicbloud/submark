cmake_minimum_required(VERSION 3.22)
project(submark VERSION 0.1.1 LANGUAGES CXX)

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

# Eigen is 100% header-only (templates + expression templates, no binary to
# compile or link): the target Eigen3::Eigen is an INTERFACE target that only
# carries include paths. DOWNLOAD_ONLY skips configuring Eigen's own CMake
# project, whose blas/lapack/test subprojects call check_language(Fortran);
# on MSVC that triggers a Fortran compiler probe and Windows popups asking
# how to open the generated *.vfproj files. The binary output is identical.
CPMAddPackage(
  NAME Eigen3
  GITLAB_REPOSITORY libeigen/eigen
  GIT_TAG 3.4.0
  DOWNLOAD_ONLY YES)

# CPM DOWNLOAD_ONLY populates ${Eigen3_SOURCE_DIR} but defines no target; declare
# the interface target here. `Eigen3::Eigen` carries the `::` namespace, which
# CMake reserves for targets of the consuming project, so declare a plain target
# and alias it (same pattern as Spectra::Spectra below).
add_library(eigen3_iface INTERFACE)
target_include_directories(eigen3_iface
  SYSTEM INTERFACE
    $<BUILD_INTERFACE:${Eigen3_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(NOT TARGET Eigen3::Eigen)
  add_library(Eigen3::Eigen ALIAS eigen3_iface)
endif()
set(eigen3_iface_SOURCE_DIR "${Eigen3_SOURCE_DIR}" CACHE INTERNAL "Eigen include dir for generated config")

# Spectra's install(EXPORT ...) requires every transitive target to belong to an
# export set, so register the interface target in a minimal "Eigen3" export set
# (headers-only, no binaries).
install(TARGETS eigen3_iface EXPORT Eigen3Targets)
install(EXPORT Eigen3Targets NAMESPACE Eigen3:: DESTINATION lib/cmake/Eigen3)

# Spectra's CMakeLists does find_package(Eigen3 NO_MODULE REQUIRED), which only
# succeeds against a configured Eigen3 package. Provide a minimal headers-only
# package config (no binary, no Fortran probe) so Spectra configures cleanly
# without ever configuring Eigen's own CMake project.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/Eigen3Config.cmake"
  "# submark-generated: header-only Eigen3 package (DOWNLOAD_ONLY path)\n"
  "if(NOT TARGET Eigen3::Eigen)\n"
  "  add_library(eigen3_iface INTERFACE)\n"
  "  target_include_directories(eigen3_iface SYSTEM INTERFACE \"${eigen3_iface_SOURCE_DIR}\")\n"
  "  add_library(Eigen3::Eigen ALIAS eigen3_iface)\n"
  "endif()\n"
  "set(Eigen3_VERSION 3.4.0)\n")

# Point find_package(Eigen3 NO_MODULE) at the generated config (Spectra needs it).
set(Eigen3_DIR "${CMAKE_CURRENT_BINARY_DIR}")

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

# Eigen is MPL-2.0 (compatible with the project's MIT license); opt in
# explicitly so the license audit trail is unambiguous.
target_compile_definitions(submark_core PRIVATE EIGEN_MPL2_ONLY)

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
  # pysubmark wheel: nanobind module `_submark` + hand-written `_submark.pyi`
  # stub (see bindings/python/CMakeLists.txt and python/submark/).
  add_subdirectory(bindings/python)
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