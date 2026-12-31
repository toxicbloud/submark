# Third-Party Licenses

submark links the following third-party dependencies (fetched at build time by
CPM, pinned versions). All of them are compatible with the project's MIT
license. `submark_core` compiles with `EIGEN_MPL2_ONLY` to make the Eigen
license opt-in explicit.

| Dependency | Version | License | Used by | Notes |
|------------|---------|---------|---------|-------|
| [Eigen](https://gitlab.com/libeigen/eigen) | 3.4.0 | MPL-2.0 | `submark::core` | Linked PRIVATE-ish (public headers contain zero Eigen includes); `EIGEN_MPL2_ONLY` defined. MPL-2.0 is compatible with MIT for combined works when the Eigen headers are not modified. |
| [Spectra](https://github.com/yixuan/spectra) | 1.0.1 | MPL-2.0 | `submark::core` | Sparse eigen-solver; header-only, links Eigen. |
| [cgltf](https://github.com/jkuhlmann/cgltf) | 1.14 | MIT (or Apache-2.0, user's choice) | `submark::glb` | Single-header glTF loader; consumer TU defines `CGLTF_IMPLEMENTATION`. |
| [nanobind](https://github.com/wjakob/nanobind) | 2.15.0 | BSD-3-Clause | `pysubmark` bindings | Build-time only; not linked into the distributed C++ library. |
| [Catch2](https://github.com/catchorg/Catch2) | 3.7.1 | BSL-1.0 | tests | Test-only; never shipped. |
| [CPM.cmake](https://github.com/cpm-cmake/CPM.cmake) | 0.40.2 | MIT | build system | CMake dependency manager script. |

Optional (off by default) dependencies, listed for completeness:

| Dependency | License | Used by |
|------------|---------|---------|
| [stb](https://github.com/nothings/stb) | MIT / CC0-1.0 dual | `submark::texture` |
| [dr_libs](https://github.com/mackron/dr_libs) | MIT / Unlicense | `submark::audio` |
| [pocketfft](https://gitlab.com/eigen-patch/pocketfft) | BSD-2-Clause / Eclipse 2.0 | `submark::audio` |
| [Assimp](https://github.com/assimp/assimp) | MIT | `submark::assimp` |

License texts:

- MPL-2.0: https://www.mozilla.org/en-US/MPL/2.0/
- MIT: https://opensource.org/license/mit
- BSD-3-Clause: https://opensource.org/license/bsd-3-clause
- BSL-1.0 (Boost Software License): https://www.boost.org/users/license.html