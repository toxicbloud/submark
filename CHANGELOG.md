# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Known limitations
- Full 1-to-4 subdivision breaks the volumetric shell statistics (area-weighted
  whitened shell statistics planned for v0.2).
- Spectral LBO channel (`HybridConfig.enable_spectral`) is experimental opt-in;
  eigenvalue crossings under blind recomputation on smooth quasi-spherical meshes
  (fixed-point solver planned for v0.2).

## [0.1.1] - 2027-01-01

### Changed
- **Volumetric whitening (`src/core/whitening.cpp`)**: replaced the `verts[0]`
  reference point with the centroid mean for signed-volume moments, restoring
  invariance under affine transforms with reflection, vertex/face permutations,
  and winding flips. Verified: 100% TPR on the combined
  affine + shear + mirror + permutation + winding-flip attack (DamagedHelmet and
  closed mesh), Registry Top-1 20/20, H0 0/1000 false positives.
- **Python stubs (`python/submark/_submark.pyi`)**: fixed `GlbPatchOptions.watermark`
  (`HybridConfig`) and `GlbPatchOptions.animation` (`AnimConfig`) annotations.
- **Benchmarks & plots (`benchmarks/plot_bench.py`)**: respected CLI
  `--azim`/`--elev` in `fidelity_figure` and refreshed `docs/assets/`.

### Added
- **Tests (`tests/test_invariance.cpp`)**: combined affine + shear + mirror +
  permutation + winding-flip test cases for closed and open meshes.

## [0.1.0] - 2026-12-31

Initial release.

### Added
- C++20 core: blind, key-driven statistical watermarking for 3D meshes
  (volumetric Mahalanobis + radial informed embedding) and skeletal animations
  (bi-invariant SO(3) DCT-II log-energy QIM).
- In-place zero-byte-JSON-diff `.glb` patcher (meshes + non-IK animation tracks).
- `pysubmark` Python bindings (nanobind, zero-copy NumPy), CLI, and typed `.pyi`
  stubs; PyPI wheels for CPython 3.10–3.13 on Linux, Windows, macOS.
- Per-asset KDF (`BLAKE2b-256`) with Bonferroni/FWER-controlled calibrated
  Student-t detection for multi-recipient traitor tracing.

[Unreleased]: https://github.com/toxicbloud/submark/compare/v0.1.1...dev
[0.1.1]: https://github.com/toxicbloud/submark/releases/tag/v0.1.1
[0.1.0]: https://github.com/toxicbloud/submark/releases/tag/v0.1.0