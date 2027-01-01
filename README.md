<p align="center">
  <img src="https://raw.githubusercontent.com/toxicbloud/submark/main/docs/assets/logo.png" alt="submark logo" width="220" />
</p>

<h1 align="center">submark</h1>

<p align="center">
  <strong>Blind, key-driven statistical watermarking for 3D meshes, skeletal animations, and GLB assets.</strong>
</p>

<p align="center">
  <a href="https://github.com/toxicbloud/submark/actions/workflows/ci.yml"><img src="https://github.com/toxicbloud/submark/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <a href="https://pypi.org/project/pysubmark/"><img src="https://img.shields.io/pypi/v/pysubmark.svg" alt="PyPI Version" /></a>
  <a href="https://pypi.org/project/pysubmark/"><img src="https://img.shields.io/pypi/pyversions/pysubmark.svg" alt="Python Versions" /></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-blue.svg" alt="C++20" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License" /></a>
</p>

---

**`submark`** is a modern **C++20** library with zero-copy **Python bindings (`pysubmark`)** designed for **studio traitor tracing** and **3D asset ownership attribution**. It embeds statistically calibrated, imperceptible watermarks directly into `.glb` files (meshes and skeletal animations) and identifies the leaking recipient or owner **blindly** — without ever needing the original unwatermarked asset.

Unlike brittle LSB metadata tags or heavy GPU-bound neural prototypes, `submark` runs in milliseconds on CPU, preserves your glTF JSON chunk **bit-for-bit**, and survives real-world 3D pipeline transformations (Blender re-export, anisotropic scaling, shear, coordinate quantization, animation resampling, and `Ctrl+J` scene merges).

---

## Key Features (v0.1.0)

* **Exact Affine-Invariant 3D Mesh Watermarking** — Volumetric tetrahedral whitening makes whitened Mahalanobis radii strictly invariant to rotation, translation, uniform scaling, anisotropic scaling, and shear. Reflections, vertex/face permutations, and full subdivision are v0.1 known limitations (see Known Limitations below).
* **$C^1$-Smooth Informed Radial Embedding** — Closed-form sinusoidal warp ($t' = t + \beta_k \sin^2(\pi t)$) eliminates bin-boundary density spikes and high-harmonic FFT ringing while keeping RMS vertex displacement below **0.2% of the bounding-box diagonal** ($< 2 \times 10^{-3} D$).
* **Bi-Invariant $SO(3)$ Skeletal Animation Watermarking** — Dithered QIM on $\mathfrak{so}(3)$ Lie-algebra DCT-II log-energy ratios; invariant to rest-pose rotations, quaternion sign flips, affine time scaling, and framerate resampling (e.g., 60 → 24 fps). Locks loop endpoints, filters IK/root bones automatically, and caps deviation at **$\le 0.008\text{ rad}$ ($0.46^\circ$)**.
* **Zero-Byte JSON Diff In-Place `.glb` Patcher** — Modifies only the `BIN` chunk in place while respecting accessor `min`/`max` bounds. PBR materials, UVs, skinning weights, morph targets, and extensions remain untouched.
* **Survives Blender `Ctrl+J` / Kitbashing Merges** — Union-Find connected-component decomposition on welded triangles detects a watermarked prop even after it is joined into a larger unwatermarked mesh, with exact Bonferroni FWER control.
* **Per-Asset KDF (`BLAKE2b-256`)** — `derive_asset_key(master_key, asset_id)` produces statistically uncorrelated watermarks per asset/recipient to prevent multi-asset collusion and copy/framing attacks.
* **Calibrated Statistics** — Exact one-sample Student-$t$ $p$-values (per-bin for meshes, per-pair across bones for animations) with Bonferroni multiple-testing control.

For full theorems, proofs, and statistical derivations, see **[docs/MATHEMATICS.md](docs/MATHEMATICS.md)**.

---

## Visual Fidelity & Attack Survival

### In-Place `.glb` Fidelity & Displacement Heatmap

<p align="center">
  <img src="https://raw.githubusercontent.com/toxicbloud/submark/main/docs/assets/fidelity_comparison.png" alt="Original vs Watermarked GLB and Vertex Displacement Heatmap" width="100%" />
</p>

### Robustness & $H_0$ Null Calibration

<p align="center">
  <img src="https://raw.githubusercontent.com/toxicbloud/submark/main/docs/assets/survival_curves.png" alt="Attack survival curves and H0 Student-t calibration" width="100%" />
</p>

*(Figures are generated from the attack-benchmark CSV tables with `python benchmarks/plot_bench.py` — see `--help`.)*

---

## Installation

### Python (`pysubmark`)

```bash
pip install pysubmark
```

> The PyPI distribution is named **`pysubmark`** and imports as **`submark`**. Prebuilt wheels ship with typed `.pyi` stubs for Python 3.10–3.13 on Linux (`manylinux_2_28`), Windows, and macOS (arm64, x86_64).

### C++20 (CMake / FetchContent)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

Or pull `submark::core` and `submark::glb` directly into your CMake project via `FetchContent` / `CPM.cmake`.

---

## Quickstart

### 1. Python — Traitor Tracing on `.glb` Assets

```python
import submark

master_secret = b"studio_master_secret_key_2026"

# Derive an independent 256-bit key per recipient / asset (prevents collusion)
key_alice = submark.derive_asset_key(master_secret, "hero_rig:contractor_alice")
key_bob   = submark.derive_asset_key(master_secret, "hero_rig:contractor_bob")

# Patch GLB in-place (meshes + non-IK skeletal animations; 0 bytes changed in JSON chunk)
embed_report = submark.embed_glb_file("hero.glb", "hero_for_alice.glb", key_alice)
print(
    f"Patched {embed_report.patched_mesh_count} mesh(es) and "
    f"{embed_report.patched_track_count} animation track(s)"
)

# Later: blindly attribute a leaked / transformed / Ctrl+J-merged .glb
registry = [
    ("contractor_alice", key_alice),
    ("contractor_bob",   key_bob),
]
report = submark.identify_glb_file("leaked_from_blender.glb", registry, family_alpha=1e-4)

for mesh in report.meshes:
    top = mesh.matches[0]
    print(
        f"[Mesh '{mesh.mesh_name}' | {mesh.evaluated_components} component(s)] "
        f"owner={top.author_id} matched={top.matched} "
        f"t={top.score.radial_t:.2f} p={top.score.p_value:.2e}"
    )

for anim in report.animations:
    top = anim.matches[0]
    print(
        f"[Anim '{anim.animation_name}'] "
        f"owner={top.author_id} matched={top.matched} "
        f"t={top.z_score:.2f} p={top.p_value:.2e}"
    )
```

### 2. Python — Direct NumPy Meshes (Zero-Copy Input)

Works with any mesh loader (`trimesh`, `open3d`, Blender `bpy`, etc.):

```python
import numpy as np
import trimesh
import submark

mesh = trimesh.load("prop.obj", force="mesh", process=True)
verts = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)

key = submark.derive_asset_key(b"studio_master_secret", "prop_042")
wm_verts, stats = submark.embed_hybrid(verts, faces, key)
print(f"RMS displacement: {stats.rms_displacement_rel * 100:.3f}% of bbox diagonal")

score = submark.detect_hybrid(wm_verts, faces, key)
print(f"radial_t = {score.radial_t:.2f}, p = {score.p_value:.2e}")
```

### 3. Command-Line Interface

```bash
# Watermark a .glb asset
submark embed hero.glb hero_watermarked.glb --key "studio_secret_key"

# Blindly identify the owner against a key registry
submark identify suspect.glb --registry studio_keys.txt --alpha 1e-4
```

---

## Robustness Matrix (v0.1.0)

| Transformation / Attack | Status | Notes |
| :--- | :---: | :--- |
| Translation | **Exact** | Volumetric whitening invariant; verified $t=+70.18$ on DamagedHelmet |
| Uniform scale | **Exact** | Invariant; verified $t=+70.18$ on DamagedHelmet |
| Anisotropic scale + shear | **Strong** | Verified $t=+70.18$ on DamagedHelmet (volumetric moments robust) |
| Vertex permutation + mirror/winding flip | **Known v0.1 limitation** | `verts[0]` reference point & non-watertight volumetric fallback; see Known Limitations |
| Full 1-to-4 subdivision | **Known v0.1 limitation** | Topology change breaks volumetric shell statistics |
| Coordinate quantization (16 → 10 bits) | **Robust** | 100% TPR at $\alpha=10^{-4}$ (50 keys, DamagedHelmet) |
| Coordinate quantization (8 bits) | **Partial** | 30% TPR; below acceptable threshold for production |
| Gaussian noise ($\sigma = 0.05\%\,D$) | **Partial** | 78% TPR; degrades at $\sigma = 0.10\%\,D$ (20% TPR) |
| Half-mesh 1-to-4 subdivision | **Partial** | 72% TPR; full subdivision not robust in v0.1 |
| Scene hierarchy nesting (glTF multi-node) | **Exact** | Each mesh primitive evaluated independently |
| Blender `Ctrl+J` / static mesh join | **Robust** | Union-Find component splitting + Bonferroni FWER |
| Animation rest-pose rotation, sign flips, 60 → 24 fps | **Robust** | Bi-invariant $\mathfrak{so}(3)$ DCT-II energy ratios |
| Strong Taubin smoothing / heavy isotropic remeshing | **Partial** | Addressed by stabilized Spectral LBO channel in v0.2 |
| Boolean union / Voxel remesh / heavy partial crop | **Not yet** | Planned via Local Geodesic Patches in v0.3 |
| 2D rendered screenshots / video captures | **Out of scope** | Protects 3D asset files, not 2D pixel renders |

---

## Known Limitations & Security Notes

* **Vertex permutation & mirror/winding flip (v0.1.0):** The volumetric whitening path uses `verts[0]` as the reference point for tetrahedra integration, making the statistic sensitive to vertex reordering and winding flips. For watertight meshes this is a known limitation; open meshes (e.g., DamagedHelmet with 1820 boundary edges) use the volumetric path despite non-manifold topology, leading to $t \approx 0.94$ under permutation+mirror attacks. A recentering fix (centroid-based reference) is planned for v0.2.
* **Full 1-to-4 subdivision (v0.1.0):** Subdividing all triangles changes the mesh topology and breaks the volumetric shell statistics ($t \approx 0.28$). Half-mesh subdivision retains partial survival (72% TPR) because unsplit triangles preserve the original volumetric moments. Full-subdivision robustness is planned via area-weighted whitened shell statistics in v0.2.
* **Spectral LBO Channel (Experimental Opt-In):** `HybridConfig.enable_spectral` defaults to `False` in v0.1.0. While the cotangent LBO + `Spectra` channel is compiled and available via opt-in (`enable_spectral=True` / `--spectral`), smooth quasi-spherical meshes exhibit eigenvalue crossings under blind recomputation. A fixed-point / detector-as-oracle solver is planned for v0.2.
* **Symmetric Secret Keys by Design:** `submark` intentionally does not ship public-key detection. Exposing a local blind detector to an adversary enables iterative *sensitivity/oracle attacks* that walk to the decision boundary and erase the mark with negligible distortion. Keep master/asset keys private (or behind a rate-limited server endpoint).
* **Open Shells:** Volumetric whitening requires a closed manifold solid; open surfaces automatically fall back to area-weighted surface moments (exact for similarity transforms, approximate for strong anisotropic shear).

---

## Roadmap

* **v0.2 — Multi-Asset & Studio Scale**
  * Stabilized Spectral LBO channel (fixed-point solver + wider Weyl bands) for strong Taubin smoothing / heavy noise survival.
  * `AssetCatalog` bitmask index ($O(K)$ dot-product screening across 50,000+ derived per-asset keys in milliseconds with OpenMP).
  * 1-click **Blender Add-on** powered by `pysubmark`.
  * PBR Texture (DCT) and WAV Audio (STFT) channels.
* **v0.3 — Fragment & Multi-Format Support**
  * **Local Geodesic Patch** channel (multi-scale keypoint detection + $O(2)$-invariant polar-Fourier QIM + split-pair screening) for Boolean unions and cropped fragments.
  * Optional Assimp I/O backend (`.fbx`, `.obj`, `.ply`).

---

## Documentation & Licenses

* **Mathematical & Statistical Proofs:** [docs/MATHEMATICS.md](docs/MATHEMATICS.md)
* **License:** MIT — see [LICENSE](LICENSE)
* **Third-Party Notices:** [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (Eigen compiled with `EIGEN_MPL2_ONLY`, Spectra, cgltf, nanobind, Catch2)