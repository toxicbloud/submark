# submark

Bibliothèque C++20 de tatouage (watermarking) pour maillages 3D et assets
glTF/GLB — avec noyau radiométrique/spectral, canal d'animation par quaternions,
patcheur `.glb` en place et bindings Python `pysubmark`.

> Le nom du projet dans la conversation d'origine était `meshmark` ; tout a été
> renommé **submark** (namespace `submark`, préfixe C `sm_`, macros `SUBMARK_*`).

## Contenu

| Cible | Rôle |
|---|---|
| `submark::core` | Whitening volumétrique, détection radiale (test t de Student), détection spectrale (LBO/Spectra), hybridation, registry `identify_owner` |
| `submark::glb` | Patcheur `.glb` en place (cgltf) : maillages + pistes de rotation d'animation |
| `submark_cli` | CLI `embed / detect / identify` |
| `pysubmark` | Module nanobind, zéro copie (ndarray) |
| `submark_bench` | Bench de survie aux attaques (autonome, n'utilise pas la lib) |

## Algorithmes

- **Radial** : whitening du maillage (frame volumétrique ou fallback sommet),
  bins radiaux, QIM/quantification pilotée par clé → score t de Student en queue
  supérieure, avec quantiles `low/high` et garde `min_bin_vertices`.
- **Spectral** : Laplace-Beltrami opérateur (Spectra), appariement de modes,
  QIM sur bandes propres (`qim_delta`), Z-score agrégé.
- **Hybrid** : combine les deux ; `radial_fast_accept_t` permet d'accepter le
  radial seul et d'éviter le solve spectral.
- **Animation** : DCT-II orthonormé sur les quaternions rééchantillonnés en
  SO(3), QIM par paires sur les bins `k_min+2j`, projection de retour ; filtre
  des os IK (`is_excluded_ik_bone`).

Toutes les fonctions publiques renvoient `submark::Result<T>` avec un `Status`
typé (`Ok`, `TooFewVertices`, `DegenerateGeometry`, `InvalidConfig`,
`InvalidIndex`, `BufferSizeMismatch`, `SolverFailed`, `UnsupportedFormat`, `IoError`).

## Build

Prérequis : CMake ≥ 3.24, compilateur C++20 (MSVC 2022 / clang / gcc).
Les dépendances (Eigen, Spectra, cgltf, nanobind, Catch2…) sont téléchargées via CPM.

```bash
cmake -S . -B build -DSUBMARK_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release
```

Options principales :

```
SUBMARK_BUILD_GLB      ON   # patcheur .glb
SUBMARK_BUILD_CLI      ON   # binaire submark
SUBMARK_BUILD_TESTS    ON   # suite Catch2
SUBMARK_BUILD_BENCH    ON   # bench survie
SUBMARK_BUILD_PYTHON   OFF  # pysubmark
SUBMARK_BUILD_TEXTURE  OFF  # canal textures (non porté, placeholder)
SUBMARK_BUILD_AUDIO    OFF  # canal audio (non porté, placeholder)
SUBMARK_BUILD_ASSIMP   OFF  # backend Assimp (placeholder)
SUBMARK_ENABLE_OPENMP  OFF
```

## Utilisation C++

```cpp
#include <submark/hybrid.hpp>
#include <submark/glb_patcher.hpp>

// Maillage brut
submark::MeshView mesh{verts, tris};
std::vector<submark::Vec3d> out(verts.begin(), verts.end());
auto res = submark::embed_hybrid(mesh, key, cfg, out);
if (res.ok()) { /* res.value.stats */ }

// GLB : patch en place du chunk BIN (JSON/matériaux inchangés)
submark::GlbPatchOptions opts;
opts.watermark.enable_spectral = true;
opts.embed_animations = true;
auto glb = submark::embed_glb_file("in.glb", "out.glb", key, opts);
```

## CLI

La clé est passée par variable d'environnement (par défaut `SUBMARK_KEY`) :

```bash
submark embed   input.glb output.glb --key-env SUBMARK_KEY
submark detect  input.glb output.glb --key-env SUBMARK_KEY
submark identify in.glb registry.txt --alpha 1e-4
```

Flags : `--key-env`, `--alpha`, `--radial-only`, `--no-clamp`.
Registry : une ligne `author_id:secret_key` par auteur, `#` pour commentaires.

## Python (`pysubmark`)

```bash
cmake -S . -B build -DSUBMARK_BUILD_PYTHON=ON
cmake --build build
pip install -e .   # ou PYTHONPATH=python
```

```python
import submark
report = submark.embed_glb_file("in.glb", "out.glb", key)
```

## API C (`include/submark/c_api.h`)

Préfixe `sm_`, ABI C99 stable, macros `SUBMARK_API` / `SUBMARK_SHARED_BUILD` /
`SUBMARK_SHARED_IMPORT`. Fonctions : `sm_embed_hybrid`, `sm_detect_hybrid`,
`sm_identify_owner`, `sm_embed_glb_buffer`, etc.

## Bench

`submark_bench` applique des attaques (quantification, bruit gaussien,
subdivision, décimation, Taubin, affine+shuffle) et mesure la survie ; il exporte
`survival.csv` et `calibration.csv`. Usage :

```bash
submark_bench model.glb      # ou --procedural pour un maillage généré
```

## Formatage

Le code est formaté avec **clang-format** (même formateur que l'extension
C/C++ de VS Code, qui lit le `.clang-format` du dépôt par défaut).
Style appliqué : Google adapté VS Code — 4 espaces, 120 colonnes, accolades
attachées, pointeurs collés au nom.

```bash
clang-format -i --style=file $(git ls-files '*.cpp' '*.hpp' '*.h')
```

## Licence

MIT — voir `LICENSE`.