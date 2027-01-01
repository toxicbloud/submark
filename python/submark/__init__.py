"""pysubmark — Python bindings for submark.

Blind affine-invariant 3D mesh watermarking (volumetric Mahalanobis +
LBO spectral), with GLB patching and owner attribution.
"""

from pathlib import Path

from ._submark import (  # noqa: F401
    AnimConfig,
    DetectionScore,
    EmbedStats,
    GlbAnimDetectReport,
    GlbAnimEmbedReport,
    GlbAnimMatch,
    GlbDetectReport,
    GlbEmbedReport,
    GlbMeshDetectReport,
    GlbMeshEmbedReport,
    GlbPatchOptions,
    HybridConfig,
    OwnerMatch,
    RadialConfig,
    SpectralConfig,
    Status,
    WhiteningMode,
    derive_asset_key,
    detect_hybrid,
    detect_radial,
    embed_hybrid,
    embed_radial,
    embed_glb_buffer,
    embed_glb_file,
    identify_glb_buffer,
    identify_glb_file,
    identify_owner,
    k_asset_key_bytes,
)

_ASSETS_DIR = Path(__file__).parent / "assets"


def fox_glb_path() -> Path:
    """Path to the bundled fox.glb test asset (1998 verts, non-watertight).

    The model is by @furwaz (https://github.com/FurWaz) and is bundled
    solely for testing — see assets/NOTICE.md for usage terms.
    """
    return _ASSETS_DIR / "fox.glb"


__all__ = [
    "AnimConfig",
    "DetectionScore",
    "EmbedStats",
    "GlbAnimDetectReport",
    "GlbAnimEmbedReport",
    "GlbAnimMatch",
    "GlbDetectReport",
    "GlbEmbedReport",
    "GlbMeshDetectReport",
    "GlbMeshEmbedReport",
    "GlbPatchOptions",
    "HybridConfig",
    "OwnerMatch",
    "RadialConfig",
    "SpectralConfig",
    "Status",
    "WhiteningMode",
    "derive_asset_key",
    "detect_hybrid",
    "detect_radial",
    "embed_hybrid",
    "embed_radial",
    "embed_glb_buffer",
    "embed_glb_file",
    "identify_glb_buffer",
    "identify_glb_file",
    "identify_owner",
    "k_asset_key_bytes",
    "fox_glb_path",
]