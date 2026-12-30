"""pysubmark — Python bindings for submark.

Blind affine-invariant 3D mesh watermarking (volumetric Mahalanobis +
LBO spectral), with GLB patching and owner attribution.
"""

from ._pysubmark import (  # noqa: F401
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
    detect_hybrid,
    detect_radial,
    embed_hybrid,
    embed_radial,
    identify_glb_file,
    identify_owner,
)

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
    "detect_hybrid",
    "detect_radial",
    "embed_hybrid",
    "embed_radial",
    "identify_glb_file",
    "identify_owner",
]