"""Type stubs for the native `_submark` nanobind module (pysubmark 0.1.1)."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Sequence

try:
    from numpy.typing import NDArray
except ImportError:  # pragma: no cover
    NDArray = object

# Mesh buffers: (V, 3) float64 C-contiguous, (F, 3) uint32 C-contiguous.
Verts = NDArray
Tris = NDArray
Key = bytes
Registry = Sequence[tuple[str, Key]]

k_asset_key_bytes: int


class Status(Enum):
    Ok: int
    TooFewVertices: int
    DegenerateGeometry: int
    InvalidConfig: int
    InvalidIndex: int
    BufferSizeMismatch: int
    SolverFailed: int
    UnsupportedFormat: int
    IoError: int


class WhiteningMode(Enum):
    Volumetric: int
    VertexFallback: int


class RadialConfig:
    num_bins: int
    gamma: float
    low_quantile: float
    high_quantile: float
    min_bin_vertices: int
    allow_vertex_fallback: bool
    def __init__(self) -> None: ...


class SpectralConfig:
    num_pairs: int
    lambda_min: float
    band_width: float
    num_modes: int
    qim_delta: float
    embed_passes: int
    tukey_alpha: float
    def __init__(self) -> None: ...


class HybridConfig:
    radial: RadialConfig
    spectral: SpectralConfig
    enable_spectral: bool
    radial_fast_accept_t: float
    def __init__(self) -> None: ...


class EmbedStats:
    whitening_mode: WhiteningMode
    rms_displacement_rel: float
    max_displacement_rel: float
    active_spectral_pairs: int


class DetectionScore:
    radial_t: float
    spectral_z: float
    p_value: float
    active_radial_bins: int
    active_spectral_pairs: int
    whitening_mode: WhiteningMode


class OwnerMatch:
    author_id: str
    score: DetectionScore
    matched: bool


def derive_asset_key(master_key: Key, asset_id: str) -> Key:
    """Per-asset watermark key: BLAKE2b-256 domain separation of (master, asset_id)."""
    ...


def embed_radial(vertices: Verts, triangles: Tris, key: Key, config: RadialConfig = ...) -> tuple[Verts, EmbedStats]: ...


def detect_radial(vertices: Verts, triangles: Tris, key: Key, config: RadialConfig = ...) -> DetectionScore: ...


def embed_hybrid(vertices: Verts, triangles: Tris, key: Key, config: HybridConfig = ...) -> tuple[Verts, EmbedStats]: ...


def detect_hybrid(vertices: Verts, triangles: Tris, key: Key, config: HybridConfig = ...) -> DetectionScore: ...


def identify_owner(
    vertices: Verts,
    triangles: Tris,
    registry: Registry,
    config: HybridConfig = ...,
    family_alpha: float = ...,
) -> list[OwnerMatch]: ...


class AnimConfig:
    resample_frames: int
    min_keyframes: int
    k_min: int
    num_pairs: int
    qim_delta: float
    max_rad_delta: float
    def __init__(self) -> None: ...


class GlbPatchOptions:
    watermark: HybridConfig
    animation: AnimConfig
    clamp_to_accessor_bounds: bool
    min_mesh_vertices: int
    embed_animations: bool
    exclude_ik_bones: bool
    def __init__(self) -> None: ...


class GlbMeshEmbedReport:
    mesh_index: int
    mesh_name: str
    unique_vertices: int
    clamped_vertices: int
    stats: EmbedStats
    status: Status


class GlbAnimEmbedReport:
    animation_index: int
    animation_name: str
    patched_tracks: int
    skipped_tracks: int


class GlbEmbedReport:
    meshes: list[GlbMeshEmbedReport]
    animations: list[GlbAnimEmbedReport]
    patched_mesh_count: int
    patched_track_count: int


class GlbMeshDetectReport:
    mesh_index: int
    mesh_name: str
    unique_vertices: int
    evaluated_components: int  # Union-Find Ctrl+J: 1 + number of evaluated submeshes
    matches: list[OwnerMatch]
    status: Status


class GlbAnimMatch:
    author_id: str
    z_score: float
    p_value: float
    active_pairs: int
    matched: bool


class GlbAnimDetectReport:
    animation_index: int
    animation_name: str
    evaluated_tracks: int
    matches: list[GlbAnimMatch]
    status: Status


class GlbDetectReport:
    meshes: list[GlbMeshDetectReport]
    animations: list[GlbAnimDetectReport]


def embed_glb_buffer(glb_bytes: bytearray, key: Key, options: GlbPatchOptions = ...) -> GlbEmbedReport: ...


def identify_glb_buffer(
    glb_bytes: Key,
    registry: Registry,
    config: HybridConfig = ...,
    family_alpha: float = ...,
    anim_config: AnimConfig = ...,
) -> GlbDetectReport: ...


def embed_glb_file(input_path: str | Path, output_path: str | Path, key: Key, options: GlbPatchOptions = ...) -> GlbEmbedReport: ...


def identify_glb_file(
    input_path: str | Path,
    registry: Registry,
    config: HybridConfig = ...,
    family_alpha: float = ...,
    anim_config: AnimConfig = ...,
) -> GlbDetectReport: ...