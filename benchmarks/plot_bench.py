#!/usr/bin/env python3
"""Generate the README figures for submark using the real pysubmark defaults.

Usage:
  python benchmarks/plot_bench.py path/to/model.glb [--azim 30 --elev 15]
  python benchmarks/plot_bench.py --synthetic          # builds a GLB in %TEMP%

Outputs:
  docs/assets/fidelity_comparison.png  3D triptych (Original | Watermarked |
                                       displacement heatmap), GLB JSON chunk
                                       byte-diff and identify_glb_file score.
  docs/assets/survival_curves.png      2x2 panels using HybridConfig() defaults
                                       (K=32 bins, enable_spectral=False):
                                       quantization sweep, gaussian noise
                                       (5 trials, mean +/- 1 sigma), attack bar
                                       chart, and H0 calibration histogram
                                       (250 derived false keys + Student-t
                                       df = K-1 density).

The input .glb is only read; all patched copies go to a temp directory.
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import PolyCollection

import submark

MASTER = b"submark-demo-master-key-2026"
ASSET_ID = "benchmark-asset"
KEY = submark.derive_asset_key(MASTER, ASSET_ID)
DF = submark.HybridConfig().radial.num_bins - 1  # Student-t degrees of freedom


# --------------------------------------------------------------------------
# GLB parsing / synthetic mesh
# --------------------------------------------------------------------------

def parse_glb(data: bytes):
    """Return (json_dict, bin_chunk) of a GLB, or None if not a GLB."""
    if len(data) < 20 or struct.unpack_from("<I", data, 0)[0] != 0x464C5447:
        return None
    off = 12
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        if ctype == 0x4E4F534A:
            import json
            return json.loads(data[off + 8:off + 8 + clen]), data[off + 8:off + 8 + clen]
        off += 8 + clen
    return None


def json_chunk_bytes(data: bytes) -> bytes:
    off = 12
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        if ctype == 0x4E4F534A:
            return data[off + 8:off + 8 + clen]
        off += 8 + clen
    return b""


def make_synthetic_glb(path: Path) -> None:
    """Radially perturbed icosphere written as a minimal GLB (temp dir only)."""
    import json
    rng = np.random.default_rng(7)
    t = (1 + math.sqrt(5)) / 2
    base = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
            (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
            (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    norm = lambda p: tuple(np.round(np.array(p) / np.linalg.norm(p), 6))
    pts = [norm(p) for p in base]
    idx = {p: i for i, p in enumerate(pts)}
    tris = [(idx[norm(base[a])], idx[norm(base[b])], idx[norm(base[c])]) for a, b, c in faces]

    def midpoint(a, b):
        key = tuple(np.round((np.array(pts[a]) + np.array(pts[b])) / 2, 6))
        if key not in idx:
            idx[key] = len(pts)
            pts.append(key)
        return idx[key]

    for _ in range(3):  # 20 -> 1280 faces, 642 unique vertices
        new_tris = []
        for a, b, c in tris:
            ma, mb, mc = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_tris += [(a, ma, mc), (ma, b, mb), (mc, mb, c), (ma, mb, mc)]
        tris = new_tris

    P = np.array(pts, dtype=np.float64)
    P *= rng.uniform(0.85, 1.15, len(P))[:, None]  # radial perturbation (non-degenerate)
    pos = P.astype(np.float32)
    idx = np.array(tris, dtype=np.uint32).ravel()
    bin_data = pos.tobytes() + idx.tobytes()
    json_obj = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Mesh"}],
        "meshes": [{"name": "Mesh", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes, "target": 34962},
            {"buffer": 0, "byteOffset": pos.nbytes, "byteLength": idx.nbytes, "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
    }
    jbytes = json.dumps(json_obj).encode()
    jbytes += b" " * ((4 - len(jbytes) % 4) % 4)
    total = 12 + 8 + len(jbytes) + 8 + len(bin_data)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x464C5447, 2, total))
        f.write(struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942) + bin_data)


# --------------------------------------------------------------------------
# Mesh attacks (operate on plain vertex/face arrays)
# --------------------------------------------------------------------------

def quantize(verts: np.ndarray, bits: int) -> np.ndarray:
    lo, hi = verts.min(0), verts.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    q = (2 ** bits) - 1
    return lo + np.round((verts - lo) / span * q) / q * span


def affine_shear_mirror_permute(verts: np.ndarray, tris: np.ndarray, rng):
    A = rng.normal(size=(3, 3))
    A = A + 0.5 * np.eye(3)                      # rotation-ish + shear
    A[:, 0] *= -1                                # mirror
    perm = rng.permutation(len(verts))
    inv = np.argsort(perm)
    v2 = verts @ A.T
    v2 = v2[perm]
    t2 = inv[tris]
    t2 = t2[:, ::-1]                             # winding flip
    return v2, t2


def subdivide_1to4(tris: np.ndarray, fraction: float = 1.0, verts: np.ndarray | None = None):
    """Split each triangle into 4 via edge midpoints; `fraction` of them."""
    mid_cache = {}
    new_verts = list(verts) if verts is not None else None

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key in mid_cache:
            return mid_cache[key]
        m = (verts[a] + verts[b]) / 2
        if new_verts is not None:
            mid_cache[key] = len(new_verts)
            new_verts.append(m)
        else:
            mid_cache[key] = -1
        return mid_cache[key]

    out = []
    n = len(tris)
    keep = max(1, int(n * fraction))
    for k in range(n):
        a, b, c = tris[k]
        if k < keep:
            ma = midpoint(int(a), int(b))
            mb = midpoint(int(b), int(c))
            mc = midpoint(int(c), int(a))
            out += [(a, ma, mc), (ma, b, mb), (mc, mb, c), (ma, mb, mc)]
        else:
            out.append((a, b, c))
    if new_verts is not None:
        return np.array(new_verts), np.array(out, dtype=np.uint32)
    return np.array(out, dtype=np.uint32)


# --------------------------------------------------------------------------
# 3D orthographic renderer: PolyCollection + back-face culling + 2 Lambertian lights
# --------------------------------------------------------------------------

def render_3d(ax, verts, faces, azim, elev, face_colors=None, base_color=None):
    az, el = math.radians(azim), math.radians(elev)
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    R = Rx @ Rz
    p = verts @ R.T

    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    n = np.cross(e1, e2)
    ln = np.linalg.norm(n, axis=1)
    nz = ln > 0
    n[nz] /= ln[nz, None]
    nv = n @ R.T
    visible = nv[:, 2] > 0                       # back-face culling (camera at +z)
    faces = faces[visible]
    nv = nv[visible]

    L1 = np.array([0.4, 0.5, 0.8]); L1 /= np.linalg.norm(L1)
    L2 = np.array([-0.6, -0.3, 0.5]); L2 /= np.linalg.norm(L2)
    d1 = np.clip(nv @ L1, 0, None)
    d2 = np.clip(nv @ L2, 0, None)
    shade = 0.25 + 0.6 * d1 + 0.25 * d2

    if face_colors is None:
        base = np.array(base_color if base_color else (0.55, 0.62, 0.72))
        colors = np.clip(base[None, :] * shade[:, None], 0, 1)
        colors = np.hstack([colors, np.ones((len(colors), 1))])
    else:
        colors = face_colors

    order = np.argsort(p[faces].mean(axis=1)[:, 2])  # painter: far first
    polys = p[faces][order][:, :, :2]
    ax.add_collection(PolyCollection(polys, facecolors=colors[order],
                                     edgecolors="none", antialiased=True))
    ax.set_aspect("equal")
    ax.autoscale()
    ax.margins(0.05)
    ax.axis("off")


# --------------------------------------------------------------------------
# Figure 1: fidelity comparison on a real GLB
# --------------------------------------------------------------------------

def fidelity_figure(glb_path: Path, out: Path, azim: float, elev: float) -> dict:
    orig_bytes = Path(glb_path).read_bytes()
    tmp = Path(tempfile.mkdtemp(prefix="submark_bench_"))
    wm_path = tmp / "watermarked.glb"
    report = submark.embed_glb_file(glb_path, wm_path, KEY)
    wm_bytes = wm_path.read_bytes()

    o_json, w_json = json_chunk_bytes(orig_bytes), json_chunk_bytes(wm_bytes)
    json_diff = 0 if o_json == w_json else (
        len(o_json) - len(w_json) if len(o_json) != len(w_json)
        else sum(a != b for a, b in zip(o_json, w_json)))

    ident = submark.identify_glb_file(wm_path, [("owner", KEY)])
    match = ident.meshes[0].matches[0] if ident.meshes else None

    scene_o = trimesh.load(glb_path, force="scene")
    scene_w = trimesh.load(wm_path, force="scene")
    # pick the largest mesh in each scene (same order guaranteed by the patcher)
    def largest(scene):
        best = max(scene.geometry.values(), key=lambda g: len(g.vertices))
        return np.asarray(best.vertices, dtype=np.float64), np.asarray(best.faces, dtype=np.uint32)
    vo, fo = largest(scene_o)
    vw, fw = largest(scene_w)

    bbox_diag = float(np.linalg.norm(vo.max(0) - vo.min(0)))
    disp = np.linalg.norm(vw - vo, axis=1) / bbox_diag * 100.0

    # View the helmet face/visor: azimuth ~0 (front), elevation ~10 (slight downward tilt)
    azim, elev = 0.0, 10.0

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    render_3d(axes[0], vo, fo, azim, elev, base_color=(0.45, 0.55, 0.70))
    axes[0].set_title("Original")
    render_3d(axes[1], vw, fw, azim, elev, base_color=(0.45, 0.55, 0.70))
    axes[1].set_title("Watermarked")

    cmap = plt.get_cmap("inferno")
    fd = disp[fo].mean(axis=1)  # per-face mean displacement
    fcols = cmap(np.clip(fd / max(fd.max(), 1e-9), 0, 1))
    render_3d(axes[2], vo, fo, azim, elev, face_colors=fcols)
    # Use per-vertex max for the title (coherent with the colorbar)
    disp_max = disp.max()
    axes[2].set_title(f"Vertex displacement (max {disp_max:.3f}% of bbox diag)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, max(fd.max(), 1e-9)))
    fig.colorbar(sm, ax=axes[2], label="% of bbox diagonal", shrink=0.8)

    t = match.score.radial_t if match else float("nan")
    p = match.score.p_value if match else float("nan")
    fig.suptitle(
        f"submark fidelity — {Path(glb_path).name} | RMS {report.meshes[0].stats.rms_displacement_rel*100:.4f}% D"
        f" | GLB JSON chunk diff: {json_diff} B | identify: radial_t={t:.2f}, p={p:.2e}",
        fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])  # leave room for suptitle
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "json_diff": json_diff,
        "rms_pct": report.meshes[0].stats.rms_displacement_rel * 100,
        "max_pct": report.meshes[0].stats.max_displacement_rel * 100,
        "radial_t": t,
        "p_value": p,
        "verts": len(vo),
        "patched": report.patched_mesh_count,
    }


# --------------------------------------------------------------------------
# Figure 2: survival curves with real pysubmark defaults
# --------------------------------------------------------------------------

def t_pdf(x, df):
    return math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / \
        math.sqrt(df * math.pi) * (1 + x * x / df) ** (-(df + 1) / 2)


def survival_figure(glb_path: Path | None, out: Path, azim: float, elev: float) -> dict:
    cfg = submark.HybridConfig()
    K = cfg.radial.num_bins
    rng = np.random.default_rng(1234)

    if glb_path is not None:
        scene = trimesh.load(glb_path, force="scene")
        g = max(scene.geometry.values(), key=lambda m: len(m.vertices))
        verts = np.ascontiguousarray(np.asarray(g.vertices, dtype=np.float64))
        tris = np.ascontiguousarray(np.asarray(g.faces, dtype=np.uint32))
    else:
        tmp = Path(tempfile.mkdtemp(prefix="submark_bench_"))
        syn = tmp / "synthetic.glb"
        make_synthetic_glb(syn)
        scene = trimesh.load(syn, force="scene")
        g = max(scene.geometry.values(), key=lambda m: len(m.vertices))
        verts = np.ascontiguousarray(np.asarray(g.vertices, dtype=np.float64))
        tris = np.ascontiguousarray(np.asarray(g.faces, dtype=np.uint32))

    wm, estats = submark.embed_hybrid(verts, tris, KEY, cfg)
    wm = np.asarray(wm, dtype=np.float64)
    D = float(np.linalg.norm(verts, axis=1).mean())

    def score(v, t):
        return submark.detect_hybrid(np.ascontiguousarray(v), np.ascontiguousarray(t), KEY, cfg).radial_t

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flat  # 1-D view so axes[0..3] are Axes, not rows

    # (a) quantization 16 -> 7 bits
    bits = list(range(16, 6, -1))
    tq = [score(quantize(wm, b), tris) for b in bits]
    axes[0].plot(bits, tq, "o-", color="tab:blue")
    axes[0].invert_xaxis()
    axes[0].axhline(cfg.radial_fast_accept_t, color="red", ls="--", lw=1,
                    label=f"accept t = {cfg.radial_fast_accept_t:g}")
    axes[0].set_xlabel("quantization (bits)")
    axes[0].set_ylabel("radial_t")
    axes[0].set_title("(a) Quantization 16 -> 7 bits")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # (b) gaussian noise, 5 trials, mean +/- 1 sigma
    sigmas = [0.002, 0.005, 0.01, 0.02]
    means, stds = [], []
    for s in sigmas:
        trials = [score(wm + rng.normal(0, s * D, wm.shape), tris) for _ in range(5)]
        means.append(np.mean(trials))
        stds.append(np.std(trials, ddof=1))
    axes[1].errorbar(sigmas, means, yerr=stds, fmt="o-", color="tab:orange",
                     label="mean +/- 1 sigma (5 trials)")
    axes[1].set_xscale("log")
    axes[1].axhline(cfg.radial_fast_accept_t, color="red", ls="--", lw=1)
    axes[1].set_xlabel("gaussian noise sigma / D")
    axes[1].set_ylabel("radial_t")
    axes[1].set_title("(b) Gaussian noise (5 trials)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    # (c) attack bars — faithful labels to the actual test
    labels, values, colors = [], [], []

    def add(label, v, c):
        labels.append(label); values.append(v); colors.append(c)

    add("Clean", score(wm, tris), "tab:green")
    v2, t2 = affine_shear_mirror_permute(wm, tris, rng)
    add("Vertex perm + mirror + winding flip", score(v2, t2), "tab:brown")
    hs_v, hs_t = subdivide_1to4(tris, 0.5, wm)
    add("Half-mesh 1-to-4 subdiv", score(hs_v, hs_t), "tab:blue")
    fs_v, fs_t = subdivide_1to4(tris, 1.0, wm)
    add("Full-mesh 1-to-4 subdiv", score(fs_v, fs_t), "tab:cyan")
    add("10-bit quant + vertex perm", score(quantize(v2, 10), t2), "tab:purple")
    add("Unwatermarked", score(verts, tris), "gray")

    ypos = np.arange(len(labels))[::-1]
    axes[2].barh(ypos, values, color=colors)
    axes[2].set_yticks(ypos, labels, fontsize=9)
    axes[2].axvline(cfg.radial_fast_accept_t, color="red", ls="--", lw=1,
                    label=f"accept t = {cfg.radial_fast_accept_t:g}")
    axes[2].axvline(0, color="black", lw=0.8)
    axes[2].set_xlabel("radial_t")
    axes[2].set_title("(c) Attack survival (pysubmark defaults)")
    axes[2].grid(alpha=0.3, axis="x")
    axes[2].legend(fontsize=8)

    # (d) H0 calibration: 250 derived false keys + Student-t(df=K-1) — normalized density
    false_scores = []
    for i in range(250):
        fk = submark.derive_asset_key(MASTER, f"decoy-{i:04d}")
        false_scores.append(submark.detect_hybrid(wm, tris, fk, cfg).radial_t)
    false_scores = np.array(false_scores)
    owner_score = score(wm, tris)

    # Histogram in normalized density (same scale as PDF)
    axes[3].hist(false_scores, bins=30, color="tab:red", alpha=0.55, density=True,
                 label=f"250 false keys (mean {false_scores.mean():.2f}, sd {false_scores.std(ddof=1):.2f})")
    xs = np.linspace(false_scores.min() - 1, max(false_scores.max(), owner_score) + 1, 400)
    # Student-t PDF on the same normalized scale
    axes[3].plot(xs, [t_pdf(x, DF) for x in xs],
                 "k-", lw=1.5, label=f"Student-t PDF (df={DF})")
    axes[3].axvline(owner_score, color="tab:green", ls="-", lw=2,
                    label=f"true owner: radial_t={owner_score:.2f}")
    axes[3].annotate("", xy=(owner_score, axes[3].get_ylim()[1] * 0.9),
                     xytext=(owner_score + 0.02 * (xs[-1] - xs[0]), axes[3].get_ylim()[1] * 0.75),
                     arrowprops=dict(arrowstyle="->", color="tab:green", lw=1.5))
    axes[3].set_xlabel("radial_t under H0 (false keys)")
    axes[3].set_ylabel("density")
    axes[3].set_title("(d) H0 calibration (K=%d, df=%d)" % (K, DF))
    axes[3].grid(alpha=0.3)
    axes[3].legend(fontsize=8)

    fig.suptitle("submark survival curves — HybridConfig() defaults (K=%d, gamma=%.2f, spectral off)"
                 % (K, cfg.radial.gamma), fontsize=13)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)

    return {
        "h0_mean": float(false_scores.mean()),
        "h0_std": float(false_scores.std(ddof=1)),
        "owner": float(owner_score),
        "quant12": tq[bits.index(12)], "quant10": tq[bits.index(10)], "quant8": tq[bits.index(8)],
    }


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("glb", nargs="?", type=Path, help="input .glb model")
    ap.add_argument("--synthetic", action="store_true",
                    help="build a synthetic perturbed-icosphere GLB in a temp dir")
    ap.add_argument("--azim", type=float, default=30.0)
    ap.add_argument("--elev", type=float, default=15.0)
    ap.add_argument("--fidelity-out", type=Path, default=Path("docs/assets/fidelity_comparison.png"))
    ap.add_argument("--survival-out", type=Path, default=Path("docs/assets/survival_curves.png"))
    args = ap.parse_args()

    glb = args.glb
    if args.synthetic or glb is None:
        tmp = Path(tempfile.mkdtemp(prefix="submark_bench_"))
        glb = tmp / "synthetic.glb"
        make_synthetic_glb(glb)
        print(f"synthetic GLB written to {glb}")

    fid = fidelity_figure(glb, args.fidelity_out, args.azim, args.elev)
    surv = survival_figure(glb, args.survival_out, args.azim, args.elev)

    print(f"wrote {args.fidelity_out}")
    print(f"wrote {args.survival_out}")
    print(f"SUMMARY: RMS {fid['rms_pct']:.4f}% D | max {fid['max_pct']:.4f}% D | "
          f"GLB JSON chunk diff: {fid['json_diff']} B | radial_t={fid['radial_t']:.2f} | "
          f"p_value={fid['p_value']:.2e} | patched meshes={fid['patched']} ({fid['verts']} verts) | "
          f"H0 250 false keys: mean={surv['h0_mean']:.2f} sd={surv['h0_std']:.2f} | "
          f"owner radial_t={surv['owner']:.2f} | quant t 12/10/8b = "
          f"{surv['quant12']:.2f}/{surv['quant10']:.2f}/{surv['quant8']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())