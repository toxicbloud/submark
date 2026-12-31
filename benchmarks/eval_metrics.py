#!/usr/bin/env python3
"""Scientific TP / FN / TN / FP, ROC-AUC, and Bonferroni FWER benchmark for submark.

Evaluates:
  - Positive trials (H1): N_pos independent derived keys embedded & attacked.
  - Clean null (H0_clean): N_neg_clean keys tested on the unwatermarked mesh.
  - Cross-key null (H0_wrong): N_neg_wm wrong keys tested on watermarked meshes.
  - End-to-end 100-author Bonferroni attribution (identify_owner) & empirical FWER.

Usage:
  python benchmarks/eval_metrics.py path/to/DamagedHelmet.glb
  python benchmarks/eval_metrics.py --synthetic --pos-trials 50 --neg-trials 500
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import trimesh

import submark


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Statistics (Wilson CI, Clopper-Pearson, Mann-Whitney AUC)
# ---------------------------------------------------------------------------

def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_zero_upper_bound_95(n: int) -> float:
    """Exact one-sided 95% Clopper-Pearson upper bound when k = 0 failures/FPs."""
    return 1.0 - (0.05 ** (1.0 / max(n, 1)))


def roc_auc_mann_whitney(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact ROC-AUC handling ties via average ranks (no scipy/sklearn required)."""
    all_scores = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(all_scores, kind="mergesort")
    sorted_s = all_scores[order]

    n_total = len(sorted_s)
    ranks = np.empty(n_total, dtype=np.float64)
    i = 0
    while i < n_total:
        j = i + 1
        while j < n_total and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-based average rank
        ranks[order[i:j]] = avg_rank
        i = j

    m = len(pos_scores)
    n = len(neg_scores)
    u = float(np.sum(ranks[:m])) - 0.5 * m * (m + 1)
    return u / (m * n)


# ---------------------------------------------------------------------------
# Mesh Loading & Attacks
# ---------------------------------------------------------------------------

def make_synthetic_mesh(subdivisions: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    r = (
        1.0
        + 0.35 * np.sin(2.0 * v[:, 0] + 0.5) * np.cos(2.0 * v[:, 1])
        + 0.25 * np.cos(3.0 * v[:, 2] - v[:, 0])
        + 0.18 * (v[:, 0] * v[:, 1] + 0.6 * v[:, 2] ** 2)
        + 0.12 * np.sin(5.0 * v[:, 1] + 3.0 * v[:, 0])
    )
    v_def = np.column_stack([v[:, 0] * r * 1.4, v[:, 1] * r * 0.9, v[:, 2] * r * 1.15])
    return np.ascontiguousarray(v_def, dtype=np.float64), np.ascontiguousarray(mesh.faces, dtype=np.uint32)


def load_largest_welded_mesh(path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    loaded = trimesh.load(str(path), force="scene", process=False)
    best_mesh = None
    best_n = -1
    for node_name in loaded.graph.nodes_geometry:
        mat, geom_name = loaded.graph[node_name]
        geom = loaded.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        if len(geom.vertices) > best_n:
            v = np.asarray(geom.vertices, dtype=np.float64)
            if mat is not None:
                vh = np.hstack([v, np.ones((len(v), 1), dtype=np.float64)])
                v = (vh @ mat.T)[:, :3]
            best_mesh = trimesh.Trimesh(vertices=v, faces=geom.faces, process=True)
            best_n = len(geom.vertices)
    if best_mesh is None:
        raise ValueError(f"No valid triangle mesh found in {path}")
    return (
        np.ascontiguousarray(best_mesh.vertices, dtype=np.float64),
        np.ascontiguousarray(best_mesh.faces, dtype=np.uint32),
        path.name,
    )


def bbox_diag(v: np.ndarray) -> float:
    return float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))


def atk_quantize(v: np.ndarray, f: np.ndarray, bits: int) -> Tuple[np.ndarray, np.ndarray]:
    vmin = v.min(axis=0)
    span = np.maximum(v.max(axis=0) - vmin, 1e-12)
    levels = float((1 << bits) - 1)
    q = np.round(((v - vmin) / span) * levels) / levels
    return np.ascontiguousarray(vmin + q * span, dtype=np.float64), f


def atk_noise(v: np.ndarray, f: np.ndarray, sigma_rel: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    d = bbox_diag(v)
    return np.ascontiguousarray(v + rng.normal(0.0, sigma_rel * d, size=v.shape), dtype=np.float64), f


def atk_affine_mirror_perm(v: np.ndarray, f: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    # Random invertible affine matrix with guaranteed non-trivial scale/shear/reflection
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    scales = rng.uniform(0.6, 2.5, size=3)
    scales[0] *= -1.0  # force reflection (det < 0)
    shear = np.eye(3)
    shear[0, 1] = rng.uniform(-0.4, 0.4)
    shear[1, 2] = rng.uniform(-0.4, 0.4)
    A = Q @ np.diag(scales) @ shear
    shift = rng.uniform(-50.0, 50.0, size=3)
    va = v @ A.T + shift

    perm = rng.permutation(len(v))
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(v), dtype=perm.dtype)
    return (
        np.ascontiguousarray(va[perm], dtype=np.float64),
        np.ascontiguousarray(inv[f][:, [0, 2, 1]], dtype=np.uint32),
    )


def atk_subdivide_1to4(v: np.ndarray, f: np.ndarray, half_only: bool) -> Tuple[np.ndarray, np.ndarray]:
    x_med = float(np.median(v[:, 0]))
    v_list = v.tolist()
    edge_mid: Dict[Tuple[int, int], int] = {}

    def mid(a: int, b: int) -> int:
        k = (a, b) if a < b else (b, a)
        if k in edge_mid:
            return edge_mid[k]
        idx = len(v_list)
        v_list.append([
            0.5 * (v_list[a][0] + v_list[b][0]),
            0.5 * (v_list[a][1] + v_list[b][1]),
            0.5 * (v_list[a][2] + v_list[b][2]),
        ])
        edge_mid[k] = idx
        return idx

    nf: List[Tuple[int, int, int]] = []
    for tri in f:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        cx = (v[i0, 0] + v[i1, 0] + v[i2, 0]) / 3.0
        if half_only and cx <= x_med:
            nf.append((i0, i1, i2))
        else:
            a, b, c = mid(i0, i1), mid(i1, i2), mid(i2, i0)
            nf.extend([(i0, a, c), (a, i1, b), (c, b, i2), (a, b, c)])
    return np.ascontiguousarray(v_list, dtype=np.float64), np.ascontiguousarray(nf, dtype=np.uint32)


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Compute TP/FN/TN/FP, ROC-AUC, and FWER stats for submark.")
    ap.add_argument("mesh", nargs="?", type=Path, default=None, help="Input .glb/.obj/.ply mesh")
    ap.add_argument("--synthetic", action="store_true", help="Use built-in synthetic closed mesh (2,562 verts)")
    ap.add_argument("--pos-trials", type=int, default=50, help="Independent watermarked keys per attack")
    ap.add_argument("--neg-trials", type=int, default=500, help="Null tests per H0 regime (clean + wrong-key)")
    ap.add_argument("--alpha", type=float, default=1e-4, help="Decision p-value threshold alpha")
    ap.add_argument("--registry-size", type=int, default=100, help="Authors in Bonferroni attribution test")
    ap.add_argument("--registry-trials", type=int, default=20, help="Trials for 100-author attribution")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    if args.mesh is None and not args.synthetic:
        ap.error("Provide a mesh path or --synthetic.")

    t0 = time.perf_counter()
    if args.mesh is not None:
        verts, faces, label = load_largest_welded_mesh(args.mesh)
    else:
        verts, faces = make_synthetic_mesh(subdivisions=4)
        label = "synthetic_organic (2,562 verts)"

    cfg = submark.HybridConfig()
    cfg.enable_spectral = False
    rng = np.random.default_rng(20261231)

    # 1. Pre-embed N_pos independent studio keys
    pos_keys: List[bytes] = []
    wm_meshes: List[np.ndarray] = []
    rms_list: List[float] = []
    for i in range(args.pos_trials):
        k = submark.derive_asset_key(b"eval_master_pos_2026", f"asset_pos_{i:04d}")
        wm_v, st = submark.embed_hybrid(verts, faces, k, cfg)
        pos_keys.append(k)
        wm_meshes.append(np.asarray(wm_v, dtype=np.float64))
        rms_list.append(st.rms_displacement_rel)

    # 2. Null Regime A: H0_clean (unwatermarked mesh vs N_neg keys)
    h0_clean_t = np.empty(args.neg_trials, dtype=np.float64)
    h0_clean_p = np.empty(args.neg_trials, dtype=np.float64)
    for i in range(args.neg_trials):
        k = submark.derive_asset_key(b"eval_master_h0_clean", f"clean_neg_{i:04d}")
        sc = submark.detect_hybrid(verts, faces, k, cfg)
        h0_clean_t[i] = sc.radial_t
        h0_clean_p[i] = sc.p_value

    # 3. Null Regime B: H0_wrong (watermarked meshes vs wrong studio keys)
    h0_wrong_t = np.empty(args.neg_trials, dtype=np.float64)
    h0_wrong_p = np.empty(args.neg_trials, dtype=np.float64)
    for i in range(args.neg_trials):
        mesh_idx = i % len(wm_meshes)
        k_wrong = submark.derive_asset_key(b"eval_master_h0_wrong", f"wrong_neg_{i:04d}")
        sc = submark.detect_hybrid(wm_meshes[mesh_idx], faces, k_wrong, cfg)
        h0_wrong_t[i] = sc.radial_t
        h0_wrong_p[i] = sc.p_value

    h0_all_t = np.concatenate([h0_clean_t, h0_wrong_t])
    h0_all_p = np.concatenate([h0_clean_p, h0_wrong_p])
    fp_clean = int(np.sum(h0_clean_p < args.alpha))
    fp_wrong = int(np.sum(h0_wrong_p < args.alpha))
    fp_total = fp_clean + fp_wrong
    tn_total = len(h0_all_p) - fp_total

    # 4. Attack Suite (H1)
    attacks: List[Tuple[str, Callable[[np.ndarray, np.ndarray, np.random.Generator], Tuple[np.ndarray, np.ndarray]]]] = [
        ("Clean (no attack)",               lambda v, f, r: (v, f)),
        ("Affine + shear + mirror + perm",  lambda v, f, r: atk_affine_mirror_perm(v, f, r)),
        ("Quantization 12-bit",             lambda v, f, r: atk_quantize(v, f, 12)),
        ("Quantization 10-bit",             lambda v, f, r: atk_quantize(v, f, 10)),
        ("Quantization 8-bit",              lambda v, f, r: atk_quantize(v, f, 8)),
        ("Gaussian noise (σ = 0.05% D)",    lambda v, f, r: atk_noise(v, f, 5e-4, r)),
        ("Gaussian noise (σ = 0.10% D)",    lambda v, f, r: atk_noise(v, f, 1e-3, r)),
        ("Half-mesh 1-to-4 subdiv",         lambda v, f, r: atk_subdivide_1to4(v, f, True)),
        ("Full-mesh 1-to-4 subdiv",         lambda v, f, r: atk_subdivide_1to4(v, f, False)),
        ("10-bit quant + affine + perm",    lambda v, f, r: atk_affine_mirror_perm(*atk_quantize(v, f, 10), r)),
    ]

    attack_results = []
    for name, fn in attacks:
        ts = np.empty(args.pos_trials, dtype=np.float64)
        ps = np.empty(args.pos_trials, dtype=np.float64)
        for i in range(args.pos_trials):
            va, fa = fn(wm_meshes[i], faces, rng)
            sc = submark.detect_hybrid(va, fa, pos_keys[i], cfg)
            ts[i] = sc.radial_t
            ps[i] = sc.p_value
        tp = int(np.sum(ps < args.alpha))
        fn_cnt = args.pos_trials - tp
        tpr = tp / args.pos_trials
        ci_lo, ci_hi = wilson_ci_95(tp, args.pos_trials)
        auc = roc_auc_mann_whitney(ts, h0_all_t)
        attack_results.append({
            "attack": name,
            "tp": tp,
            "fn": fn_cnt,
            "tpr": tpr,
            "ci95": [ci_lo, ci_hi],
            "auc": auc,
            "median_t": float(np.median(ts)),
            "median_p": float(np.median(ps)),
        })

    # 5. End-to-end 100-author Bonferroni attribution (identify_owner)
    decoy_registry = [
        (f"author_{i:03d}", submark.derive_asset_key(b"studio_reg_2026", f"author_{i:03d}"))
        for i in range(args.registry_size)
    ]
    reg_hits = 0
    reg_wrong_matches = 0
    for t_idx in range(args.registry_trials):
        owner_idx = t_idx % args.registry_size
        owner_id, owner_key = decoy_registry[owner_idx]
        wm_v, _ = submark.embed_hybrid(verts, faces, owner_key, cfg)
        va, fa = atk_affine_mirror_perm(np.asarray(wm_v, dtype=np.float64), faces, rng)
        matches = submark.identify_owner(va, fa, decoy_registry, cfg, args.alpha)
        if matches[0].author_id == owner_id and matches[0].matched:
            reg_hits += 1
        reg_wrong_matches += sum(1 for m in matches if m.author_id != owner_id and m.matched)

    # Also test unwatermarked mesh against the 100-author registry
    clean_reg_matches = submark.identify_owner(verts, faces, decoy_registry, cfg, args.alpha)
    clean_reg_fp = sum(1 for m in clean_reg_matches if m.matched)

    elapsed = time.perf_counter() - t0

    # --- Print Markdown Report ---
    print(f"\n### Empirical Detection Metrics — `{label}`")
    print(
        f"- **Geometry:** {len(verts):,} vertices, {len(faces):,} faces | "
        f"**Config:** `K={cfg.radial.num_bins}`, `enable_spectral=False`, `α={args.alpha:.0e}`\n"
        f"- **Fidelity:** Mean RMS = `{np.mean(rms_list)*100:.3f}% D` (max across {args.pos_trials} keys = `{np.max(rms_list)*100:.3f}% D`)\n"
        f"- **Runtime:** {elapsed:.1f}s\n"
    )

    print("#### 1. Null Calibration ($H_0$ — False Positives)\n")
    print("| Null Regime | Trials | FP | TN | Empirical FPR | 95% Upper Bound | Mean $t$ | Std $t$ |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for rname, arr_t, fp_c in [
        ("$H_{0,\\text{clean}}$ (unwatermarked mesh)", h0_clean_t, fp_clean),
        ("$H_{0,\\text{wrong}}$ (watermarked, wrong key)", h0_wrong_t, fp_wrong),
        ("**Pooled $H_0$**", h0_all_t, fp_total),
    ]:
        n_r = len(arr_t)
        tn_c = n_r - fp_c
        ub = exact_zero_upper_bound_95(n_r) if fp_c == 0 else wilson_ci_95(fp_c, n_r)[1]
        print(
            f"| {rname} | {n_r} | {fp_c} | {tn_c} | {fp_c/n_r*100:.2f}% | "
            f"≤ {ub*100:.2f}% | {arr_t.mean():+.3f} | {arr_t.std(ddof=1):.3f} |"
        )

    print("\n#### 2. True Positive Rate & ROC-AUC by Attack ($H_1$, $N = " + str(args.pos_trials) + "$ keys)\n")
    print("| Scenario | TP / FN | TPR (95% Wilson CI) | ROC-AUC | Median $t$ | Median $p$-value |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in attack_results:
        lo, hi = r["ci95"]
        print(
            f"| {r['attack']} | {r['tp']} / {r['fn']} | "
            f"**{r['tpr']*100:.1f}%** [{lo*100:.1f}%, {hi*100:.1f}%] | "
            f"{r['auc']:.4f} | {r['median_t']:.2f} | `{r['median_p']:.2e}` |"
        )

    print(
        f"\n#### 3. End-to-End {args.registry_size}-Author Bonferroni Attribution (`α_family = {args.alpha:.0e}`)\n"
        f"- **Affine + mirror + perm Top-1 exact attribution:** `{reg_hits}/{args.registry_trials}` "
        f"({reg_hits/args.registry_trials*100:.1f}%)\n"
        f"- **Cross-author false attributions:** `{reg_wrong_matches}/{args.registry_trials * (args.registry_size - 1)}`\n"
        f"- **Unwatermarked mesh false attributions:** `{clean_reg_fp}/{args.registry_size}`"
    )

    if args.json_out is not None:
        payload = {
            "asset": label,
            "vertices": int(len(verts)),
            "faces": int(len(faces)),
            "alpha": args.alpha,
            "rms_mean_rel": float(np.mean(rms_list)),
            "h0": {
                "clean": {"n": args.neg_trials, "fp": fp_clean, "mean_t": float(h0_clean_t.mean()), "std_t": float(h0_clean_t.std(ddof=1))},
                "wrong_key": {"n": args.neg_trials, "fp": fp_wrong, "mean_t": float(h0_wrong_t.mean()), "std_t": float(h0_wrong_t.std(ddof=1))},
                "pooled": {"n": len(h0_all_p), "fp": fp_total, "tn": tn_total},
            },
            "attacks": attack_results,
            "registry_bonferroni": {
                "registry_size": args.registry_size,
                "trials": args.registry_trials,
                "top1_hits": reg_hits,
                "wrong_author_fps": reg_wrong_matches,
                "clean_mesh_fps": clean_reg_fp,
            },
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[OK] Wrote JSON metrics to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())