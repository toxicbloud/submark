// SPDX-License-Identifier: MIT
// submark — mesh validation, geometry metrics and affine-invariant whitening.
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <Eigen/Eigenvalues>
#include <numeric>

namespace submark::detail {
namespace {

inline EigenVec3 to_eigen(const Vec3d& v) noexcept { return {v.x, v.y, v.z}; }

bool build_frame(const EigenVec3& mean, const EigenMat3& cov, WhiteningMode mode, WhiteningFrame& out) {
    EigenMat3 sym = 0.5 * (cov + cov.transpose());
    Eigen::SelfAdjointEigenSolver<EigenMat3> es(sym);
    if (es.info() != Eigen::Success) return false;
    EigenVec3 ev = es.eigenvalues();
    // Reject singular covariance: planar or collinear point clouds carry no
    // invertible whitening transform.
    if (ev(2) <= 0.0 || ev(0) <= 1e-10 * ev(2)) return false;
    EigenMat3 Q = es.eigenvectors();
    EigenVec3 s = ev.cwiseSqrt();
    EigenVec3 inv_s = s.cwiseInverse();
    out.mean = mean;
    out.sqrt_cov = Q * s.asDiagonal() * Q.transpose();
    out.inv_sqrt_cov = Q * inv_s.asDiagonal() * Q.transpose();
    out.mode = mode;
    return true;
}

}  // namespace

Status validate_mesh(MeshView mesh) {
    if (mesh.vertices.size() < 200) return Status::TooFewVertices;
    const size_t n = mesh.vertices.size();
    for (const auto& t : mesh.triangles) {
        if (t[0] >= n || t[1] >= n || t[2] >= n) return Status::InvalidIndex;
    }
    return Status::Ok;
}

double compute_mesh_diag(std::span<const Vec3d> verts) {
    if (verts.empty()) return 0.0;
    EigenVec3 lo = to_eigen(verts[0]);
    EigenVec3 hi = lo;
    for (const auto& v : verts) {
        EigenVec3 p = to_eigen(v);
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
    }
    return (hi - lo).norm();
}

std::pair<double, double> compute_displacement_metrics(std::span<const Vec3d> orig, std::span<const Vec3d> modified) {
    double diag = compute_mesh_diag(orig);
    if (diag <= 1e-15 || orig.empty()) return {0.0, 0.0};
    double sum_sq = 0.0;
    double max_d = 0.0;
    for (size_t i = 0; i < orig.size(); ++i) {
        double d = (to_eigen(modified[i]) - to_eigen(orig[i])).norm() / diag;
        sum_sq += d * d;
        max_d = std::max(max_d, d);
    }
    return {std::sqrt(sum_sq / static_cast<double>(orig.size())), max_d};
}

Result<WhiteningFrame> compute_whitening(std::span<const Vec3d> verts, std::span<const Tri32> tris,
                                         bool allow_vertex_fallback, bool force_vertex_only) {
    double diag = compute_mesh_diag(verts);
    if (diag <= 1e-15) return Result<WhiteningFrame>::failure(Status::DegenerateGeometry);

    if (!force_vertex_only && tris.size() >= 4) {
        // Reference point for the signed-volume moments. Must be
        // permutation-invariant and transform affinely with the vertices:
        // the centroid mean is strictly affine-equivariant (under x -> A x + t
        // every per-triangle determinant scales by det(A), which cancels in
        // mu_rel = m1/total_vol and cov = M2/total_vol - mu mu^T), while
        // verts[0] would break both invariances on open meshes.
        EigenVec3 pref = EigenVec3::Zero();
        for (const auto& p : verts) {
            pref += to_eigen(p);
        }
        if (!verts.empty()) {
            pref /= static_cast<double>(verts.size());
        }

        double total_vol = 0.0;
        EigenVec3 m1 = EigenVec3::Zero();
        EigenMat3 M2 = EigenMat3::Zero();
        for (const auto& t : tris) {
            EigenVec3 a = to_eigen(verts[t[0]]) - pref;
            EigenVec3 b = to_eigen(verts[t[1]]) - pref;
            EigenVec3 c = to_eigen(verts[t[2]]) - pref;
            double vt = a.dot(b.cross(c)) / 6.0;
            total_vol += vt;
            EigenVec3 s = a + b + c;
            m1 += (vt * 0.25) * s;
            M2.noalias() +=
                (vt / 20.0) * (a * a.transpose() + b * b.transpose() + c * c.transpose() + s * s.transpose());
        }
        if (std::abs(total_vol) > 1e-9 * diag * diag * diag) {
            EigenVec3 mu_rel = m1 / total_vol;
            EigenMat3 cov = (M2 / total_vol) - (mu_rel * mu_rel.transpose());
            WhiteningFrame wf;
            if (build_frame(pref + mu_rel, cov, WhiteningMode::Volumetric, wf))
                return Result<WhiteningFrame>::success(wf);
        }
        if (!allow_vertex_fallback) return Result<WhiteningFrame>::failure(Status::DegenerateGeometry);
    }

    // Vertex-moment fallback for open or non-manifold meshes.
    EigenVec3 mean = EigenVec3::Zero();
    for (const auto& v : verts) mean += to_eigen(v);
    mean /= static_cast<double>(verts.size());
    EigenMat3 cov = EigenMat3::Zero();
    for (const auto& v : verts) {
        EigenVec3 d = to_eigen(v) - mean;
        cov.noalias() += d * d.transpose();
    }
    cov /= static_cast<double>(verts.size());
    WhiteningFrame wf;
    if (!build_frame(mean, cov, WhiteningMode::VertexFallback, wf))
        return Result<WhiteningFrame>::failure(Status::DegenerateGeometry);
    return Result<WhiteningFrame>::success(wf);
}

std::vector<double> compute_whitened_vertex_areas(const std::vector<EigenVec3>& u, std::span<const Tri32> tris,
                                                  bool area_weighted) {
    if (!area_weighted || tris.empty()) return std::vector<double>(u.size(), 1.0);
    std::vector<double> w(u.size(), 0.0);
    for (const auto& t : tris) {
        double share = 0.5 * (u[t[1]] - u[t[0]]).cross(u[t[2]] - u[t[0]]).norm() / 3.0;
        w[t[0]] += share;
        w[t[1]] += share;
        w[t[2]] += share;
    }
    double sum_w = std::accumulate(w.begin(), w.end(), 0.0);
    if (sum_w <= 1e-12) std::fill(w.begin(), w.end(), 1.0);
    return w;
}

}  // namespace submark::detail