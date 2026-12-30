// SPDX-License-Identifier: MIT
// submark — blind radial watermark channel (area-weighted Mahalanobis shells).
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <submark/hybrid.hpp>

namespace submark::detail {
namespace {

// Continued fraction (Lentz) for the regularized incomplete beta I_x(a, b).
double betacf(double a, double b, double x) {
    constexpr int kMaxIter = 200;
    constexpr double kEps = 3e-12;
    constexpr double kFpMin = 1e-30;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < kFpMin) d = kFpMin;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= kMaxIter; ++m) {
        double m2 = 2.0 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::abs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::abs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < kEps) break;
    }
    return h;
}

double regularized_incomplete_beta(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double bt =
        std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log(1.0 - x));
    if (x < (a + 1.0) / (a + b + 2.0)) return bt * betacf(a, b, x) / a;
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

std::pair<double, double> weighted_bounds(const std::vector<double>& radii, const std::vector<double>& weights,
                                          const RadialConfig& cfg) {
    std::vector<size_t> order(radii.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return radii[a] < radii[b]; });
    double total_w = std::accumulate(weights.begin(), weights.end(), 0.0);
    double r_lo = radii[order.front()];
    double r_hi = radii[order.back()];
    double acc = 0.0;
    bool got_lo = false;
    for (size_t idx : order) {
        acc += weights[idx];
        double cdf = acc / total_w;
        if (!got_lo && cdf >= cfg.low_quantile) {
            r_lo = radii[idx];
            got_lo = true;
        }
        if (cdf >= cfg.high_quantile) {
            r_hi = radii[idx];
            break;
        }
    }
    return {r_lo, r_hi};
}

}  // namespace

Status validate_radial_config(const RadialConfig& cfg) {
    if (cfg.num_bins < 8 || (cfg.num_bins % 2) != 0) return Status::InvalidConfig;
    if (cfg.gamma <= 0.0 || cfg.gamma > 0.45) return Status::InvalidConfig;
    if (cfg.low_quantile < 0.0 || cfg.low_quantile > 0.3) return Status::InvalidConfig;
    if (cfg.high_quantile < 0.7 || cfg.high_quantile > 1.0) return Status::InvalidConfig;
    if (cfg.low_quantile >= cfg.high_quantile) return Status::InvalidConfig;
    if (cfg.min_bin_vertices < 1) return Status::InvalidConfig;
    return Status::Ok;
}

// Upper-tail p-value of a one-sample Student t-test:
// p = 0.5 * I_{df/(df+t^2)}(df/2, 1/2) for t >= 0 (symmetric otherwise).
double student_t_upper_tail(double t, int df) {
    if (df <= 0) return 1.0;
    double x = static_cast<double>(df) / (static_cast<double>(df) + t * t);
    double half_ib = 0.5 * regularized_incomplete_beta(0.5 * static_cast<double>(df), 0.5, x);
    return (t >= 0.0) ? half_ib : (1.0 - half_ib);
}

Result<RadialCache> build_radial_cache(MeshView mesh, const RadialConfig& cfg) {
    if (Status s = validate_mesh(mesh); s != Status::Ok) return Result<RadialCache>::failure(s);
    if (Status s = validate_radial_config(cfg); s != Status::Ok) return Result<RadialCache>::failure(s);
    auto wf_res = compute_whitening(mesh.vertices, mesh.triangles, cfg.allow_vertex_fallback);
    if (!wf_res.ok()) return Result<RadialCache>::failure(wf_res.status);

    const size_t n = mesh.vertices.size();
    std::vector<EigenVec3> u(n);
    std::vector<double> r(n);
    for (size_t i = 0; i < n; ++i) {
        EigenVec3 p(mesh.vertices[i].x, mesh.vertices[i].y, mesh.vertices[i].z);
        u[i] = wf_res.value.inv_sqrt_cov * (p - wf_res.value.mean);
        r[i] = u[i].norm();
    }
    auto weights = compute_whitened_vertex_areas(u, mesh.triangles, wf_res.value.mode == WhiteningMode::Volumetric);
    auto [r_lo, r_hi] = weighted_bounds(r, weights, cfg);
    if (r_hi - r_lo < 1e-6) return Result<RadialCache>::failure(Status::DegenerateGeometry);
    return Result<RadialCache>::success(RadialCache{wf_res.value, std::move(r), std::move(weights), r_lo, r_hi});
}

DetectionScore score_radial_cached(const RadialCache& cache, std::span<const std::byte> key, const RadialConfig& cfg) {
    const int K = cfg.num_bins;
    const double bin_w = (cache.r_hi - cache.r_lo) / static_cast<double>(K);
    std::vector<double> sum_wt(static_cast<size_t>(K), 0.0);
    std::vector<double> sum_w(static_cast<size_t>(K), 0.0);
    std::vector<int> count(static_cast<size_t>(K), 0);
    for (size_t i = 0; i < cache.radii.size(); ++i) {
        double ri = cache.radii[i];
        if (ri < cache.r_lo || ri >= cache.r_hi) continue;
        int k = std::clamp(static_cast<int>((ri - cache.r_lo) / bin_w), 0, K - 1);
        double t = (ri - (cache.r_lo + k * bin_w)) / bin_w;
        auto ku = static_cast<size_t>(k);
        sum_wt[ku] += cache.weights[i] * t;
        sum_w[ku] += cache.weights[i];
        count[ku] += 1;
    }

    auto bits = derive_balanced_signs(key, K);
    std::vector<double> bin_means;
    std::vector<int> valid_k;
    for (int k = 0; k < K; ++k) {
        auto ku = static_cast<size_t>(k);
        if (count[ku] >= cfg.min_bin_vertices && sum_w[ku] > 1e-12) {
            bin_means.push_back(sum_wt[ku] / sum_w[ku]);
            valid_k.push_back(k);
        }
    }

    DetectionScore score{};
    score.active_radial_bins = static_cast<int>(valid_k.size());
    score.whitening_mode = cache.frame.mode;
    if (valid_k.size() < 6) return score;

    // One-sample Student t on sign-correlated centered bin means.
    double gmean = std::accumulate(bin_means.begin(), bin_means.end(), 0.0) / static_cast<double>(bin_means.size());
    std::vector<double> x;
    x.reserve(valid_k.size());
    for (size_t i = 0; i < valid_k.size(); ++i)
        x.push_back(bits[static_cast<size_t>(valid_k[i])] * (bin_means[i] - gmean));
    double xbar = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
    double var = 0.0;
    for (double v : x) var += (v - xbar) * (v - xbar);
    var /= static_cast<double>(x.size() - 1);
    double se = std::sqrt(var / static_cast<double>(x.size()));
    score.radial_t = (se > 1e-12) ? (xbar / se) : 0.0;
    score.p_value = student_t_upper_tail(score.radial_t, static_cast<int>(x.size()) - 1);
    return score;
}

}  // namespace submark::detail

namespace submark {

Result<EmbedStats> embed_radial(MeshView mesh, std::span<const std::byte> key, const RadialConfig& cfg,
                                std::span<Vec3d> out) {
    if (out.size() != mesh.vertices.size()) return Result<EmbedStats>::failure(Status::BufferSizeMismatch);
    if (key.empty()) return Result<EmbedStats>::failure(Status::InvalidConfig);

    // Informed Embedding (Cho et al.): instead of a single fixed gamma, solve a
    // per-bin warp exponent alpha_k (bisection) that drives the area-weighted
    // bin mean toward the QIM target 0.5 + bit_k * delta_target, then re-run a
    // second pass against the re-whitened geometry to absorb the few vertices
    // that crossed a bin boundary. This cancels the host-shape interference that
    // caps a fixed-gamma t around 4 on low-poly meshes.
    constexpr double kGammaMax = 0.28;    // |alpha-1| bounded to [1-gMax, 1/(1-gMax)]
    constexpr double kDeltaTarget = 0.07; // per-bit target offset from 0.5
    constexpr int kPasses = 2;

    auto cache_res = detail::build_radial_cache(mesh, cfg);
    if (!cache_res.ok()) return Result<EmbedStats>::failure(cache_res.status);

    const size_t n = mesh.vertices.size();
    std::vector<Vec3d> orig_copy(mesh.vertices.begin(), mesh.vertices.end());
    auto bits = detail::derive_balanced_signs(key, cfg.num_bins);

    // alpha_lo/alpha_hi bracket for the per-bin exponent.
    const double alpha_lo = 1.0 - kGammaMax;
    const double alpha_hi = 1.0 / (1.0 - kGammaMax);

    // Current working geometry in physical space; each pass re-whitens from it.
    std::vector<Vec3d> cur = orig_copy;

    for (int pass = 0; pass < kPasses; ++pass) {
        auto cache = detail::build_radial_cache(MeshView{cur, mesh.triangles}, cfg);
        if (!cache.ok()) return Result<EmbedStats>::failure(cache.status);
        const auto& cc = cache.value;
        const double bin_w = (cc.r_hi - cc.r_lo) / static_cast<double>(cfg.num_bins);

        // Gather per-bin weighted (t, weight) of every vertex under this pass's cache.
        const int K = cfg.num_bins;
        std::vector<std::vector<size_t>> bin_members(static_cast<size_t>(K));
        std::vector<double> bin_wsum(static_cast<size_t>(K), 0.0);
        std::vector<double> rr(n);
        std::vector<double> tt(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            detail::EigenVec3 p(cur[i].x, cur[i].y, cur[i].z);
            detail::EigenVec3 ui = cc.frame.inv_sqrt_cov * (p - cc.frame.mean);
            rr[i] = ui.norm();
            double ri = rr[i];
            if (ri >= cc.r_lo && ri < cc.r_hi && ri >= 1e-12) {
                int k = std::clamp(static_cast<int>((ri - cc.r_lo) / bin_w), 0, K - 1);
                auto ku = static_cast<size_t>(k);
                double start = cc.r_lo + k * bin_w;
                double t = std::clamp((ri - start) / bin_w, 0.0, 1.0);
                tt[i] = t;
                bin_members[ku].push_back(i);
                bin_wsum[ku] += cc.weights[i];
            }
        }

        // Solve each bin's alpha_k by bisection so the weighted post-warp mean
        // equals the target. mean_warp(alpha) = sum(w*t^alpha)/sum(w) is monotone
        // in alpha, so 8 bisection steps are plenty.
        std::vector<double> alpha(static_cast<size_t>(K), 1.0);
        for (int k = 0; k < K; ++k) {
            auto ku = static_cast<size_t>(k);
            if (bin_wsum[ku] <= 1e-12 || bin_members[ku].empty()) continue;
            const double target = 0.5 + bits[ku] * kDeltaTarget;
            auto mean_warp = [&](double a) {
                double num = 0.0;
                for (size_t idx : bin_members[ku]) num += cc.weights[idx] * std::pow(tt[idx], a);
                return num / bin_wsum[ku];
            };
            // For t in (0,1), mean_warp(a) = sum(w*t^a)/sum(w) is strictly
            // DECREASING in a: mean_warp(alpha_lo) is the max, mean_warp(alpha_hi)
            // the min. Bisect to hit the target, invariant mean_warp(lo)>target>
            // mean_warp(hi).
            const double f_max = mean_warp(alpha_lo);
            const double f_min = mean_warp(alpha_hi);
            if (target >= f_max) {
                alpha[ku] = alpha_lo;
            } else if (target <= f_min) {
                alpha[ku] = alpha_hi;
            } else {
                double lo = alpha_lo, hi = alpha_hi;
                for (int it = 0; it < 10; ++it) {
                    double mid = 0.5 * (lo + hi);
                    if (mean_warp(mid) > target) lo = mid;  // mean too high -> raise alpha
                    else hi = mid;                          // mean too low  -> lower alpha
                }
                alpha[ku] = 0.5 * (lo + hi);
            }
        }

        // Apply the warp in whitened space, then re-whiten back to physical space.
        std::vector<Vec3d> u_warped(n);
        for (size_t i = 0; i < n; ++i) {
            detail::EigenVec3 p(cur[i].x, cur[i].y, cur[i].z);
            detail::EigenVec3 ui = cc.frame.inv_sqrt_cov * (p - cc.frame.mean);
            double ri = rr[i];
            if (ri >= cc.r_lo && ri < cc.r_hi && ri >= 1e-12) {
                int k = std::clamp(static_cast<int>((ri - cc.r_lo) / bin_w), 0, K - 1);
                auto ku = static_cast<size_t>(k);
                double start = cc.r_lo + k * bin_w;
                double t = std::clamp((ri - start) / bin_w, 0.0, 1.0);
                double r_new = start + std::pow(t, alpha[ku]) * bin_w;
                ui *= (r_new / ri);
            }
            u_warped[i] = {ui.x(), ui.y(), ui.z()};
        }

        bool force_vtx = (cc.frame.mode == WhiteningMode::VertexFallback);
        auto lock_res = detail::compute_whitening(u_warped, mesh.triangles, true, force_vtx);
        if (!lock_res.ok()) return Result<EmbedStats>::failure(lock_res.status);
        for (size_t i = 0; i < n; ++i) {
            detail::EigenVec3 uw(u_warped[i].x, u_warped[i].y, u_warped[i].z);
            detail::EigenVec3 u_locked = lock_res.value.inv_sqrt_cov * (uw - lock_res.value.mean);
            detail::EigenVec3 pw = cc.frame.mean + cc.frame.sqrt_cov * u_locked;
            cur[i] = {pw.x(), pw.y(), pw.z()};
        }
    }

    for (size_t i = 0; i < n; ++i) out[i] = cur[i];

    auto [rms, max_d] = detail::compute_displacement_metrics(orig_copy, out);
    const auto& mode = cache_res.value.frame.mode;
    return Result<EmbedStats>::success(EmbedStats{mode, rms, max_d, 0});
}

Result<DetectionScore> detect_radial(MeshView mesh, std::span<const std::byte> key, const RadialConfig& cfg) {
    if (key.empty()) return Result<DetectionScore>::failure(Status::InvalidConfig);
    auto cache_res = detail::build_radial_cache(mesh, cfg);
    if (!cache_res.ok()) return Result<DetectionScore>::failure(cache_res.status);
    return Result<DetectionScore>::success(detail::score_radial_cached(cache_res.value, key, cfg));
}

}  // namespace submark