// SPDX-License-Identifier: MIT
// submark — C API (C99-compatible).

#ifndef SUBMARK_C_API_H
#define SUBMARK_C_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(SUBMARK_SHARED_BUILD)
#define SUBMARK_API __declspec(dllexport)
#elif defined(SUBMARK_SHARED_IMPORT)
#define SUBMARK_API __declspec(dllimport)
#else
#define SUBMARK_API
#endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#define SUBMARK_API __attribute__((visibility("default")))
#else
#define SUBMARK_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Status codes returned by all C API functions. Mirrors submark::Status. */
typedef enum sm_status_t {
    SM_STATUS_OK = 0,
    SM_STATUS_TOO_FEW_VERTICES = 1,
    SM_STATUS_DEGENERATE_GEOMETRY = 2,
    SM_STATUS_INVALID_CONFIG = 3,
    SM_STATUS_INVALID_INDEX = 4,
    SM_STATUS_BUFFER_SIZE_MISMATCH = 5,
    SM_STATUS_SOLVER_FAILED = 6,
    SM_STATUS_UNSUPPORTED_FORMAT = 7,
    SM_STATUS_IO_ERROR = 8,
    SM_STATUS_INVALID_ARGUMENT = 9
} sm_status_t;

/** Moment estimator used to build the affine-invariant whitening frame. */
typedef enum sm_whitening_mode_t { SM_WHITENING_VOLUMETRIC = 0, SM_WHITENING_VERTEX_FALLBACK = 1 } sm_whitening_mode_t;

/** Parameters for the radial Mahalanobis channel. Initialize via
 * sm_radial_config_default(). */
typedef struct sm_radial_config_t {
    int32_t num_bins;
    double gamma;
    double low_quantile;
    double high_quantile;
    int32_t min_bin_vertices;
    bool allow_vertex_fallback;
} sm_radial_config_t;

/** Parameters for the Laplace-Beltrami spectral channel. Initialize via
 * sm_spectral_config_default(). */
typedef struct sm_spectral_config_t {
    int32_t num_pairs;
    double lambda_min;
    double band_width;
    int32_t num_modes;
    double qim_delta;
    int32_t embed_passes;
    double tukey_alpha;
} sm_spectral_config_t;

/** Combined hybrid configuration. Initialize via
 * sm_hybrid_config_default(). */
typedef struct sm_hybrid_config_t {
    sm_radial_config_t radial;
    sm_spectral_config_t spectral;
    bool enable_spectral;
    double radial_fast_accept_t;
} sm_hybrid_config_t;

/** Diagnostics populated on successful watermark embedding. */
typedef struct sm_embed_stats_t {
    sm_whitening_mode_t whitening_mode;
    double rms_displacement_rel;
    double max_displacement_rel;
    int32_t active_spectral_pairs;
} sm_embed_stats_t;

/** Statistical score produced by testing a mesh against one secret key. */
typedef struct sm_detection_score_t {
    double radial_t;
    double spectral_z;
    double p_value;
    int32_t active_radial_bins;
    int32_t active_spectral_pairs;
    sm_whitening_mode_t whitening_mode;
} sm_detection_score_t;

/** Non-owning key entry passed to sm_identify_owner(). */
typedef struct sm_key_entry_t {
    const char* author_id;    /**< Null-terminated UTF-8 author label. */
    const uint8_t* key_bytes; /**< Raw secret key bytes. */
    size_t key_len;           /**< Length of key_bytes in bytes. */
} sm_key_entry_t;

/** Attribution result for one registry entry. */
typedef struct sm_owner_match_t {
    size_t registry_index; /**< Index into the input registry array passed
                              to sm_identify_owner(). */
    sm_detection_score_t score;
    bool matched; /**< True iff score.p_value < family_alpha / registry_count. */
} sm_owner_match_t;

/** Returns default radial channel parameters. */
SUBMARK_API sm_radial_config_t sm_radial_config_default(void);

/** Returns default spectral channel parameters. */
SUBMARK_API sm_spectral_config_t sm_spectral_config_default(void);

/** Returns default hybrid configuration (spectral + radial enabled). */
SUBMARK_API sm_hybrid_config_t sm_hybrid_config_default(void);

/**
 * Returns a static null-terminated diagnostic string for a status code.
 *
 * @param status Status code to format.
 * @return Pointer to a static ASCII string; never NULL.
 */
SUBMARK_API const char* sm_status_string(sm_status_t status);

/**
 * Embeds a hybrid watermark into a spatially welded triangulated mesh.
 *
 * @param vertices_xyz Contiguous array of 3 * vertex_count doubles
 *                     [x0, y0, z0, ...].
 * @param vertex_count Number of unique vertices (must be >= 200).
 * @param triangles_ijk Contiguous array of 3 * triangle_count uint32 indices.
 * @param triangle_count Number of triangles.
 * @param key_bytes Secret key buffer.
 * @param key_len Length of key_bytes in bytes.
 * @param cfg Hybrid configuration; if NULL, defaults from
 *             sm_hybrid_config_default() are used.
 * @param out_vertices_xyz Caller-allocated output buffer of
 *                         3 * vertex_count doubles. May alias vertices_xyz.
 * @param out_stats Optional output diagnostics pointer; may be NULL.
 * @return SM_STATUS_OK on success, or an error status code.
 */
SUBMARK_API sm_status_t sm_embed_hybrid(const double* vertices_xyz, size_t vertex_count, const uint32_t* triangles_ijk,
                                        size_t triangle_count, const uint8_t* key_bytes, size_t key_len,
                                        const sm_hybrid_config_t* cfg, double* out_vertices_xyz,
                                        sm_embed_stats_t* out_stats);

/**
 * Runs blind hybrid detection against a single secret key.
 *
 * @param vertices_xyz Contiguous array of 3 * vertex_count doubles.
 * @param vertex_count Number of unique vertices.
 * @param triangles_ijk Contiguous array of 3 * triangle_count uint32 indices.
 * @param triangle_count Number of triangles.
 * @param key_bytes Secret key buffer.
 * @param key_len Length of key_bytes in bytes.
 * @param cfg Hybrid configuration; if NULL, defaults are used.
 * @param out_score Non-NULL destination receiving the detection score.
 * @return SM_STATUS_OK on success, or an error status code.
 */
SUBMARK_API sm_status_t sm_detect_hybrid(const double* vertices_xyz, size_t vertex_count, const uint32_t* triangles_ijk,
                                         size_t triangle_count, const uint8_t* key_bytes, size_t key_len,
                                         const sm_hybrid_config_t* cfg, sm_detection_score_t* out_score);

/**
 * Scores a suspect mesh against a registry of candidate keys.
 *
 * Results are written into out_matches sorted by ascending p_value. The
 * whitening frame and any required LBO eigenbasis are computed once per call.
 *
 * @param vertices_xyz Contiguous array of 3 * vertex_count doubles.
 * @param vertex_count Number of unique vertices.
 * @param triangles_ijk Contiguous array of 3 * triangle_count uint32 indices.
 * @param triangle_count Number of triangles.
 * @param registry Array of registry_count candidate key entries.
 * @param registry_count Number of entries in registry (must be >= 1).
 * @param cfg Hybrid configuration; if NULL, defaults are used.
 * @param family_alpha Family-wise false-positive threshold across registry
 *                     (e.g. 1e-4).
 * @param out_matches Caller-allocated array of registry_count
 *                    sm_owner_match_t structs.
 * @return SM_STATUS_OK on success, or an error status code.
 */
SUBMARK_API sm_status_t sm_identify_owner(const double* vertices_xyz, size_t vertex_count,
                                          const uint32_t* triangles_ijk, size_t triangle_count,
                                          const sm_key_entry_t* registry, size_t registry_count,
                                          const sm_hybrid_config_t* cfg, double family_alpha,
                                          sm_owner_match_t* out_matches);

/**
 * Patches eligible float32 POSITION buffers in place inside a .glb byte
 * buffer.
 *
 * Returns SM_STATUS_UNSUPPORTED_FORMAT if the library was built with
 * SUBMARK_BUILD_GLB=OFF.
 *
 * @param glb_bytes Mutable buffer holding a complete .glb file; modified in
 *                  place on success.
 * @param glb_len Size of glb_bytes in bytes.
 * @param key_bytes Secret key buffer.
 * @param key_len Length of key_bytes in bytes.
 * @param cfg Hybrid configuration; if NULL, defaults are used.
 * @param clamp_to_accessor_bounds If true, clamps positions to JSON accessor
 *                                 [min, max].
 * @param out_patched_meshes Optional pointer receiving the count of modified
 *                            meshes; may be NULL.
 * @return SM_STATUS_OK on success, or an error status code.
 */
SUBMARK_API sm_status_t sm_embed_glb_buffer(uint8_t* glb_bytes, size_t glb_len, const uint8_t* key_bytes,
                                            size_t key_len, const sm_hybrid_config_t* cfg,
                                            bool clamp_to_accessor_bounds, size_t* out_patched_meshes);

#ifdef __cplusplus
}
#endif

#endif /* SUBMARK_C_API_H */