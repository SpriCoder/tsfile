/*
 * MMTsFile Semantic Vector Wire Codec, Envelope Math & Pruning Instrumentation
 *
 * Wire format ("MMV1", little-endian):
 *   Offset  Size  Field
 *   0       4B    Magic: 'M','M','V','1'
 *   4       2B    uint16_t dim (1..4096)
 *   6       1B    uint8_t dtype (0 = float32, 1 = int8 symmetric quantized)
 *   7       1B    uint8_t flags (reserved = 0)
 *   8       ...   Payload (L2-normalized embedding)
 *
 * Mathematical guarantee (Zero False Negatives):
 *   For unit vectors v_i, q in S^{d-1}, quantized center c_hat, and exact radius
 *     r = max_i ||v_i - c_hat||_2 + eps,
 *   Cauchy-Schwarz yields:
 *     max_i <v_i, q> <= <c_hat, q> + r
 *     min_i <v_i, q> >= <c_hat, q> - r
 *   Hierarchical merge of envelopes (c_1, r_1, n_1) and (c_2, r_2, n_2) into
 *   quantized center c_hat uses the triangle inequality:
 *     r_merged = max(r_1 + ||c_1 - c_hat||_2, r_2 + ||c_2 - c_hat||_2) + eps.
 */

#ifndef COMMON_SEMANTIC_VECTOR_H
#define COMMON_SEMANTIC_VECTOR_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "utils/util_define.h"

namespace common {

static const uint16_t MMV1_MAX_DIM = 4096;
static const uint8_t MMV1_DTYPE_FP32 = 0;
static const uint8_t MMV1_DTYPE_INT8 = 1;
static const uint32_t MMV1_HEADER_SIZE = 8;

// Global atomic pruning counters & semantic split config (defined in global.cc)
extern TSFILE_API std::atomic<uint64_t> g_semantic_chunks_examined;
extern TSFILE_API std::atomic<uint64_t> g_semantic_chunks_pruned;
extern TSFILE_API std::atomic<uint64_t> g_semantic_pages_examined;
extern TSFILE_API std::atomic<uint64_t> g_semantic_pages_pruned;
extern TSFILE_API std::atomic<uint64_t> g_semantic_splits;

extern TSFILE_API std::atomic<float> g_semantic_split_threshold;
extern TSFILE_API std::atomic<uint32_t> g_semantic_split_min_points;
extern TSFILE_API std::atomic<bool> g_semantic_split_flush_chunk;

FORCE_INLINE bool is_mmv1_blob(const char* buf, uint32_t len) {
    return buf != nullptr && len >= MMV1_HEADER_SIZE && buf[0] == 'M' &&
           buf[1] == 'M' && buf[2] == 'V' && buf[3] == '1';
}

FORCE_INLINE bool parse_mmv1_header(const char* buf, uint32_t len,
                                    uint16_t& out_dim, uint8_t& out_dtype) {
    if (!is_mmv1_blob(buf, len)) {
        return false;
    }
    const uint16_t dim =
        static_cast<uint16_t>(static_cast<uint8_t>(buf[4])) |
        (static_cast<uint16_t>(static_cast<uint8_t>(buf[5])) << 8);
    const uint8_t dtype = static_cast<uint8_t>(buf[6]);
    if (dim == 0 || dim > MMV1_MAX_DIM) {
        return false;
    }
    const uint32_t body_len = len - MMV1_HEADER_SIZE;
    if (dtype == MMV1_DTYPE_FP32) {
        if (body_len != static_cast<uint32_t>(dim) * 4U) {
            return false;
        }
    } else if (dtype == MMV1_DTYPE_INT8) {
        if (body_len != 4U + static_cast<uint32_t>(dim)) {
            return false;
        }
    } else {
        return false;
    }
    out_dim = dim;
    out_dtype = dtype;
    return true;
}

inline bool parse_mmv1_vector(const char* buf, uint32_t len,
                              std::vector<float>& out) {
    uint16_t dim = 0;
    uint8_t dtype = 0;
    if (!parse_mmv1_header(buf, len, dim, dtype)) {
        return false;
    }
    out.resize(dim);
    const char* body = buf + MMV1_HEADER_SIZE;
    if (dtype == MMV1_DTYPE_FP32) {
        std::memcpy(out.data(), body, static_cast<size_t>(dim) * sizeof(float));
    } else {
        float scale = 0.0f;
        std::memcpy(&scale, body, sizeof(float));
        const int8_t* q = reinterpret_cast<const int8_t*>(body + sizeof(float));
        for (uint16_t j = 0; j < dim; ++j) {
            out[j] = static_cast<float>(q[j]) * scale;
        }
    }
    return true;
}

inline bool mmv1_cosine_similarity(const char* buf, uint32_t len,
                                   const float* query, uint32_t q_dim,
                                   float& out_sim) {
    uint16_t dim = 0;
    uint8_t dtype = 0;
    if (query == nullptr || !parse_mmv1_header(buf, len, dim, dtype) ||
        static_cast<uint32_t>(dim) != q_dim) {
        return false;
    }
    const char* body = buf + MMV1_HEADER_SIZE;
    double dot = 0.0;
    if (dtype == MMV1_DTYPE_FP32) {
        for (uint16_t j = 0; j < dim; ++j) {
            float v = 0.0f;
            std::memcpy(&v, body + static_cast<size_t>(j) * sizeof(float),
                        sizeof(float));
            dot += static_cast<double>(v) * static_cast<double>(query[j]);
        }
    } else {
        float scale = 0.0f;
        std::memcpy(&scale, body, sizeof(float));
        const int8_t* q = reinterpret_cast<const int8_t*>(body + sizeof(float));
        for (uint16_t j = 0; j < dim; ++j) {
            dot += static_cast<double>(q[j]) * static_cast<double>(query[j]);
        }
        dot *= static_cast<double>(scale);
    }
    out_sim = static_cast<float>(dot);
    return true;
}

inline void quantize_centroid_int8(const std::vector<float>& center,
                                   float& out_scale, int8_t* out_q,
                                   std::vector<float>& out_reconstructed) {
    const size_t d = center.size();
    float max_abs = 0.0f;
    for (size_t j = 0; j < d; ++j) {
        const float a = std::fabs(center[j]);
        if (a > max_abs) max_abs = a;
    }
    out_scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
    out_reconstructed.resize(d);
    const float inv_scale = 1.0f / out_scale;
    for (size_t j = 0; j < d; ++j) {
        long qv = std::lround(center[j] * inv_scale);
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        out_q[j] = static_cast<int8_t>(qv);
        out_reconstructed[j] = static_cast<float>(out_q[j]) * out_scale;
    }
}

struct SemanticAccumulator {
    uint16_t dim = 0;
    uint32_t count = 0;
    std::vector<double> sum;
    std::vector<float> flat_vecs;

    void reset() {
        dim = 0;
        count = 0;
        sum.clear();
        flat_vecs.clear();
    }

    bool add_blob(const char* buf, uint32_t len) {
        std::vector<float> vec;
        if (!parse_mmv1_vector(buf, len, vec)) {
            return false;
        }
        const uint16_t vdim = static_cast<uint16_t>(vec.size());
        if (count == 0) {
            dim = vdim;
            sum.assign(dim, 0.0);
        } else if (dim != vdim) {
            return false;
        }
        for (uint16_t j = 0; j < dim; ++j) {
            sum[j] += static_cast<double>(vec[j]);
        }
        flat_vecs.insert(flat_vecs.end(), vec.begin(), vec.end());
        ++count;
        return true;
    }

    bool finalize(int8_t* out_q, float& out_scale, float& out_radius) const {
        if (count == 0 || dim == 0 || out_q == nullptr) {
            return false;
        }
        std::vector<float> mean(dim);
        const double inv_n = 1.0 / static_cast<double>(count);
        for (uint16_t j = 0; j < dim; ++j) {
            mean[j] = static_cast<float>(sum[j] * inv_n);
        }
        std::vector<float> c_hat;
        quantize_centroid_int8(mean, out_scale, out_q, c_hat);

        double max_dist_sq = 0.0;
        for (uint32_t i = 0; i < count; ++i) {
            const float* v = flat_vecs.data() + static_cast<size_t>(i) * dim;
            double dsq = 0.0;
            for (uint16_t j = 0; j < dim; ++j) {
                const double diff =
                    static_cast<double>(v[j]) - static_cast<double>(c_hat[j]);
                dsq += diff * diff;
            }
            if (dsq > max_dist_sq) max_dist_sq = dsq;
        }
        out_radius = static_cast<float>(std::sqrt(max_dist_sq)) + 1e-5f;
        return true;
    }
};

}  // namespace common

#endif  // COMMON_SEMANTIC_VECTOR_H
