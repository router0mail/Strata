// SPDX-License-Identifier: MIT
// fq2_decode.hpp - the FITQ 2.0 weight format decoded to FP32, one portable header without dependencies.
//
// Written from FORMAT.md of github.com/Morrowmake/fitq; section numbers below are that file's.  The format's Apache-2.0
// reference decoder and reader were read before this was written.
//   - the 15 codes fq0p5..fq6 and plain8, one decoder for all
//   - decode_mat: a matrix in the original basis, rotations and signs undone
//   - tables (int8row, packedrow) and block-scaled FP8 / FP4 weights
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::q4lite::fq2 {

enum Code : int8_t {
    kPlain8 = -1,
    kFq0p5 = 0, kFq0p75, kFq1, kFq1p25, kFq1p5, kFq1p75, kFq2, kFq2p5, kFq3, kFq3p5, kFq4, kFq4p5, kFq5, kFq5p5, kFq6,
    kNCodes,
};

// How a step's hashed state becomes its coarse values (2.1).
enum class Family : uint8_t { Lin16, Tern16, U4x8, Q2, Q3, Q4 };

struct CodeInfo {
    const char* name;
    Family      family;
    int         V;          // values per step
    int         L;          // bits of the state window
    int         kS_c;       // coarse bits per step
    int         fine;       // uncoded fine bits per value
    uint32_t    sc, delta;  // value = sc * coarse + delta * fine
    int         W;          // u32 words of a 16x16 tile
    int32_t     centre256;  // centre * 256 (every centre is a multiple of 1/256)
};

inline constexpr CodeInfo kCodes[kNCodes] = {
    {"fq0p5",  Family::Lin16,  16, 32,  8, 0, 1, 0,  4,   384},
    {"fq0p75", Family::Tern16, 16, 32, 12, 0, 1, 0,  6,   256},
    {"fq1",    Family::U4x8,    8, 32,  8, 0, 1, 0,  8,  1920},
    {"fq1p25", Family::Q2,      8, 32, 10, 0, 1, 0, 10,  3840},
    {"fq1p5",  Family::Q2,      8, 32, 12, 0, 1, 0, 12,  3840},
    {"fq1p75", Family::Q2,      4, 32,  7, 0, 1, 0, 14,  3840},
    {"fq2",    Family::Q3,      4, 32,  8, 0, 1, 0, 16,  5760},
    {"fq2p5",  Family::Q3,      4, 32, 10, 0, 1, 0, 20,  5760},
    {"fq3",    Family::Q2,      4, 32,  8, 1, 1, 8, 24,  4864},
    {"fq3p5",  Family::Q2,      4, 24,  6, 2, 1, 4, 28,  5376},
    {"fq4",    Family::Q3,      4, 32,  8, 2, 1, 4, 32,  7296},
    {"fq4p5",  Family::Q3,      4, 32, 10, 2, 1, 4, 36,  7296},
    {"fq5",    Family::Q3,      4, 32,  8, 3, 4, 7, 40, 29312},
    {"fq5p5",  Family::Q3,      4, 24,  6, 4, 3, 4, 44, 24960},
    {"fq6",    Family::Q4,      4, 32,  8, 4, 3, 4, 48, 30720},
};

inline constexpr uint32_t kK0[4]    = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr uint32_t kK1[4]    = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline constexpr bool code_known(int code) { return code >= kPlain8 && code < kNCodes; }

inline const char* code_name(int code) {
    return code == kPlain8 ? "plain8" : code >= 0 && code < kNCodes ? kCodes[code].name : "?";
}

// The code of a name, or kNCodes.
inline int8_t find_code(const char* name) {
    if (std::strcmp(name, "plain8") == 0) return kPlain8;
    for (int8_t c = 0; c < kNCodes; ++c)
        if (std::strcmp(name, kCodes[c].name) == 0) return c;
    return kNCodes;
}

inline constexpr float centre_of(int code) {
    return code == kPlain8 ? 128.0f : float(kCodes[code].centre256) * (1.0f / 256.0f);
}

// ---- sizes ----------------------------------------------------------------------------------------------------------

struct RingWords { int coarse, fine; };

// Words of a ring of n_vals values (3: coarse words first, then the planar fine ones).
inline constexpr RingWords ring_words(int code, int n_vals) {
    const CodeInfo& c  = kCodes[code];
    const int       ns = n_vals / c.V;
    const int       wf = c.fine == 0 ? 0 : c.fine == 1 ? (ns + 7) / 8 : c.fine == 2 ? ns / 4 : c.fine == 3 ? (3 * ns + 7) / 8 : ns / 2;
    return {(ns * c.kS_c + 31) / 32, wf};
}

inline constexpr size_t tile_bytes(int code) { return code == kPlain8 ? 256u : size_t(kCodes[code].W) * 4u; }

// Bytes of an [N, K] matrix's streams (plain8: its u8 values).
inline constexpr size_t streams_bytes(int code, int64_t N, int64_t K) {
    return size_t(N / 16) * size_t(K / 16) * tile_bytes(code);
}

// A packedrow row's words, 0 for a width the code cannot hold (3: packedrow width rules).
inline constexpr int64_t packedrow_words(int code, int64_t d) {
    if (code < 0 || code >= kNCodes || d <= 0 || d % 32 != 0 || (kCodes[code].V == 16 && d % 64 != 0)) return 0;
    const int rem = int(d % 256);
    int64_t   w   = d / 256 * kCodes[code].W;
    if (rem != 0) {
        const int ns = rem / kCodes[code].V;
        if (ns * kCodes[code].kS_c < kCodes[code].L || ns % 4 != 0) return 0;
        const RingWords r = ring_words(code, rem);
        w += r.coarse + r.fine;
    }
    return w;
}

// ---- the decoder ----------------------------------------------------------------------------------------------------

// The state of step t: the L bits that end with the step's own, on a ring of ns * kS_c bits (most significant first).
inline uint32_t ring_state(const uint32_t* w, int ring_bits, int end_bit, int L) {
    int from = end_bit - L;
    if (from < 0) from += ring_bits;
    uint32_t s = 0;
    for (int got = 0; got < L;) {
        const int at   = from & 31;
        int       take = 32 - at;
        if (take > L - got) take = L - got;
        if (take > ring_bits - from) take = ring_bits - from;
        const uint32_t bits = (w[from >> 5] << at) >> (32 - take);
        s = take == 32 ? bits : (s << take) | bits;
        got += take;
        from += take;
        if (from == ring_bits) from = 0;
    }
    return s;
}

// Four coarse values, a byte each: quad q of a step with state s and phase ph.
inline uint32_t coarse_quad(Family f, uint32_t s, int ph, int q) {
    constexpr uint32_t k0F = 0x0F0F0F0Fu, k03 = 0x03030303u;
    const auto nib = [](uint32_t x) { return (x & 0x0F0F0F0Fu) + ((x >> 4) & 0x0F0F0F0Fu); };
    const uint32_t A = s * kK0[ph], B = s * kK1[ph];
    switch (f) {
        case Family::Lin16:  return (A >> (2 * q)) & k03;
        case Family::Tern16: return ((A - ((A >> 1) & 0x55555555u)) >> (2 * q)) & k03;
        case Family::U4x8:   return (A >> (4 * q)) & k0F;
        case Family::Q2:     return nib(q == 0 ? A : B);
        case Family::Q3:     return nib(A) + (B & k0F);
        case Family::Q4:     return nib(A) + nib(B);
    }
    return 0;
}

// Four fine values of step t, a byte each, from a ring's planar fine words (3).
inline uint32_t fine_quad(const uint32_t* wf, int t, int bits) {
    if (bits == 1) return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
    if (bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (bits == 4) return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    // three words hold eight steps: six in bits 0..5 of the lanes, the last two in bits 6 and 7 of the words in order
    const uint32_t* u = wf + 3 * (t >> 3);
    const int       s = t & 7;
    if (s < 6) return (u[s >> 1] >> (3 * (s & 1))) & 0x07070707u;
    uint32_t top = 0;
    for (int i = 0; i < 3; ++i) top |= ((u[i] >> 6) & 0x03030303u) << (2 * i);
    return (top >> (3 * (s - 6))) & 0x07070707u;
}

// A ring of n_vals values (256 for a tile) -> its code values q.
inline void decode_ring(int code, const uint32_t* w, int n_vals, uint8_t* q) {
    const CodeInfo& c    = kCodes[code];
    const int       ns   = n_vals / c.V;
    const int       bits = ns * c.kS_c;
    const uint32_t* wf   = w + ring_words(code, n_vals).coarse;
    for (int t = 0; t < ns; ++t) {
        const uint32_t s = ring_state(w, bits, (t + 1) * c.kS_c, c.L);
        for (int k = 0; k < c.V / 4; ++k) {
            uint32_t v = coarse_quad(c.family, s, t & 3, k);
            if (c.fine != 0) v = v * c.sc + fine_quad(wf, t, c.fine) * c.delta;
            std::memcpy(q + t * c.V + 4 * k, &v, 4);
        }
    }
}

// The unused bits of a ring must be zero (3).  Only its last coarse word can have some: a ring holds a multiple of 32
// values, so fine bits end with a word.
inline bool ring_pad_ok(int code, const uint32_t* w, int n_vals) {
    const int used = n_vals / kCodes[code].V * kCodes[code].kS_c % 32;
    return used == 0 || (w[ring_words(code, n_vals).coarse - 1] << used) == 0;
}

// ---- small numbers --------------------------------------------------------------------------------------------------

inline float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3FFu;
    if (e == 31) return from_bits(s | 0x7F800000u | (m << 13));
    if (e != 0) return from_bits(s | ((e + 112u) << 23) | (m << 13));
    const float v = float(m) * (1.0f / 16777216.0f);
    return s != 0 ? -v : v;
}

inline bool sign_bit(const uint32_t* signs, int64_t i) { return ((signs[i >> 5] >> (i & 31)) & 1u) != 0; }

// Signs and the normalized Hadamard transform of blocks of b (a power of two that divides n).
inline void flip_signs(double* x, int64_t n, const uint32_t* signs) {
    for (int64_t i = 0; i < n; ++i)
        if (sign_bit(signs, i)) x[i] = -x[i];
}

inline void hadamard(double* x, int64_t n, int64_t b) {
    const double root = std::sqrt(double(b));
    for (double* s = x; s < x + n; s += b) {
        for (int64_t h = 1; h < b; h <<= 1)
            for (int64_t o = 0; o < b; o += 2 * h)
                for (int64_t k = 0; k < h; ++k) {
                    const double a = s[o + k], c = s[o + k + h];
                    s[o + k]     = a + c;
                    s[o + k + h] = a - c;
                }
        for (int64_t i = 0; i < b; ++i) s[i] /= root;
    }
}

// ---- matrices -------------------------------------------------------------------------------------------------------

// One matrix [n, k] where a file has it: packed tiles in the order [k/16, n/16, W], plain8 as rows of bytes.
struct Mat {
    const uint8_t*  streams   = nullptr;
    const float*    s_row     = nullptr;  // [n]
    const uint32_t* in_signs  = nullptr;  // null when rot_in == 1
    const uint32_t* out_signs = nullptr;  // null when rot_out == 1
    int64_t         n = 0, k = 0;
    int32_t         rot_in = 1, rot_out = 1;
    float           unit   = 1.0f;
    int8_t          code   = kPlain8;
};

// The value of code value q in the rotated basis (2); plain8's order of the products differs, both are FP32.
inline float value_of(int code, uint32_t q, float unit, float s_row) {
    if (code == kPlain8) return s_row * float(int32_t(q) - 128);
    return ((float(q) - centre_of(code)) * unit) * s_row;
}

// The matrix as stored: FP32 [n, k] in the rotated basis.
inline void decode_mat_rotated(const Mat& m, float* out) {
    uint32_t w[48];
    uint8_t  q[256];
    for (int64_t c = 0; c < m.k / 16; ++c)
        for (int64_t s = 0; s < m.n / 16; ++s) {
            if (m.code != kPlain8) {
                std::memcpy(w, m.streams + size_t(c * (m.n / 16) + s) * tile_bytes(m.code), tile_bytes(m.code));
                decode_ring(m.code, w, 256, q);
            }
            for (int64_t r = 0; r < 16; ++r)
                for (int64_t i = 0; i < 16; ++i) {
                    const int64_t row = 16 * s + r, at = row * m.k + 16 * c + i;
                    out[at] = value_of(m.code, m.code == kPlain8 ? m.streams[at] : q[16 * r + i], m.unit, m.s_row[row]);
                }
        }
}

// The matrix in the original basis: FP32 [n, k], rotations undone in FP64 and rounded once (1.3).
inline void decode_mat(const Mat& m, float* out) {
    decode_mat_rotated(m, out);
    std::vector<double> w(out, out + m.n * m.k), col(size_t(m.n));
    for (int64_t r = 0; r < m.n && m.rot_in > 1; ++r) {
        hadamard(w.data() + r * m.k, m.k, m.rot_in);
        flip_signs(w.data() + r * m.k, m.k, m.in_signs);
    }
    for (int64_t c = 0; c < m.k && m.rot_out > 1; ++c) {
        for (int64_t r = 0; r < m.n; ++r) col[size_t(r)] = w[size_t(r * m.k + c)];
        hadamard(col.data(), m.n, m.rot_out);
        flip_signs(col.data(), m.n, m.out_signs);
        for (int64_t r = 0; r < m.n; ++r) w[size_t(r * m.k + c)] = col[size_t(r)];
    }
    for (size_t i = 0; i < w.size(); ++i) out[i] = float(w[i]);
}

// ---- tables ---------------------------------------------------------------------------------------------------------

inline void decode_int8row(const uint8_t* u, uint16_t scale, int64_t d, float* out) {
    const float s = f16_to_f32(scale);
    for (int64_t i = 0; i < d; ++i) out[i] = s * float(int32_t(u[i]) - 128);
}

inline void decode_packedrow(int code, const uint32_t* w, uint16_t scale, float unit, int64_t d, float* out) {
    const float s = f16_to_f32(scale);
    uint8_t     q[256];
    for (int64_t o = 0; o < d; o += 256, w += kCodes[code].W) {
        const int n = d - o < 256 ? int(d - o) : 256;
        decode_ring(code, w, n, q);
        for (int i = 0; i < n; ++i) out[o + i] = value_of(code, q[i], unit, s);
    }
}

// ---- block-scaled FP8 / FP4 weights (1.3.1) --------------------------------------------------------------------------

// A float of a few bits without its sign: mbits of mantissa, the rest exponent; special values are the callers'.
inline float small_float(uint32_t mag, int mbits, int bias) {
    const int e = int(mag >> mbits), m = int(mag & ((1u << mbits) - 1u));
    return e == 0 ? std::ldexp(float(m), 1 - bias - mbits) : std::ldexp(float((1 << mbits) + m), e - bias - mbits);
}
inline float signed_as(bool negative, float mag) { return negative ? -mag : mag; }

inline float e4m3_to_f32(uint8_t b) { return signed_as(b > 127, b % 128 == 127 ? NAN : small_float(b % 128, 3, 7)); }
inline float e5m2_to_f32(uint8_t b) {
    const uint32_t mag = b % 128;
    return signed_as(b > 127, mag > 124 ? NAN : mag == 124 ? INFINITY : small_float(mag, 2, 15));
}
inline float e2m1_to_f32(uint32_t n) { return signed_as((n & 8u) != 0, small_float(n & 7u, 1, 1)); }
inline float e8m0_to_f32(uint8_t b) {  // the exponent alone; 0 is 2^-127, a subnormal
    if (b == 255) return NAN;
    return b == 0 ? from_bits(1u << 22) : from_bits(uint32_t(b) << 23);
}

enum class BlockFloat : uint8_t { E4M3, E5M2, E2M1 };

// w [N, K] = element * the scale of its block of br rows and bc columns; scale [ceil(N/br), ceil(K/bc)] as FP32.
inline void decode_block_float(BlockFloat f, const uint8_t* data, int64_t N, int64_t K, const float* scale, int64_t br,
                               int64_t bc, float* out) {
    const int64_t per_row = (K + bc - 1) / bc;
    for (int64_t r = 0; r < N; ++r)
        for (int64_t c = 0; c < K; ++c) {
            const float e = f == BlockFloat::E2M1   ? e2m1_to_f32((data[r * (K / 2) + c / 2] >> (4 * (c & 1))) & 15u)
                            : f == BlockFloat::E4M3 ? e4m3_to_f32(data[r * K + c])
                                                    : e5m2_to_f32(data[r * K + c]);
            out[r * K + c] = e * scale[r / br * per_row + c / bc];
        }
}

}  // namespace strata::q4lite::fq2
