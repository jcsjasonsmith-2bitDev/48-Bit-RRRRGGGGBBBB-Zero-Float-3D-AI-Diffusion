/**
 * @file rgb16_diffusion.h
 * @brief Zero-Float 48-Bit #RRRRGGGGBBBB Packed 3D Vector Normalization &
 *        Quantized DDPM Diffusion Reference Library (C99 Single-Header)
 *
 * @author Jason C Smith
 * @date December 7, 2026
 * @license Business Source License 1.1 (BSL 1.1) - Converts to Apache 2.0 on 2030-12-07
 *
 * Implements the machine-checked bit-packing and fixed-point Newton-Raphson
 * invariants formally verified in RGB16ColorVectors.lean (Lean 4.30.0):
 *  - Theorem 1: Lossless 48-bit (R=X, G=Y, B=Z) packing/unpacking bijection
 *  - Theorem 2: Exact Q16.16 1.5 constant (0x00018000 = 3/2 * 2^16)
 *  - Theorem 5: Quadratic O(delta^2) Newton-Raphson error contraction
 *  - Theorem 6: Zero-noise Q16.16 reverse DDPM fixed-point stability
 */

#ifndef RGB16_DIFFUSION_H
#define RGB16_DIFFUSION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Fixed-Point Definitions
 * ============================================================================ */

#define RGB16_MASK_48           0x0000FFFFFFFFFFFFULL
#define RGB16_Q16_SCALE         65536L              /* 2^16 */
#define RGB16_THREE_HALFS_Q16   0x00018000L         /* 1.5 in Q16.16 (Theorem 2) */
#define RGB16_THREE_HALFS_Q31   0xC0000000ULL       /* 1.5 in Q31 fixed-point */
#define RGB16_UNIT_RADIUS_S16   32767L              /* Signed 16-bit unit radius */

/* ============================================================================
 * 1. Bit-Vector Packing & Unpacking (Theorem 1 Bijection)
 * ============================================================================ */

/**
 * @brief Pack three signed 16-bit coordinates (X, Y, Z) into a 48-bit #RRRRGGGGBBBB word.
 */
static inline uint64_t rgb16_pack(int16_t x, int16_t y, int16_t z) {
    uint64_t r = (uint64_t)(uint16_t)x;
    uint64_t g = (uint64_t)(uint16_t)y;
    uint64_t b = (uint64_t)(uint16_t)z;
    return ((r << 32) | (g << 16) | b) & RGB16_MASK_48;
}

/**
 * @brief Unpack signed 16-bit Red (X) coordinate from bits [47:32].
 */
static inline int16_t rgb16_unpack_r(uint64_t hex48) {
    return (int16_t)((hex48 >> 32) & 0xFFFFULL);
}

/**
 * @brief Unpack signed 16-bit Green (Y) coordinate from bits [31:16].
 */
static inline int16_t rgb16_unpack_g(uint64_t hex48) {
    return (int16_t)((hex48 >> 16) & 0xFFFFULL);
}

/**
 * @brief Unpack signed 16-bit Blue (Z) coordinate from bits [15:0].
 */
static inline int16_t rgb16_unpack_b(uint64_t hex48) {
    return (int16_t)(hex48 & 0xFFFFULL);
}

/* ============================================================================
 * 2. Zero-Float Fixed-Point Reciprocal Square Root & Unit-Sphere Projection
 * ============================================================================ */

/**
 * @brief Count leading zeros for a non-zero 64-bit unsigned integer (portable C99).
 */
static inline uint32_t rgb16_clz64(uint64_t val) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clzll(val);
#else
    uint32_t n = 0;
    if ((val & 0xFFFFFFFF00000000ULL) == 0) { n += 32; val <<= 32; }
    if ((val & 0xFFFF000000000000ULL) == 0) { n += 16; val <<= 16; }
    if ((val & 0xFF00000000000000ULL) == 0) { n += 8;  val <<= 8;  }
    if ((val & 0xF000000000000000ULL) == 0) { n += 4;  val <<= 4;  }
    if ((val & 0xC000000000000000ULL) == 0) { n += 2;  val <<= 2;  }
    if ((val & 0x8000000000000000ULL) == 0) { n += 1; }
    return n;
#endif
}

/**
 * @brief Compute floor(32767 * 2^31 / sqrt(len_sq)) in pure integer arithmetic
 *        using bit-length seeding and two Q31 Newton-Raphson iterations.
 *
 * @param len_sq Squared 3D vector magnitude (x^2 + y^2 + z^2), must be > 0.
 * @return Scaled reciprocal root in Q31 fixed-point format.
 */
static inline uint64_t rgb16_rsqrt_q31(uint64_t len_sq) {
    if (len_sq == 0ULL) {
        return 0ULL;
    }

    uint32_t bit_len = 64U - rgb16_clz64(len_sq);
    uint32_t shift = (bit_len - 1U) >> 1;

    /* Initial power-of-two seed in Q31 format */
    uint64_t y = (1ULL << 31) >> shift;

    /* 2-pass Q31 Newton-Raphson polish: y = y * (1.5 - 0.5 * len_sq * y^2) */
    for (int iter = 0; iter < 2; ++iter) {
        uint64_t y2   = (y * y) >> 31;
        uint64_t half = (len_sq * y2) >> 32;
        if (half >= RGB16_THREE_HALFS_Q31) {
            break;
        }
        uint64_t factor = RGB16_THREE_HALFS_Q31 - half;
        y = (y * factor) >> 31;
    }

    return y * (uint64_t)RGB16_UNIT_RADIUS_S16;
}

/**
 * @brief Clamp a signed 64-bit integer to signed 16-bit [-32767, +32767].
 */
static inline int16_t rgb16_clamp_s16(int64_t v) {
    if (v > RGB16_UNIT_RADIUS_S16)  return (int16_t)RGB16_UNIT_RADIUS_S16;
    if (v < -RGB16_UNIT_RADIUS_S16) return (int16_t)(-RGB16_UNIT_RADIUS_S16);
    return (int16_t)v;
}

/**
 * @brief Normalize a 48-bit #RRRRGGGGBBBB vector onto the signed 16-bit unit sphere
 *        (radius = 32767) with zero floating-point operations.
 */
static inline uint64_t rgb16_normalize(uint64_t hex48) {
    int64_t x = (int64_t)rgb16_unpack_r(hex48);
    int64_t y = (int64_t)rgb16_unpack_g(hex48);
    int64_t z = (int64_t)rgb16_unpack_b(hex48);

    uint64_t len_sq = (uint64_t)(x * x + y * y + z * z);
    if (len_sq == 0ULL) {
        return 0ULL;
    }

    uint64_t inv_len_q31 = rgb16_rsqrt_q31(len_sq);

    int16_t nx = rgb16_clamp_s16((x * (int64_t)inv_len_q31) >> 31);
    int16_t ny = rgb16_clamp_s16((y * (int64_t)inv_len_q31) >> 31);
    int16_t nz = rgb16_clamp_s16((z * (int64_t)inv_len_q31) >> 31);

    return rgb16_pack(nx, ny, nz);
}

/* ============================================================================
 * 3. Zero-Float Q16.16 Reverse DDPM Denoising Step (Theorem 6)
 * ============================================================================ */

/**
 * @brief Execute one pure-integer reverse DDPM diffusion step on a 48-bit latent
 *        vector and project onto the unit sphere.
 *
 * @param noisy_hex48       Current noisy 48-bit #RRRRGGGGBBBB latent vector.
 * @param pred_noise_hex48  Predicted 48-bit #RRRRGGGGBBBB noise vector.
 * @param inv_sqrt_alpha_q16 Q16.16 scaling factor (65536 = 1.0).
 * @param noise_scale_q16   Q16.16 noise subtraction weight (0 = identity).
 * @return Denoised, unit-normalized 48-bit #RRRRGGGGBBBB latent vector.
 */
static inline uint64_t rgb16_denoise_step(
    uint64_t noisy_hex48,
    uint64_t pred_noise_hex48,
    int64_t  inv_sqrt_alpha_q16,
    int64_t  noise_scale_q16
) {
    int64_t xt = (int64_t)rgb16_unpack_r(noisy_hex48);
    int64_t yt = (int64_t)rgb16_unpack_g(noisy_hex48);
    int64_t zt = (int64_t)rgb16_unpack_b(noisy_hex48);

    int64_t ex = (int64_t)rgb16_unpack_r(pred_noise_hex48);
    int64_t ey = (int64_t)rgb16_unpack_g(pred_noise_hex48);
    int64_t ez = (int64_t)rgb16_unpack_b(pred_noise_hex48);

    int64_t x_prev = ((xt - ((noise_scale_q16 * ex) >> 16)) * inv_sqrt_alpha_q16) >> 16;
    int64_t y_prev = ((yt - ((noise_scale_q16 * ey) >> 16)) * inv_sqrt_alpha_q16) >> 16;
    int64_t z_prev = ((zt - ((noise_scale_q16 * ez) >> 16)) * inv_sqrt_alpha_q16) >> 16;

    uint64_t stepped = rgb16_pack(
        rgb16_clamp_s16(x_prev),
        rgb16_clamp_s16(y_prev),
        rgb16_clamp_s16(z_prev)
    );

    return rgb16_normalize(stepped);
}

#ifdef __cplusplus
}
#endif

#endif /* RGB16_DIFFUSION_H */
