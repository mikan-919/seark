//! Runtime-dispatched SIMD kernels with bit-identical fallbacks to `seark_core::dense_scalar`.
//!
//! When built with `--no-default-features` (disabling `simd`), the entire crate compiles
//! under `#![forbid(unsafe_code)]`.

#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

use seark_core::dense_scalar;

/// Computes the exact `i32` wrapping dot product of two equal-length `i8` slices.
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "slice lengths must match");
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed CPU supports AVX2.
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // SAFETY: NEON is architecturally guaranteed on AArch64 targets.
        unsafe { dot_i8_neon(a, b) }
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        dense_scalar::dot_i8_scalar(a, b)
    }
}

/// Computes the exact asymmetric dot product between `q_i8` and packed Binary1b `d_bits`.
pub fn asymmetric_dot_binary1b(q_i8: &[i8], d_bits: &[u8]) -> i32 {
    assert_eq!(
        q_i8.len(),
        d_bits.len() * 8,
        "q_i8 length must be 8 * d_bits length"
    );
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed CPU supports AVX2.
            return unsafe { asymmetric_dot_binary1b_avx2(q_i8, d_bits) };
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // SAFETY: NEON is architecturally guaranteed on AArch64 targets.
        unsafe { asymmetric_dot_binary1b_neon(q_i8, d_bits) }
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        dense_scalar::asymmetric_dot_binary1b(q_i8, d_bits)
    }
}

/// Computes the exact Hamming distance (number of differing bits) between equal-length byte slices.
pub fn hamming_popcnt_bytes(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "slice lengths must match");
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("popcnt") {
            // SAFETY: Runtime check confirmed CPU supports POPCNT.
            return unsafe { hamming_popcnt_x86(a, b) };
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // SAFETY: NEON is architecturally guaranteed on AArch64 targets.
        unsafe { hamming_popcnt_neon(a, b) }
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        hamming_popcnt_scalar(a, b)
    }
}

#[allow(dead_code)]
fn hamming_popcnt_scalar(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x ^ y).count_ones())
        .sum()
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16,
        _mm256_setzero_si256, _mm256_storeu_si256,
    };
    let len = a.len();
    let chunks = len / 32;
    let mut acc = _mm256_setzero_si256();
    for i in 0..chunks {
        let base = i * 32;
        // SAFETY: `base + 32 <= len`, so both 16-byte unaligned loads stay in bounds.
        let (a0, b0, a1, b1) = unsafe {
            (
                _mm_loadu_si128(a.as_ptr().add(base) as *const __m128i),
                _mm_loadu_si128(b.as_ptr().add(base) as *const __m128i),
                _mm_loadu_si128(a.as_ptr().add(base + 16) as *const __m128i),
                _mm_loadu_si128(b.as_ptr().add(base + 16) as *const __m128i),
            )
        };
        let prod0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0));
        let prod1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a1), _mm256_cvtepi8_epi16(b1));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(prod0, prod1));
    }
    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` holds 8 `i32` elements (32 bytes).
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut _, acc) };
    let mut total = lanes.into_iter().fold(0i32, i32::wrapping_add);
    let rem = chunks * 32;
    total = total.wrapping_add(dense_scalar::dot_i8_scalar(&a[rem..], &b[rem..]));
    total
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn asymmetric_dot_binary1b_avx2(q_i8: &[i8], d_bits: &[u8]) -> i32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_epi32, _mm256_and_si256, _mm256_cmpeq_epi16,
        _mm256_cvtepi8_epi16, _mm256_madd_epi16, _mm256_set1_epi16, _mm256_setr_epi16,
        _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };
    let bit_masks = _mm256_setr_epi16(
        1 << 0,
        1 << 1,
        1 << 2,
        1 << 3,
        1 << 4,
        1 << 5,
        1 << 6,
        1 << 7,
        1 << 8,
        1 << 9,
        1 << 10,
        1 << 11,
        1 << 12,
        1 << 13,
        1 << 14,
        -32768,
    );
    let ones = _mm256_set1_epi16(1);
    let neg_ones = _mm256_set1_epi16(-1);
    let pairs = d_bits.len() / 2;
    let mut acc = _mm256_setzero_si256();
    for i in 0..pairs {
        let word = i16::from_le_bytes([d_bits[i * 2], d_bits[i * 2 + 1]]);
        let vword = _mm256_set1_epi16(word);
        let zero_mask =
            _mm256_cmpeq_epi16(_mm256_and_si256(vword, bit_masks), _mm256_setzero_si256());
        let signs = _mm256_sub_epi16(
            ones,
            _mm256_and_si256(zero_mask, _mm256_sub_epi16(ones, neg_ones)),
        );
        // SAFETY: `i * 16 + 16 <= pairs * 16 <= q_i8.len()`.
        let q = unsafe { _mm_loadu_si128(q_i8.as_ptr().add(i * 16) as *const __m128i) };
        let prod = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q), signs);
        acc = _mm256_add_epi32(acc, prod);
    }
    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` holds 8 `i32` elements (32 bytes).
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut _, acc) };
    let mut total = lanes.into_iter().fold(0i32, i32::wrapping_add);
    let done_bytes = pairs * 2;
    total = total.wrapping_add(dense_scalar::asymmetric_dot_binary1b(
        &q_i8[done_bytes * 8..],
        &d_bits[done_bytes..],
    ));
    total
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "popcnt")]
unsafe fn hamming_popcnt_x86(a: &[u8], b: &[u8]) -> u32 {
    let mut total = 0u32;
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (&ac, &bc) in a_chunks.iter().zip(b_chunks.iter()) {
        let xa = u64::from_ne_bytes(ac);
        let xb = u64::from_ne_bytes(bc);
        total = total.wrapping_add((xa ^ xb).count_ones());
    }
    total.wrapping_add(hamming_popcnt_scalar(a_rem, b_rem))
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::{vaddq_s32, vaddvq_s32, vdupq_n_s32, vld1_s8, vmull_s8, vpaddlq_s16};
    let chunks = a.len() / 8;
    let mut acc = vdupq_n_s32(0);
    for i in 0..chunks {
        let base = i * 8;
        // SAFETY: `base + 8 <= a.len() == b.len()`.
        let (va, vb) = unsafe { (vld1_s8(a.as_ptr().add(base)), vld1_s8(b.as_ptr().add(base))) };
        acc = vaddq_s32(acc, vpaddlq_s16(vmull_s8(va, vb)));
    }
    let total = vaddvq_s32(acc);
    let rem = chunks * 8;
    total.wrapping_add(dense_scalar::dot_i8_scalar(&a[rem..], &b[rem..]))
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn asymmetric_dot_binary1b_neon(q_i8: &[i8], d_bits: &[u8]) -> i32 {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vand_u8, vbslq_s16, vceq_u8, vdup_n_u8, vdupq_n_s32, vld1_s8,
        vld1_u8, vmovl_s8, vnegq_s16, vpaddlq_s16, vreinterpret_s8_u8, vreinterpretq_u16_s16,
    };
    const MASKS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `MASKS` has exactly 8 bytes.
    let vmasks = unsafe { vld1_u8(MASKS.as_ptr()) };
    let vzero = vdup_n_u8(0);
    let mut acc = vdupq_n_s32(0);
    for (byte_idx, &byte) in d_bits.iter().enumerate() {
        let vbyte = vdup_n_u8(byte);
        let is_zero = vceq_u8(vand_u8(vbyte, vmasks), vzero);
        let is_zero_16 = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(is_zero)));
        // SAFETY: `byte_idx * 8 + 8 <= d_bits.len() * 8 == q_i8.len()`.
        let q = unsafe { vmovl_s8(vld1_s8(q_i8.as_ptr().add(byte_idx * 8))) };
        let signed = vbslq_s16(is_zero_16, vnegq_s16(q), q);
        acc = vaddq_s32(acc, vpaddlq_s16(signed));
    }
    vaddvq_s32(acc)
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn hamming_popcnt_neon(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::aarch64::{
        vaddq_u32, vaddvq_u32, vcntq_u8, vdupq_n_u32, veorq_u8, vld1q_u8, vpaddlq_u8, vpaddlq_u16,
    };
    let chunks = a.len() / 16;
    let mut acc = vdupq_n_u32(0);
    for i in 0..chunks {
        let base = i * 16;
        // SAFETY: `base + 16 <= a.len() == b.len()`.
        let (va, vb) = unsafe {
            (
                vld1q_u8(a.as_ptr().add(base)),
                vld1q_u8(b.as_ptr().add(base)),
            )
        };
        let cnt = vcntq_u8(veorq_u8(va, vb));
        acc = vaddq_u32(acc, vpaddlq_u16(vpaddlq_u8(cnt)));
    }
    let rem = chunks * 16;
    vaddvq_u32(acc).wrapping_add(hamming_popcnt_scalar(&a[rem..], &b[rem..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LENGTHS: &[usize] = &[0, 1, 15, 16, 31, 32, 63, 64, 512, 513, 4096];

    fn make_i8_vec(len: usize, seed: u8) -> Vec<i8> {
        (0..len)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(usize::from(seed))) & 0xFF) as u8) as i8)
            .collect()
    }

    fn make_u8_vec(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(73).wrapping_add(usize::from(seed)) & 0xFF) as u8)
            .collect()
    }

    #[test]
    fn dot_i8_matches_scalar_all_lengths() {
        for &len in LENGTHS {
            let a = make_i8_vec(len, 11);
            let b = make_i8_vec(len, 97);
            assert_eq!(
                dot_i8(&a, &b),
                dense_scalar::dot_i8_scalar(&a, &b),
                "len={len}"
            );
        }
    }

    #[test]
    fn dot_i8_extremal_values_no_saturation() {
        let a = vec![i8::MIN; 512];
        let b = vec![i8::MIN; 512];
        assert_eq!(dot_i8(&a, &b), 512 * 16384);
        assert_eq!(dot_i8(&a, &b), dense_scalar::dot_i8_scalar(&a, &b));

        let c = vec![i8::MAX; 512];
        assert_eq!(dot_i8(&c, &c), 512 * 127 * 127);
        assert_eq!(dot_i8(&a, &c), -512 * 128 * 127);
    }

    #[test]
    fn asymmetric_dot_binary1b_matches_scalar_all_lengths() {
        for &len in LENGTHS {
            let q = make_i8_vec(len * 8, 23);
            let d = make_u8_vec(len, 151);
            assert_eq!(
                asymmetric_dot_binary1b(&q, &d),
                dense_scalar::asymmetric_dot_binary1b(&q, &d),
                "byte_len={len}"
            );
        }
    }

    #[test]
    fn hamming_popcnt_matches_scalar_all_lengths() {
        for &len in LENGTHS {
            let a = make_u8_vec(len, 5);
            let b = make_u8_vec(len, 211);
            assert_eq!(
                hamming_popcnt_bytes(&a, &b),
                hamming_popcnt_scalar(&a, &b),
                "len={len}"
            );
        }
    }
}
