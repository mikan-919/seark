//! Runtime-dispatched SIMD kernels with bit-identical fallbacks to `seark_core::dense_scalar`.
//!
//! When built with `--no-default-features` (disabling `simd`), the entire crate compiles
//! under `#![forbid(unsafe_code)]`.

#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

use seark_core::{dense_scalar, rabitq};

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
        return unsafe { dot_i8_neon(a, b) };
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    dense_scalar::dot_i8_scalar(a, b)
}

/// Computes the exact asymmetric dot product between `q_i8` and packed Binary1b `d_bits`.
///
/// Bit `i` = `1` adds `+q_i8[i]`, bit `i` = `0` adds `-q_i8[i]`.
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
        return unsafe { asymmetric_dot_binary1b_neon(q_i8, d_bits) };
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    dense_scalar::asymmetric_dot_binary1b(q_i8, d_bits)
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
        return unsafe { hamming_popcnt_neon(a, b) };
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    hamming_popcnt_scalar(a, b)
}

/// Computes the exact `u32` RaBitQ 4-bit nibble LUT sum matching
/// `seark_core::rabitq::rabitq_lut_sum_u8_scalar` bit-for-bit.
pub fn rabitq_lut_sum_u8(lut_tables: &[[u8; 16]], packed_bits: &[u8]) -> u32 {
    assert_eq!(
        lut_tables.len(),
        packed_bits.len() * 2,
        "lut_tables length must be 2 * packed_bits length"
    );
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed CPU supports AVX2.
            return unsafe { rabitq_lut_sum_u8_avx2(lut_tables, packed_bits) };
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // SAFETY: NEON is architecturally guaranteed on AArch64 targets.
        return unsafe { rabitq_lut_sum_u8_neon(lut_tables, packed_bits) };
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    rabitq::rabitq_lut_sum_u8_scalar(lut_tables, packed_bits)
}

/// Computes the exact `i32` dot product between `q_i8` and nibble-packed SQ4
/// values (`0..=15`), matching `seark_core::rabitq::sq4_nibble_dot_i8_scalar` bit-for-bit.
pub fn sq4_nibble_dot_i8(q_i8: &[i8], packed_sq4: &[u8]) -> i32 {
    assert_eq!(
        q_i8.len(),
        packed_sq4.len() * 2,
        "q_i8 length must be 2 * packed_sq4 length"
    );
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed CPU supports AVX2.
            return unsafe { sq4_nibble_dot_i8_avx2(q_i8, packed_sq4) };
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // SAFETY: NEON is architecturally guaranteed on AArch64 targets.
        return unsafe { sq4_nibble_dot_i8_neon(q_i8, packed_sq4) };
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    rabitq::sq4_nibble_dot_i8_scalar(q_i8, packed_sq4)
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
        // Widening i8 -> i16 then `_mm256_madd_epi16` avoids all i16 saturation even at -128 * -128.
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
        // Sign-extend 0x00/0xFF lane mask to full 16-bit 0x0000/0xFFFF mask for bitwise vbslq_s16.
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

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rabitq_lut_sum_u8_avx2(lut_tables: &[[u8; 16]], packed_bits: &[u8]) -> u32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_epi64, _mm256_and_si256, _mm256_castsi128_si256,
        _mm256_inserti128_si256, _mm256_sad_epu8, _mm256_setr_epi64x, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_storeu_si256,
    };
    let zero = _mm256_setzero_si256();
    let mask_byte0 = _mm256_setr_epi64x(0xFF, 0, 0xFF, 0);
    let mut acc = _mm256_setzero_si256();

    for (i, &b) in packed_bits.iter().enumerate() {
        // SAFETY: `lut_tables.len() == packed_bits.len() * 2` is asserted by caller.
        let (t_lo, t_hi) = unsafe {
            (
                _mm_loadu_si128(lut_tables[2 * i].as_ptr() as *const __m128i),
                _mm_loadu_si128(lut_tables[2 * i + 1].as_ptr() as *const __m128i),
            )
        };
        let tables = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(t_lo), t_hi);
        let idx = _mm256_setr_epi64x((b & 0x0F) as i64, 0, (b >> 4) as i64, 0);
        let looked = _mm256_and_si256(_mm256_shuffle_epi8(tables, idx), mask_byte0);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(looked, zero));
    }

    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` holds 4 `u64` elements (32 bytes).
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut _, acc) };
    lanes
        .into_iter()
        .fold(0u32, |sum, x| sum.wrapping_add(x as u32))
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sq4_nibble_dot_i8_avx2(q_i8: &[i8], packed_sq4: &[u8]) -> i32 {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_srli_epi16,
        _mm_unpackhi_epi8, _mm_unpacklo_epi8, _mm256_add_epi32, _mm256_castsi128_si256,
        _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi16, _mm256_setzero_si256, _mm256_storeu_si256,
    };
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let chunks = packed_sq4.len() / 16;
    let mut acc = _mm256_setzero_si256();

    for i in 0..chunks {
        let p_base = i * 16;
        let q_base = i * 32;
        // SAFETY: `p_base + 16 <= packed_sq4.len()` and `q_base + 32 <= q_i8.len()`.
        let (p, q) = unsafe {
            (
                _mm_loadu_si128(packed_sq4.as_ptr().add(p_base) as *const __m128i),
                _mm256_loadu_si256(q_i8.as_ptr().add(q_base) as *const __m256i),
            )
        };
        let lo = _mm_and_si128(p, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask_0f);
        let nib_lo = _mm_unpacklo_epi8(lo, hi);
        let nib_hi = _mm_unpackhi_epi8(lo, hi);
        let nibs = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(nib_lo), nib_hi);
        // `nibs` in 0..=15 (unsigned) and `q` in -128..=127 (signed):
        // adjacent pair sum is bounded by 2 * 15 * 128 = 3840 << 32767 (zero saturation).
        let prod16 = _mm256_maddubs_epi16(nibs, q);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones));
    }

    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` holds 8 `i32` elements (32 bytes).
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut _, acc) };
    let total = lanes.into_iter().fold(0i32, i32::wrapping_add);
    let done_bytes = chunks * 16;
    total.wrapping_add(rabitq::sq4_nibble_dot_i8_scalar(
        &q_i8[done_bytes * 2..],
        &packed_sq4[done_bytes..],
    ))
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn rabitq_lut_sum_u8_neon(lut_tables: &[[u8; 16]], packed_bits: &[u8]) -> u32 {
    use std::arch::aarch64::{vdupq_n_u8, vgetq_lane_u8, vld1q_u8, vqtbl1q_u8};
    let mut sum = 0u32;
    for (i, &b) in packed_bits.iter().enumerate() {
        // SAFETY: `lut_tables.len() == packed_bits.len() * 2` is asserted by caller.
        let (t_lo, t_hi) = unsafe {
            (
                vld1q_u8(lut_tables[2 * i].as_ptr()),
                vld1q_u8(lut_tables[2 * i + 1].as_ptr()),
            )
        };
        let r_lo = vqtbl1q_u8(t_lo, vdupq_n_u8(b & 0x0F));
        let r_hi = vqtbl1q_u8(t_hi, vdupq_n_u8(b >> 4));
        sum = sum.wrapping_add(vgetq_lane_u8::<0>(r_lo) as u32);
        sum = sum.wrapping_add(vgetq_lane_u8::<0>(r_hi) as u32);
    }
    sum
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn sq4_nibble_dot_i8_neon(q_i8: &[i8], packed_sq4: &[u8]) -> i32 {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vand_u8, vdup_n_u8, vdupq_n_s32, vld1_u8, vld2_s8, vmull_s8,
        vpaddlq_s16, vreinterpret_s8_u8, vshr_n_u8,
    };
    let mask_0f = vdup_n_u8(0x0F);
    let chunks = packed_sq4.len() / 8;
    let mut acc = vdupq_n_s32(0);

    for i in 0..chunks {
        let p_base = i * 8;
        let q_base = i * 16;
        // SAFETY: `p_base + 8 <= packed_sq4.len()` and `q_base + 16 <= q_i8.len()`.
        let (p, q_pair) = unsafe {
            (
                vld1_u8(packed_sq4.as_ptr().add(p_base)),
                vld2_s8(q_i8.as_ptr().add(q_base)),
            )
        };
        let lo = vreinterpret_s8_u8(vand_u8(p, mask_0f));
        let hi = vreinterpret_s8_u8(vshr_n_u8::<4>(p));
        acc = vaddq_s32(acc, vpaddlq_s16(vmull_s8(lo, q_pair.0)));
        acc = vaddq_s32(acc, vpaddlq_s16(vmull_s8(hi, q_pair.1)));
    }

    let done_bytes = chunks * 8;
    vaddvq_s32(acc).wrapping_add(rabitq::sq4_nibble_dot_i8_scalar(
        &q_i8[done_bytes * 2..],
        &packed_sq4[done_bytes..],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LENGTHS: &[usize] = &[0, 1, 15, 16, 31, 32, 63, 64, 512, 513, 4096];
    const DIMS: &[usize] = &[64, 128, 192, 256, 512, 576, 1024, 4096];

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

    fn make_lut_tables(num_nibbles: usize, seed: u8) -> Vec<[u8; 16]> {
        (0..num_nibbles)
            .map(|t| {
                let mut tbl = [0u8; 16];
                for (j, entry) in tbl.iter_mut().enumerate() {
                    *entry = (t
                        .wrapping_mul(53)
                        .wrapping_add(j.wrapping_mul(17))
                        .wrapping_add(usize::from(seed))
                        & 0xFF) as u8;
                }
                tbl
            })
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

    #[test]
    fn rabitq_lut_sum_u8_matches_scalar_all_dims() {
        for &dim in DIMS {
            let packed_len = dim / 8;
            let lut = make_lut_tables(packed_len * 2, 31);
            let packed = make_u8_vec(packed_len, 197);
            assert_eq!(
                rabitq_lut_sum_u8(&lut, &packed),
                rabitq::rabitq_lut_sum_u8_scalar(&lut, &packed),
                "dim={dim}"
            );
        }
        // Extremal 0xFF LUT entries.
        let dim = 4096usize;
        let packed_len = dim / 8;
        let lut_max = vec![[0xFFu8; 16]; packed_len * 2];
        let packed = make_u8_vec(packed_len, 0xAA);
        let expected = (packed_len as u32) * 2 * 255;
        assert_eq!(rabitq_lut_sum_u8(&lut_max, &packed), expected);
        assert_eq!(
            rabitq_lut_sum_u8(&lut_max, &packed),
            rabitq::rabitq_lut_sum_u8_scalar(&lut_max, &packed)
        );
    }

    #[test]
    fn sq4_nibble_dot_i8_matches_scalar_all_dims_and_extremes() {
        for &dim in DIMS {
            let q = make_i8_vec(dim, 41);
            let packed = make_u8_vec(dim / 2, 129);
            assert_eq!(
                sq4_nibble_dot_i8(&q, &packed),
                rabitq::sq4_nibble_dot_i8_scalar(&q, &packed),
                "dim={dim}"
            );
        }

        // Tail lengths not divisible by 32 dims (16 packed bytes).
        for &packed_len in &[0usize, 1, 7, 15, 16, 17, 31, 33] {
            let q = make_i8_vec(packed_len * 2, 83);
            let packed = make_u8_vec(packed_len, 251);
            assert_eq!(
                sq4_nibble_dot_i8(&q, &packed),
                rabitq::sq4_nibble_dot_i8_scalar(&q, &packed),
                "packed_len={packed_len}"
            );
        }

        // Extremal values: [-128; 4096] against [0xFF; 2048] (all nibbles = 15).
        let q_min = vec![i8::MIN; 4096];
        let p_max = vec![0xFFu8; 2048];
        let expected_min = 4096 * (-128) * 15;
        assert_eq!(sq4_nibble_dot_i8(&q_min, &p_max), expected_min);
        assert_eq!(
            sq4_nibble_dot_i8(&q_min, &p_max),
            rabitq::sq4_nibble_dot_i8_scalar(&q_min, &p_max)
        );

        // Extremal values: [127; 4096] against [0xFF; 2048].
        let q_max = vec![i8::MAX; 4096];
        let expected_max = 4096 * 127 * 15;
        assert_eq!(sq4_nibble_dot_i8(&q_max, &p_max), expected_max);
    }
}
