// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scalar dense similarity kernels (`std`-only, zero unsafe):
//! 1-bit binary Hamming similarity, asymmetric i8-vs-1b dot product,
//! i8 dot product, and SQ4 cosine similarity quantized to Q0.16.

use crate::fusion::ScoreQ16;

/// Computes Q0.16 Hamming similarity between two packed 1-bit binary vectors.
#[inline]
pub fn hamming_similarity_binary1b_q16(q_bits: &[u8], d_bits: &[u8]) -> ScoreQ16 {
    let n = q_bits.len().min(d_bits.len());
    if n == 0 {
        return ScoreQ16::ZERO;
    }

    let total_bits = (n as u64) * 8;
    let mut dist: u64 = 0;

    let chunks = n / 8;
    for i in 0..chunks {
        let base = i * 8;
        let q = u64::from_le_bytes([
            q_bits[base],
            q_bits[base + 1],
            q_bits[base + 2],
            q_bits[base + 3],
            q_bits[base + 4],
            q_bits[base + 5],
            q_bits[base + 6],
            q_bits[base + 7],
        ]);
        let d = u64::from_le_bytes([
            d_bits[base],
            d_bits[base + 1],
            d_bits[base + 2],
            d_bits[base + 3],
            d_bits[base + 4],
            d_bits[base + 5],
            d_bits[base + 6],
            d_bits[base + 7],
        ]);
        dist += (q ^ d).count_ones() as u64;
    }

    for i in (chunks * 8)..n {
        dist += (q_bits[i] ^ d_bits[i]).count_ones() as u64;
    }

    let matches = total_bits.saturating_sub(dist);
    let q16 = ((matches as u128) * (ScoreQ16::MAX_RAW as u128)) / (total_bits as u128);
    ScoreQ16::new_clamped(q16 as u32)
}

/// Asymmetric dot product between an `i8` query vector and a packed 1-bit
/// document vector (`bit == 1 -> +1`, `bit == 0 -> -1`).
#[inline]
pub fn asymmetric_dot_binary1b(q_i8: &[i8], d_bits: &[u8]) -> i32 {
    let max_dims = q_i8.len().min(d_bits.len() * 8);
    let mut acc: i32 = 0;
    for (dim, &qv) in q_i8.iter().enumerate().take(max_dims) {
        let bit = (d_bits[dim / 8] >> (dim % 8)) & 1;
        let qv = qv as i32;
        if bit == 1 {
            acc = acc.saturating_add(qv);
        } else {
            acc = acc.saturating_sub(qv);
        }
    }
    acc
}

/// Scalar `i8` dot product accumulated in `i32`.
#[inline]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut acc: i32 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = acc.saturating_add((x as i32) * (y as i32));
    }
    acc
}

/// Computes cosine similarity between an `f32` query and a nibble-packed 4-bit
/// scalar-quantized (SQ4) document vector, mapped linearly from clamped `[0, 1]`
/// into Q0.16 (`max(0, cos) * 65_536`).
#[inline]
pub fn cosine_sq4_q16(q_f32: &[f32], packed_sq4: &[u8], min_val: f32, step: f32) -> ScoreQ16 {
    let max_dims = q_f32.len().min(packed_sq4.len() * 2);
    if max_dims == 0 {
        return ScoreQ16::ZERO;
    }

    let mut dot: f32 = 0.0;
    let mut q_norm2: f32 = 0.0;
    let mut d_norm2: f32 = 0.0;

    for (dim, &qv) in q_f32.iter().enumerate().take(max_dims) {
        let byte = packed_sq4[dim / 2];
        let nibble = if dim % 2 == 0 {
            byte & 0x0f
        } else {
            (byte >> 4) & 0x0f
        };
        let dv = min_val + (nibble as f32) * step;
        dot += qv * dv;
        q_norm2 += qv * qv;
        d_norm2 += dv * dv;
    }

    let denom = (q_norm2 * d_norm2).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return ScoreQ16::ZERO;
    }

    let cos = (dot / denom).clamp(0.0, 1.0);
    let q16 = (cos * (ScoreQ16::MAX_RAW as f32)).round() as u32;
    ScoreQ16::new_clamped(q16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hamming_binary1b_extremes_and_tail() {
        let a = [0xaa, 0x55, 0xff, 0x00, 0x0f, 0xf0, 0x12, 0x34, 0x56];
        let b = [0x55, 0xaa, 0x00, 0xff, 0xf0, 0x0f, 0xed, 0xcb, 0xa9];
        assert_eq!(hamming_similarity_binary1b_q16(&a, &a), ScoreQ16::ONE);
        assert_eq!(hamming_similarity_binary1b_q16(&a, &b), ScoreQ16::ZERO);
        assert_eq!(hamming_similarity_binary1b_q16(&[], &[]), ScoreQ16::ZERO);
        assert_eq!(
            hamming_similarity_binary1b_q16(&[0b1111_0000], &[0b1100_1100]),
            ScoreQ16::new_clamped(32_768)
        );
    }

    #[test]
    fn asymmetric_and_i8_dots() {
        let q = [2i8, -3, 4, -5, 1, 0, 2, -1];
        let d_bits = [0b0000_0101u8];
        assert_eq!(asymmetric_dot_binary1b(&q, &d_bits), 12);

        let a = [1i8, 2, -3, 4];
        let b = [5i8, -6, 7, 8];
        assert_eq!(dot_i8_scalar(&a, &b), 4);
    }

    #[test]
    fn cosine_sq4_ident_and_orthogonal() {
        let packed = [0x42u8, 0x86];
        let q = [2.0f32, 4.0, 6.0, 8.0];
        assert_eq!(cosine_sq4_q16(&q, &packed, 0.0, 1.0), ScoreQ16::ONE);
        assert_eq!(cosine_sq4_q16(&[0.0; 4], &packed, 0.0, 1.0), ScoreQ16::ZERO);
        let neg = [-2.0f32, -4.0, -6.0, -8.0];
        assert_eq!(cosine_sq4_q16(&neg, &packed, 0.0, 1.0), ScoreQ16::ZERO);
    }
}
