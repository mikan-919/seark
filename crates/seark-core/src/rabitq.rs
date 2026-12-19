// SPDX-License-Identifier: MIT OR Apache-2.0
//! IEEE 754 `f16` conversion, RaBitQ 1-bit quantization with 4-bit nibble LUT ADC,
//! and SQ4 4-bit fine quantization (`#![forbid(unsafe_code)]`, zero external deps).

#![forbid(unsafe_code)]

use crate::dense_scalar::cosine_sq4_q16;
use crate::fusion::ScoreQ16;

/// Header size (bytes) for both RaBitQ and SQ4 document records (`f16` + `f16`).
pub const RECORD_HEADER_BYTES: usize = 4;

/// Converts an IEEE 754 `f32` value to IEEE 754 binary16 (`f16`) bits using
/// round-to-nearest-even (RNE).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u16) << 15;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    // NaN or Infinity.
    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        // Preserve sign and return canonical quiet NaN.
        return sign | 0x7E00;
    }

    // Zero or f32 subnormal -> always rounds to signed zero in f16.
    if exp == 0 {
        return sign;
    }

    // Unbiased exponent relative to f16 bias (15): exp - 127 + 15 = exp - 112.
    let f16_exp = exp - 112;

    // Overflow to infinity.
    if f16_exp >= 31 {
        return sign | 0x7C00;
    }

    // Normal f16 range: [1, 30].
    if f16_exp > 0 {
        // Round bit is bit 12 (0x1000), sticky is bits 0..12 (0x0FFF).
        let round_add = 0x0FFF + ((frac >> 13) & 1);
        let rounded = frac + round_add;
        if rounded & 0x0080_0000 != 0 {
            let next_exp = f16_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((next_exp as u16) << 10);
        }
        return sign | ((f16_exp as u16) << 10) | ((rounded >> 13) as u16);
    }

    // Subnormal f16 (or underflow to zero): f16_exp <= 0.
    // Smallest representable half-subnormal is 2^-25 (f16_exp == -10 rounds up if mant > 1.0).
    if f16_exp < -10 {
        return sign;
    }

    let mant = frac | 0x0080_0000;
    let shift = (14 - f16_exp) as u32; // in [14, 24]
    let half = 1u32 << (shift - 1);
    let mask = (1u32 << shift) - 1;
    let rem = mant & mask;
    let mut sub = mant >> shift;
    if rem > half || (rem == half && (sub & 1) != 0) {
        sub += 1;
    }
    // Note: if sub == 0x0400, it naturally carries into exponent 1 (normal 2^-14).
    sign | (sub as u16)
}

/// Converts IEEE 754 binary16 (`f16`) bits to `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Normalize f16 subnormal into f32 normal.
        let mut f = frac;
        let mut e: u32 = 113; // (1 - 15) + 127
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }

    if exp == 0x1F {
        if frac == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000);
    }

    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

/// Returns the encoded RaBitQ record size in bytes (`4 + dim / 8`).
#[inline]
pub const fn rabitq_record_size(dim: usize) -> usize {
    RECORD_HEADER_BYTES + dim / 8
}

/// Encodes a document vector into a RaBitQ record (`D/8 + 4` bytes).
///
/// Layout (Section 3.2 Kind 2):
/// - `[0..2]`: `scale_f16` (`1.0 / sum_j |d_j|`, little-endian `f16` bits)
/// - `[2..4]`: `bias_f16` (`0.0` for centered vectors, little-endian `f16` bits)
/// - `[4 .. 4 + D/8]`: packed sign bits (`bit == 1 -> +1`, `bit == 0 -> -1`)
///
/// For unit vectors `q` and `d`, the unbiased inner-product estimator is
/// `scale * sum_j q_j * sign(d_j) + bias`. When `q == d`, this equals `1.0`.
pub fn encode_rabitq_doc(unit_vec: &[f32]) -> Vec<u8> {
    let dim = unit_vec.len();
    assert!(
        dim >= 64 && dim.is_multiple_of(64),
        "RaBitQ dimension must be a positive multiple of 64, got {dim}"
    );

    let nbytes = dim / 8;
    let mut record = vec![0u8; RECORD_HEADER_BYTES + nbytes];

    let norm2: f32 = unit_vec.iter().map(|&v| v * v).sum();
    let norm = norm2.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        // Leave scale=0, bias=0, bits=0.
        return record;
    }

    let inv_norm = 1.0 / norm;
    let mut l1: f32 = 0.0;
    for (j, &v) in unit_vec.iter().enumerate() {
        let d = v * inv_norm;
        l1 += d.abs();
        if d >= 0.0 {
            record[RECORD_HEADER_BYTES + j / 8] |= 1u8 << (j % 8);
        }
    }

    let scale = 1.0 / l1.max(1e-6);
    let scale_bits = f32_to_f16_bits(scale).to_le_bytes();
    let bias_bits = f32_to_f16_bits(0.0).to_le_bytes();
    record[0..2].copy_from_slice(&scale_bits);
    record[2..4].copy_from_slice(&bias_bits);
    record
}

/// Precomputed 4-bit nibble lookup table for fast SIMD (`pshufb` / `vqtbl1q_u8`)
/// RaBitQ asymmetric distance computation (ADC).
#[derive(Clone, Debug)]
pub struct RaBitQLut {
    /// `D / 4` tables of 16 `u8` entries (`tables[2*i]` for low nibble,
    /// `tables[2*i + 1]` for high nibble of packed byte `i`).
    pub tables: Vec<[u8; 16]>,
    /// Multiplier converting centered integer table sum back to float dot product.
    pub step: f32,
    /// Total zero offset subtracted from the raw `u32` LUT sum (`127 * tables.len()`).
    pub zero_offset: i32,
    /// Vector dimension `D`.
    pub dim: usize,
}

impl RaBitQLut {
    /// Builds a query LUT from an `f32` query vector (L2-normalized internally).
    ///
    /// Each table entry lies in `0..=254`, centered at `127`, so summing
    /// across `D/4` nibbles in `u32` never overflows.
    pub fn build(query: &[f32]) -> Self {
        let dim = query.len();
        assert!(
            dim >= 4 && dim.is_multiple_of(4),
            "RaBitQ LUT query dimension must be a positive multiple of 4, got {dim}"
        );

        let num_nibbles = dim / 4;
        let zero_offset = (num_nibbles as i32) * 127;

        let norm2: f32 = query.iter().map(|&v| v * v).sum();
        let norm = norm2.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Self {
                tables: vec![[127u8; 16]; num_nibbles],
                step: 0.0,
                zero_offset,
                dim,
            };
        }

        let inv_norm = 1.0 / norm;
        let q_unit: Vec<f32> = query.iter().map(|&v| v * inv_norm).collect();

        let mut max_nibble_l1: f32 = 0.0;
        let (q_chunks, _) = q_unit.as_chunks::<4>();
        for chunk in q_chunks {
            let l1 = chunk[0].abs() + chunk[1].abs() + chunk[2].abs() + chunk[3].abs();
            if l1 > max_nibble_l1 {
                max_nibble_l1 = l1;
            }
        }

        if max_nibble_l1 == 0.0 {
            return Self {
                tables: vec![[127u8; 16]; num_nibbles],
                step: 0.0,
                zero_offset,
                dim,
            };
        }

        let step = max_nibble_l1 / 127.0;
        let inv_step = 1.0 / step;
        let mut tables = Vec::with_capacity(num_nibbles);

        for chunk in q_chunks {
            let mut tbl = [0u8; 16];
            for (pat, entry) in tbl.iter_mut().enumerate() {
                let mut sum: f32 = 0.0;
                for (bit, &qv) in chunk.iter().enumerate() {
                    let sign = if (pat >> bit) & 1 == 1 { 1.0 } else { -1.0 };
                    sum += qv * sign;
                }
                let qv = (sum * inv_step).round().clamp(-127.0, 127.0) as i32;
                *entry = (qv + 127) as u8;
            }
            tables.push(tbl);
        }

        Self {
            tables,
            step,
            zero_offset,
            dim,
        }
    }

    /// Converts a raw `u32` LUT sum and document record header into an estimated
    /// cosine similarity in `f32`.
    #[inline]
    pub fn estimate_dot_from_raw_sum(&self, raw_sum: u32, record: &[u8]) -> f32 {
        assert!(
            record.len() >= RECORD_HEADER_BYTES,
            "RaBitQ record too short for header"
        );
        let scale = f16_bits_to_f32(u16::from_le_bytes([record[0], record[1]]));
        let bias = f16_bits_to_f32(u16::from_le_bytes([record[2], record[3]]));
        let centered = (raw_sum as i64 - self.zero_offset as i64) as f32;
        centered * self.step * scale + bias
    }

    /// Scores an encoded RaBitQ document record using a caller-supplied LUT kernel
    /// (such as `seark_simd::rabitq_lut_sum_u8`), returning Q0.16 (`max(0, est_cos) * 65_536`).
    #[inline]
    pub fn score_record_q16_with(
        &self,
        record: &[u8],
        lut_fn: impl Fn(&[[u8; 16]], &[u8]) -> u32,
    ) -> ScoreQ16 {
        assert_eq!(
            record.len(),
            rabitq_record_size(self.dim),
            "RaBitQ record length mismatch"
        );
        let raw_sum = lut_fn(&self.tables, &record[RECORD_HEADER_BYTES..]);
        let est = self.estimate_dot_from_raw_sum(raw_sum, record);
        if !est.is_finite() {
            return ScoreQ16::ZERO;
        }
        let cos = est.clamp(0.0, 1.0);
        let q16 = (cos * (ScoreQ16::MAX_RAW as f32)).round() as u32;
        ScoreQ16::new_clamped(q16)
    }

    /// Scores an encoded RaBitQ document record using the scalar LUT kernel,
    /// returning Q0.16 (`max(0, est_cos) * 65_536`).
    #[inline]
    pub fn score_record_q16(&self, record: &[u8]) -> ScoreQ16 {
        self.score_record_q16_with(record, rabitq_lut_sum_u8_scalar)
    }
}

/// Scalar reference kernel summing 4-bit nibble LUT lookups across `packed_bits`.
///
/// AVX2 (`pshufb`) and NEON (`vqtbl1q_u8`) implementations in `seark-simd`
/// must return the exact same `u32` value.
#[inline]
pub fn rabitq_lut_sum_u8_scalar(lut_tables: &[[u8; 16]], packed_bits: &[u8]) -> u32 {
    assert_eq!(
        lut_tables.len(),
        packed_bits.len() * 2,
        "lut_tables length must be 2 * packed_bits length"
    );
    let mut sum: u32 = 0;
    for (i, &b) in packed_bits.iter().enumerate() {
        let lo = (b & 0x0F) as usize;
        let hi = (b >> 4) as usize;
        sum = sum.wrapping_add(lut_tables[2 * i][lo] as u32);
        sum = sum.wrapping_add(lut_tables[2 * i + 1][hi] as u32);
    }
    sum
}

/// Scores an `f32` query against an encoded RaBitQ document record in Q0.16.
#[inline]
pub fn score_rabitq_doc_q16(q_f32: &[f32], record: &[u8]) -> ScoreQ16 {
    let lut = RaBitQLut::build(q_f32);
    lut.score_record_q16(record)
}

/// Returns the encoded SQ4 record size in bytes (`4 + ceil(dim / 2)`).
#[inline]
pub const fn sq4_record_size(dim: usize) -> usize {
    RECORD_HEADER_BYTES + dim.div_ceil(2)
}

/// Encodes an `f32` document vector into an SQ4 fine record (`D/2 + 4` bytes).
///
/// Layout (Section 3.2 Kind 3):
/// - `[0..2]`: `min_f16` (little-endian `f16` bits)
/// - `[2..4]`: `step_f16` (little-endian `f16` bits)
/// - `[4 .. 4 + D/2]`: packed 4-bit nibbles `0..=15` (`lo = byte & 0x0F`, `hi = byte >> 4`)
pub fn encode_sq4_doc(vec_f32: &[f32]) -> Vec<u8> {
    let dim = vec_f32.len();
    let nbytes = dim.div_ceil(2);
    let mut record = vec![0u8; RECORD_HEADER_BYTES + nbytes];
    if dim == 0 {
        return record;
    }

    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for &v in vec_f32 {
        if v.is_finite() {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
    }

    if !min_val.is_finite() || !max_val.is_finite() {
        return record;
    }

    let min_bits = f32_to_f16_bits(min_val);
    let range = (max_val - min_val).max(0.0);
    let step_bits = if range == 0.0 {
        0u16
    } else {
        f32_to_f16_bits(range / 15.0)
    };

    record[0..2].copy_from_slice(&min_bits.to_le_bytes());
    record[2..4].copy_from_slice(&step_bits.to_le_bytes());

    let min_q = f16_bits_to_f32(min_bits);
    let step_q = f16_bits_to_f32(step_bits);
    if step_q == 0.0 || !step_q.is_finite() {
        return record;
    }

    let inv_step = 1.0 / step_q;
    for (j, &v) in vec_f32.iter().enumerate() {
        let clamped_v = if v.is_finite() { v } else { min_q };
        let nib = ((clamped_v - min_q) * inv_step).round().clamp(0.0, 15.0) as u8;
        let byte_idx = RECORD_HEADER_BYTES + j / 2;
        if j % 2 == 0 {
            record[byte_idx] |= nib & 0x0F;
        } else {
            record[byte_idx] |= (nib & 0x0F) << 4;
        }
    }
    record
}

/// Scores an `f32` query against an encoded SQ4 document record in Q0.16.
#[inline]
pub fn score_sq4_doc_q16(q_f32: &[f32], record: &[u8]) -> ScoreQ16 {
    if record.len() < RECORD_HEADER_BYTES {
        return ScoreQ16::ZERO;
    }
    let min_val = f16_bits_to_f32(u16::from_le_bytes([record[0], record[1]]));
    let step = f16_bits_to_f32(u16::from_le_bytes([record[2], record[3]]));
    cosine_sq4_q16(q_f32, &record[RECORD_HEADER_BYTES..], min_val, step)
}

/// Scalar reference kernel computing the integer dot product between an `i8`
/// query vector and nibble-packed SQ4 values (`0..=15`).
///
/// AVX2 (`_mm256_maddubs_epi16`) and NEON (`vmull_s8`) implementations in
/// `seark-simd` must return the exact same `i32` value.
#[inline]
pub fn sq4_nibble_dot_i8_scalar(q_i8: &[i8], packed_sq4: &[u8]) -> i32 {
    assert_eq!(
        q_i8.len(),
        packed_sq4.len() * 2,
        "q_i8 length must be 2 * packed_sq4 length"
    );
    let mut acc: i32 = 0;
    for (i, &b) in packed_sq4.iter().enumerate() {
        let lo = (b & 0x0F) as i32;
        let hi = (b >> 4) as i32;
        acc = acc.wrapping_add((q_i8[2 * i] as i32) * lo);
        acc = acc.wrapping_add((q_i8[2 * i + 1] as i32) * hi);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_unit_vec(dim: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let raw: Vec<f32> = (0..dim)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
                x * 2.0
            })
            .collect();
        let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
        raw.into_iter().map(|v| v / norm).collect()
    }

    #[test]
    fn f16_special_values_and_normals() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert!(f16_bits_to_f32(0x0000) == 0.0 && f16_bits_to_f32(0x0000).is_sign_positive());
        assert!(f16_bits_to_f32(0x8000) == 0.0 && f16_bits_to_f32(0x8000).is_sign_negative());

        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f16_bits_to_f32(0xC000), -2.0);
        assert_eq!(f32_to_f16_bits(65_504.0), 0x7BFF);
        assert_eq!(f16_bits_to_f32(0x7BFF), 65_504.0);

        // Overflow -> infinity.
        assert_eq!(f32_to_f16_bits(70_000.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-70_000.0), 0xFC00);
        assert_eq!(f16_bits_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_bits_to_f32(0xFC00), f32::NEG_INFINITY);

        // NaN round-trip.
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());

        // Smallest positive f16 subnormal: 2^-24 = 5.9604645e-8.
        let min_sub = f16_bits_to_f32(0x0001);
        assert!((min_sub - 2f32.powi(-24)).abs() < 1e-12);
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);

        // Largest f16 subnormal: 0x03FF = 1023 * 2^-24.
        let max_sub = f16_bits_to_f32(0x03FF);
        assert!((max_sub - 1023.0 * 2f32.powi(-24)).abs() < 1e-10);
        assert_eq!(f32_to_f16_bits(max_sub), 0x03FF);

        // Smallest positive normal: 0x0400 = 2^-14.
        let min_norm = f16_bits_to_f32(0x0400);
        assert_eq!(min_norm, 2f32.powi(-14));
        assert_eq!(f32_to_f16_bits(min_norm), 0x0400);
    }

    #[test]
    fn f16_all_finite_values_round_trip() {
        for bits in 0u16..=u16::MAX {
            let exp = (bits >> 10) & 0x1F;
            if exp == 0x1F {
                continue;
            }
            let f = f16_bits_to_f32(bits);
            assert_eq!(
                f32_to_f16_bits(f),
                bits,
                "failed round-trip for 0x{bits:04x}"
            );
        }
    }

    #[test]
    fn rabitq_self_similarity_and_ordering() {
        for &dim in &[64usize, 256, 512, 1024] {
            let d = pseudo_unit_vec(dim, 42);
            let neg_d: Vec<f32> = d.iter().map(|&v| -v).collect();
            let other = pseudo_unit_vec(dim, 999);

            let rec_d = encode_rabitq_doc(&d);
            assert_eq!(rec_d.len(), rabitq_record_size(dim));

            let lut = RaBitQLut::build(&d);
            let raw_self = rabitq_lut_sum_u8_scalar(&lut.tables, &rec_d[4..]);
            let est_self = lut.estimate_dot_from_raw_sum(raw_self, &rec_d);
            assert!(
                (est_self - 1.0).abs() < 0.03,
                "dim={dim}: expected self dot ~1.0, got {est_self}"
            );

            let rec_neg = encode_rabitq_doc(&neg_d);
            let raw_neg = rabitq_lut_sum_u8_scalar(&lut.tables, &rec_neg[4..]);
            let est_neg = lut.estimate_dot_from_raw_sum(raw_neg, &rec_neg);
            assert!(
                (est_neg + 1.0).abs() < 0.03,
                "dim={dim}: expected opposite dot ~-1.0, got {est_neg}"
            );

            let rec_other = encode_rabitq_doc(&other);
            let score_self = lut.score_record_q16(&rec_d);
            let score_other = lut.score_record_q16(&rec_other);
            let score_neg = lut.score_record_q16(&rec_neg);
            assert!(score_self > score_other, "dim={dim}");
            assert_eq!(score_neg, ScoreQ16::ZERO, "dim={dim}");
        }
    }

    #[test]
    fn rabitq_zero_vector_safe() {
        let zero = vec![0.0f32; 64];
        let rec = encode_rabitq_doc(&zero);
        assert_eq!(rec.len(), 12);
        assert_eq!(score_rabitq_doc_q16(&zero, &rec), ScoreQ16::ZERO);
    }

    #[test]
    fn sq4_encode_score_and_integer_dot() {
        let v = pseudo_unit_vec(128, 7);
        let rec = encode_sq4_doc(&v);
        assert_eq!(rec.len(), sq4_record_size(128));
        let score = score_sq4_doc_q16(&v, &rec);
        assert!(
            score.raw() > 64_000,
            "expected high SQ4 self-cosine, got {}",
            score.raw()
        );

        let neg: Vec<f32> = v.iter().map(|&x| -x).collect();
        assert_eq!(score_sq4_doc_q16(&neg, &rec), ScoreQ16::ZERO);

        // Exact integer dot check: nibbles [1, 2], [15, 0].
        let packed = [0x21u8, 0x0F];
        let q = [3i8, -4, 5, -128];
        // 3*1 + (-4)*2 + 5*15 + (-128)*0 = 3 - 8 + 75 + 0 = 70
        assert_eq!(sq4_nibble_dot_i8_scalar(&q, &packed), 70);
    }
}
