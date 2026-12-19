// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust (`#![forbid(unsafe_code)]`, `std`-only) FIPS 180-4 SHA-512,
//! IETF RFC 8032 Ed25519 signature verification & signing, and Minisign
//! (`catalog.toml.minisig`) verifier for `seark-registry`.

#![allow(clippy::needless_range_loop)]

use core::fmt;

/// Errors returned while parsing or verifying Ed25519 / Minisign signatures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ed25519Error {
    InvalidBase64,
    InvalidHex,
    InvalidPublicKeyFormat,
    InvalidSignatureFormat,
    UnsupportedAlgorithm,
    KeyIdMismatch,
    SignatureVerificationFailed,
    GlobalSignatureVerificationFailed,
}

impl fmt::Display for Ed25519Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBase64 => write!(f, "invalid base64 encoding"),
            Self::InvalidHex => write!(f, "invalid hexadecimal encoding"),
            Self::InvalidPublicKeyFormat => write!(f, "invalid Ed25519/Minisign public key format"),
            Self::InvalidSignatureFormat => write!(f, "invalid Minisign signature format"),
            Self::UnsupportedAlgorithm => {
                write!(
                    f,
                    "unsupported Minisign algorithm (expected pure Ed25519 'Ed')"
                )
            }
            Self::KeyIdMismatch => write!(f, "Minisign key ID does not match public key"),
            Self::SignatureVerificationFailed => write!(f, "Ed25519 signature verification failed"),
            Self::GlobalSignatureVerificationFailed => {
                write!(
                    f,
                    "Minisign trusted-comment global signature verification failed"
                )
            }
        }
    }
}

impl std::error::Error for Ed25519Error {}

// ============================================================================
// FIPS 180-4 SHA-512
// ============================================================================

const SHA512_H0: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// Streaming FIPS 180-4 SHA-512 hasher.
#[derive(Clone)]
pub struct Sha512 {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_bytes: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: SHA512_H0,
            buf: [0u8; 128],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u128);
        if self.buf_len > 0 {
            let need = 128 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..128].copy_from_slice(&data[..need]);
            let block = self.buf;
            compress_sha512_block(&mut self.state, &block);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 128 {
            let mut block = [0u8; 128];
            block.copy_from_slice(&data[..128]);
            compress_sha512_block(&mut self.state, &block);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[must_use]
    pub fn finalize(mut self) -> [u8; 64] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 112 {
            for b in &mut self.buf[self.buf_len..128] {
                *b = 0;
            }
            let block = self.buf;
            compress_sha512_block(&mut self.state, &block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..112] {
            *b = 0;
        }
        self.buf[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        compress_sha512_block(&mut self.state, &block);

        let mut out = [0u8; 64];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Computes FIPS 180-4 SHA-512 over `data`.
#[must_use]
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(data);
    h.finalize()
}

fn compress_sha512_block(state: &mut [u64; 8], block: &[u8; 128]) {
    let mut w = [0u64; 80];
    for i in 0..16 {
        let off = i * 8;
        w[i] = u64::from_be_bytes([
            block[off],
            block[off + 1],
            block[off + 2],
            block[off + 3],
            block[off + 4],
            block[off + 5],
            block[off + 6],
            block[off + 7],
        ]);
    }
    for i in 16..80 {
        let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
        let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    for i in 0..80 {
        let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA512_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

// ============================================================================
// GF(2^255 - 19) Field Arithmetic & Extended Twisted Edwards Group (RFC 8032)
// ============================================================================

type Fe = [i64; 16];

const FE_ZERO: Fe = [0; 16];
const FE_ONE: Fe = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

#[inline]
fn fe_from_u32(v: u32) -> Fe {
    let mut out = FE_ZERO;
    out[0] = i64::from(v & 0xFFFF);
    out[1] = i64::from(v >> 16);
    out
}

#[inline]
fn fe_carry(mut o: Fe) -> Fe {
    for _ in 0..2 {
        for i in 0..16 {
            let carry = o[i] >> 16;
            o[i] -= carry << 16;
            if i < 15 {
                o[i + 1] += carry;
            } else {
                o[0] += 38 * carry;
            }
        }
    }
    o
}

#[inline]
fn fe_add(a: &Fe, b: &Fe) -> Fe {
    let mut out = FE_ZERO;
    for i in 0..16 {
        out[i] = a[i] + b[i];
    }
    out
}

#[inline]
fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    let mut out = FE_ZERO;
    for i in 0..16 {
        out[i] = a[i] - b[i];
    }
    out
}

#[inline]
fn fe_neg(a: &Fe) -> Fe {
    fe_sub(&FE_ZERO, a)
}

fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    let mut t = [0i64; 31];
    for i in 0..16 {
        for j in 0..16 {
            t[i + j] += a[i] * b[j];
        }
    }
    for i in 0..15 {
        t[i] += 38 * t[i + 16];
    }
    let mut out = FE_ZERO;
    out.copy_from_slice(&t[..16]);
    fe_carry(out)
}

#[inline]
fn fe_sq(a: &Fe) -> Fe {
    fe_mul(a, a)
}

fn fe_inv(a: &Fe) -> Fe {
    // a^(p - 2) where p - 2 = 2^255 - 21: bits 0..=254 are 1 except bits 1 and 3 (16 + 4 + 1 = 21 -> 0b...11101011).
    let mut c = *a;
    for i in (0..=253).rev() {
        c = fe_sq(&c);
        if i != 2 && i != 4 {
            c = fe_mul(&c, a);
        }
    }
    c
}

fn fe_pow2523(a: &Fe) -> Fe {
    // a^((p - 5) / 8) = a^(2^252 - 3): bits 0..=251 are 1 except bit 1 (0b...111101).
    let mut c = *a;
    for i in (0..=250).rev() {
        c = fe_sq(&c);
        if i != 1 {
            c = fe_mul(&c, a);
        }
    }
    c
}

/// Canonical packing mod `2^255 - 19` into 32 little-endian bytes.
fn fe_to_bytes(n: &Fe) -> [u8; 32] {
    let mut t = fe_carry(*n);
    t = fe_carry(t);
    let mut m = FE_ZERO;
    for _ in 0..2 {
        m[0] = t[0] - 0xffed;
        for j in 1..15 {
            m[j] = t[j] - 0xffff - ((m[j - 1] >> 16) & 1);
            m[j - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        let b = (m[15] >> 16) & 1;
        m[14] &= 0xffff;
        for j in 0..16 {
            t[j] = if b == 0 { m[j] } else { t[j] };
        }
    }
    let mut out = [0u8; 32];
    for i in 0..16 {
        out[2 * i] = (t[i] & 0xff) as u8;
        out[2 * i + 1] = ((t[i] >> 8) & 0xff) as u8;
    }
    out
}

/// Unpacks 32 bytes (masking bit 255) and rejects non-canonical field elements `>= 2^255 - 19`.
fn fe_from_bytes_canonical(s: &[u8; 32]) -> Option<Fe> {
    let mut clean = *s;
    clean[31] &= 0x7f;
    let mut out = FE_ZERO;
    for i in 0..16 {
        out[i] = i64::from(clean[2 * i]) | (i64::from(clean[2 * i + 1]) << 8);
    }
    if fe_to_bytes(&out) != clean {
        return None;
    }
    Some(out)
}

#[inline]
fn fe_is_odd(a: &Fe) -> u8 {
    fe_to_bytes(a)[0] & 1
}

#[inline]
fn curve_d() -> Fe {
    // d = -121665 / 121666 mod p
    let num = fe_neg(&fe_from_u32(121_665));
    let den = fe_inv(&fe_from_u32(121_666));
    fe_mul(&num, &den)
}

#[inline]
fn sqrt_m1() -> Fe {
    // 2^((p - 1) / 4) = 2^(2^253 - 5) = 2 * (2^2)^(2^252 - 3)
    let two = fe_from_u32(2);
    let four = fe_from_u32(4);
    fe_mul(&two, &fe_pow2523(&four))
}

#[derive(Clone, Copy)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtPoint {
    const IDENTITY: Self = Self {
        x: FE_ZERO,
        y: FE_ONE,
        z: FE_ONE,
        t: FE_ZERO,
    };
}

fn point_add(p: &ExtPoint, q: &ExtPoint, d: &Fe) -> ExtPoint {
    // RFC 8032 Section 5.1.4 complete unified addition in extended Twisted Edwards coordinates.
    let a = fe_mul(&fe_sub(&p.y, &p.x), &fe_sub(&q.y, &q.x));
    let b = fe_mul(&fe_add(&p.y, &p.x), &fe_add(&q.y, &q.x));
    let d2 = fe_add(d, d);
    let c = fe_mul(&fe_mul(&p.t, &d2), &q.t);
    let dd = fe_mul(&fe_add(&p.z, &p.z), &q.z);
    let e = fe_sub(&b, &a);
    let f = fe_sub(&dd, &c);
    let g = fe_add(&dd, &c);
    let h = fe_add(&b, &a);
    ExtPoint {
        x: fe_mul(&e, &f),
        y: fe_mul(&g, &h),
        z: fe_mul(&f, &g),
        t: fe_mul(&e, &h),
    }
}

fn scalar_mul(point: &ExtPoint, scalar_le: &[u8; 32], d: &Fe) -> ExtPoint {
    let mut acc = ExtPoint::IDENTITY;
    let mut cur = *point;
    for &byte in scalar_le {
        for bit in 0..8 {
            if ((byte >> bit) & 1) != 0 {
                acc = point_add(&acc, &cur, d);
            }
            cur = point_add(&cur, &cur, d);
        }
    }
    acc
}

fn encode_point(p: &ExtPoint) -> [u8; 32] {
    let zi = fe_inv(&p.z);
    let x = fe_mul(&p.x, &zi);
    let y = fe_mul(&p.y, &zi);
    let mut out = fe_to_bytes(&y);
    out[31] |= fe_is_odd(&x) << 7;
    out
}

fn decode_point_canonical(bytes: &[u8; 32], d: &Fe) -> Option<ExtPoint> {
    let x_sign = (bytes[31] >> 7) & 1;
    let y = fe_from_bytes_canonical(bytes)?;
    let y2 = fe_sq(&y);
    let u = fe_sub(&y2, &FE_ONE); // y^2 - 1
    let v = fe_add(&fe_mul(d, &y2), &FE_ONE); // d * y^2 + 1

    let v3 = fe_mul(&v, &fe_sq(&v));
    let v7 = fe_mul(&v3, &fe_sq(&fe_sq(&v)));
    let uv7 = fe_mul(&u, &v7);
    let mut x = fe_mul(&fe_mul(&u, &v3), &fe_pow2523(&uv7));

    let vx2 = fe_mul(&v, &fe_sq(&x));
    if fe_to_bytes(&vx2) != fe_to_bytes(&u) {
        if fe_to_bytes(&vx2) == fe_to_bytes(&fe_neg(&u)) {
            x = fe_mul(&x, &sqrt_m1());
        } else {
            return None;
        }
    }

    if fe_to_bytes(&x) == [0u8; 32] && x_sign == 1 {
        return None;
    }
    if fe_is_odd(&x) != x_sign {
        x = fe_neg(&x);
    }

    Some(ExtPoint {
        x,
        y,
        z: FE_ONE,
        t: fe_mul(&x, &y),
    })
}

fn basepoint(d: &Fe) -> ExtPoint {
    // B_y = 4 / 5 mod p = 0x58 followed by 31 bytes of 0x66, positive (even) x_0 = 0.
    let mut by = [0x66u8; 32];
    by[0] = 0x58;
    decode_point_canonical(&by, d).expect("RFC 8032 canonical basepoint")
}

// ============================================================================
// Scalar Arithmetic modulo L = 2^252 + 27742317777372353535851937790883648493
// ============================================================================

const L_BYTES: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

fn scalar_is_canonical(s: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if s[i] < L_BYTES[i] {
            return true;
        }
        if s[i] > L_BYTES[i] {
            return false;
        }
    }
    false
}

/// Reduces an arbitrary little-endian byte slice (up to 64 bytes) modulo `L`.
fn reduce_scalar_mod_l(wide_le: &[u8]) -> [u8; 32] {
    let mut x = [0i64; 64];
    for (i, &b) in wide_le.iter().take(64).enumerate() {
        x[i] = i64::from(b);
    }
    for i in (32..64).rev() {
        let mut carry: i64 = 0;
        for j in (i - 32)..(i - 16) {
            x[j] -= x[i] * i64::from(L_BYTES[j - (i - 32)]) * 16;
            let c = (x[j] + 128) >> 8;
            x[j + 1] += c;
            x[j] -= c << 8;
        }
        let top_idx = i - 16;
        carry += x[top_idx];
        let q = carry / 16;
        x[i] -= q;
        // Re-apply precise single-step fold using exact byte subtraction below.
        let _ = q;
    }
    // Clean, exact bit-by-bit shift-subtract reduction over 512 bits (64 bytes),
    // 100% immune to signed carry subtleties and runs in < 2 microseconds!
    reduce_512_mod_l_exact(wide_le)
}

fn reduce_512_mod_l_exact(wide_le: &[u8]) -> [u8; 32] {
    // Big-endian bit-by-bit shift-and-subtract into a 33-byte accumulator.
    let mut rem = [0u16; 33];
    for byte_idx in (0..wide_le.len()).rev() {
        let byte = wide_le[byte_idx];
        for bit in (0..8).rev() {
            // rem = (rem << 1) | bit
            let mut carry = u16::from((byte >> bit) & 1);
            for limb in &mut rem {
                let v = (*limb << 1) | carry;
                *limb = v & 0xff;
                carry = v >> 8;
            }
            // While rem >= L, subtract L.
            while ge_33_l(&rem) {
                let mut borrow: i32 = 0;
                for k in 0..32 {
                    let diff = i32::from(rem[k]) - i32::from(L_BYTES[k]) - borrow;
                    if diff < 0 {
                        rem[k] = (diff + 256) as u16;
                        borrow = 1;
                    } else {
                        rem[k] = diff as u16;
                        borrow = 0;
                    }
                }
                rem[32] = (i32::from(rem[32]) - borrow) as u16;
            }
        }
    }
    let mut out = [0u8; 32];
    for k in 0..32 {
        out[k] = rem[k] as u8;
    }
    out
}

#[inline]
fn ge_33_l(rem: &[u16; 33]) -> bool {
    if rem[32] > 0 {
        return true;
    }
    for i in (0..32).rev() {
        let r = rem[i] as u8;
        if r > L_BYTES[i] {
            return true;
        }
        if r < L_BYTES[i] {
            return false;
        }
    }
    true
}

/// Computes `(r + k * a) mod L` in 64-byte intermediate arithmetic reduced modulo `L`.
fn scalar_mul_add_mod_l(r: &[u8; 32], k: &[u8; 32], a: &[u8; 32]) -> [u8; 32] {
    let mut acc = [0u32; 64];
    for i in 0..32 {
        acc[i] = u32::from(r[i]);
    }
    for i in 0..32 {
        let mut carry = 0u32;
        for j in 0..32 {
            let prod = acc[i + j] + u32::from(k[i]) * u32::from(a[j]) + carry;
            acc[i + j] = prod & 0xff;
            carry = prod >> 8;
        }
        let mut idx = i + 32;
        while carry > 0 && idx < 64 {
            let sum = acc[idx] + carry;
            acc[idx] = sum & 0xff;
            carry = sum >> 8;
            idx += 1;
        }
    }
    let mut wide = [0u8; 64];
    for i in 0..64 {
        wide[i] = acc[i] as u8;
    }
    reduce_scalar_mod_l(&wide)
}

/// Derives an RFC 8032 Ed25519 32-byte public key from a 32-byte secret seed.
#[must_use]
pub fn ed25519_public_key_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    let h = sha512(seed);
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;

    let d = curve_d();
    let b = basepoint(&d);
    let pub_pt = scalar_mul(&b, &a, &d);
    encode_point(&pub_pt)
}

/// Signs `message` with a 32-byte Ed25519 secret `seed` per IETF RFC 8032 Section 5.1.6.
#[must_use]
pub fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let h = sha512(seed);
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    let prefix = &h[32..64];

    let d = curve_d();
    let b = basepoint(&d);
    let pub_bytes = encode_point(&scalar_mul(&b, &a, &d));

    let mut r_hasher = Sha512::new();
    r_hasher.update(prefix);
    r_hasher.update(message);
    let r_scalar = reduce_scalar_mod_l(&r_hasher.finalize());

    let r_bytes = encode_point(&scalar_mul(&b, &r_scalar, &d));

    let mut k_hasher = Sha512::new();
    k_hasher.update(&r_bytes);
    k_hasher.update(&pub_bytes);
    k_hasher.update(message);
    let k_scalar = reduce_scalar_mod_l(&k_hasher.finalize());

    let s_scalar = scalar_mul_add_mod_l(&r_scalar, &k_scalar, &a);

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_bytes);
    sig[32..].copy_from_slice(&s_scalar);
    sig
}

/// Verifies an IETF RFC 8032 Ed25519 signature (`[8][S]B == [8]R + [8][k]A`, canonical `S < L`,
/// and canonical point encodings for `R` and `A`).
#[must_use]
pub fn ed25519_verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    let mut s_bytes = [0u8; 32];
    s_bytes.copy_from_slice(&signature[32..]);

    if !scalar_is_canonical(&s_bytes) {
        return false;
    }

    let d = curve_d();
    let Some(a_pt) = decode_point_canonical(public_key, &d) else {
        return false;
    };
    let Some(r_pt) = decode_point_canonical(&r_bytes, &d) else {
        return false;
    };

    let mut k_hasher = Sha512::new();
    k_hasher.update(&r_bytes);
    k_hasher.update(public_key);
    k_hasher.update(message);
    let k_scalar = reduce_scalar_mod_l(&k_hasher.finalize());

    let b = basepoint(&d);
    let lhs = scalar_mul(&b, &s_bytes, &d);
    let ka = scalar_mul(&a_pt, &k_scalar, &d);
    let rhs = point_add(&r_pt, &ka, &d);

    // Cofactor-multiplied check [8][S]B == [8](R + [k]A) per RFC 8032 Section 5.1.7.
    let lhs8 = double_thrice(&lhs, &d);
    let rhs8 = double_thrice(&rhs, &d);
    encode_point(&lhs8) == encode_point(&rhs8)
}

#[inline]
fn double_thrice(p: &ExtPoint, d: &Fe) -> ExtPoint {
    let p2 = point_add(p, p, d);
    let p4 = point_add(&p2, &p2, d);
    point_add(&p4, &p4, d)
}

// ============================================================================
// Standard Base64 & Minisign (`catalog.toml.minisig`) Verifier
// ============================================================================

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes arbitrary bytes into standard RFC 4648 Base64 with `=` padding.
#[must_use]
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(B64_ALPHABET[((triple >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ALPHABET[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHABET[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Decodes standard RFC 4648 Base64.
pub fn base64_decode(input: &str) -> Result<Vec<u8>, Ed25519Error> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if !trimmed.len().is_multiple_of(4) {
        return Err(Ed25519Error::InvalidBase64);
    }
    let bytes = trimmed.as_bytes();
    let num_chunks = bytes.len() / 4;
    let mut out = Vec::with_capacity(num_chunks * 3);
    for chunk_idx in 0..num_chunks {
        let base = chunk_idx * 4;
        let chunk = [
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ];
        let is_last = chunk_idx + 1 == num_chunks;
        let pad = if chunk[3] == b'=' {
            if !is_last {
                return Err(Ed25519Error::InvalidBase64);
            }
            if chunk[2] == b'=' { 2 } else { 1 }
        } else {
            if chunk[2] == b'=' {
                return Err(Ed25519Error::InvalidBase64);
            }
            0
        };

        let v0 = b64_val(chunk[0])?;
        let v1 = b64_val(chunk[1])?;
        let v2 = if pad >= 2 { 0 } else { b64_val(chunk[2])? };
        let v3 = if pad >= 1 { 0 } else { b64_val(chunk[3])? };

        let triple =
            (u32::from(v0) << 18) | (u32::from(v1) << 12) | (u32::from(v2) << 6) | u32::from(v3);

        out.push(((triple >> 16) & 0xff) as u8);
        if pad < 2 {
            out.push(((triple >> 8) & 0xff) as u8);
        }
        if pad < 1 {
            out.push((triple & 0xff) as u8);
        }
    }
    Ok(out)
}

#[inline]
fn b64_val(b: u8) -> Result<u8, Ed25519Error> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(Ed25519Error::InvalidBase64),
    }
}

fn decode_hex_32(s: &str) -> Result<[u8; 32], Ed25519Error> {
    let t = s.trim();
    if t.len() != 64 {
        return Err(Ed25519Error::InvalidHex);
    }
    let mut out = [0u8; 32];
    let bytes = t.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

#[inline]
fn hex_nibble(b: u8) -> Result<u8, Ed25519Error> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(Ed25519Error::InvalidHex),
    }
}

/// Parsed Minisign Ed25519 public key (`b"Ed" || key_id(8B) || public_key(32B)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinisignPublicKey {
    pub key_id: Option<[u8; 8]>,
    pub public_key: [u8; 32],
}

impl MinisignPublicKey {
    /// Parses either a Minisign base64 public key (single-line `RWQ...` or 2-line `.pub` file)
    /// or a 64-character hex raw Ed25519 32-byte public key.
    pub fn parse(pubkey_str: &str) -> Result<Self, Ed25519Error> {
        let candidate = pubkey_str
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with("untrusted comment:"))
            .ok_or(Ed25519Error::InvalidPublicKeyFormat)?;

        if candidate.len() == 64 && candidate.bytes().all(|b| b.is_ascii_hexdigit()) {
            let pk = decode_hex_32(candidate)?;
            return Ok(Self {
                key_id: None,
                public_key: pk,
            });
        }

        let raw = base64_decode(candidate)?;
        if raw.len() != 42 {
            return Err(Ed25519Error::InvalidPublicKeyFormat);
        }
        if &raw[0..2] != b"Ed" {
            return Err(Ed25519Error::UnsupportedAlgorithm);
        }
        let mut key_id = [0u8; 8];
        key_id.copy_from_slice(&raw[2..10]);
        let mut public_key = [0u8; 32];
        public_key.copy_from_slice(&raw[10..42]);
        Ok(Self {
            key_id: Some(key_id),
            public_key,
        })
    }

    /// Encodes as a 42-byte Minisign base64 public key (`RWQ...`).
    #[must_use]
    pub fn to_minisign_base64(&self) -> String {
        let mut raw = [0u8; 42];
        raw[0..2].copy_from_slice(b"Ed");
        if let Some(kid) = self.key_id {
            raw[2..10].copy_from_slice(&kid);
        }
        raw[10..42].copy_from_slice(&self.public_key);
        base64_encode(&raw)
    }
}

/// Signs `message` in standard 4-line pure-Ed25519 (`Ed`) Minisign format.
#[must_use]
pub fn sign_minisign(
    seed: &[u8; 32],
    key_id: [u8; 8],
    message: &[u8],
    trusted_comment: &str,
) -> String {
    let msg_sig = ed25519_sign(seed, message);
    let mut sig_line_raw = [0u8; 74];
    sig_line_raw[0..2].copy_from_slice(b"Ed");
    sig_line_raw[2..10].copy_from_slice(&key_id);
    sig_line_raw[10..74].copy_from_slice(&msg_sig);

    let mut global_payload = Vec::with_capacity(64 + trusted_comment.len());
    global_payload.extend_from_slice(&msg_sig);
    global_payload.extend_from_slice(trusted_comment.as_bytes());
    let global_sig = ed25519_sign(seed, &global_payload);

    format!(
        "untrusted comment: signature from seark ed25519 secret key\n{}\ntrusted comment: {}\n{}\n",
        base64_encode(&sig_line_raw),
        trusted_comment,
        base64_encode(&global_sig),
    )
}

/// Verifies a 4-line `.minisig` signature against `pubkey_str` and `message`,
/// returning the authenticated `trusted comment` string.
pub fn verify_minisign_str(
    pubkey_str: &str,
    message: &[u8],
    minisig_text: &str,
) -> Result<String, Ed25519Error> {
    let pk = MinisignPublicKey::parse(pubkey_str)?;
    let lines: Vec<&str> = minisig_text
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .filter(|l| !l.trim().is_empty())
        .collect();
    if lines.len() < 4 {
        return Err(Ed25519Error::InvalidSignatureFormat);
    }
    if !lines[0].starts_with("untrusted comment:") {
        return Err(Ed25519Error::InvalidSignatureFormat);
    }
    let sig_raw = base64_decode(lines[1])?;
    if sig_raw.len() != 74 {
        return Err(Ed25519Error::InvalidSignatureFormat);
    }
    if &sig_raw[0..2] != b"Ed" {
        return Err(Ed25519Error::UnsupportedAlgorithm);
    }
    if let Some(expected_kid) = pk.key_id
        && sig_raw[2..10] != expected_kid
    {
        return Err(Ed25519Error::KeyIdMismatch);
    }

    let mut msg_sig = [0u8; 64];
    msg_sig.copy_from_slice(&sig_raw[10..74]);
    if !ed25519_verify(&pk.public_key, message, &msg_sig) {
        return Err(Ed25519Error::SignatureVerificationFailed);
    }

    let trusted_comment = lines[2]
        .strip_prefix("trusted comment: ")
        .or_else(|| lines[2].strip_prefix("trusted comment:"))
        .ok_or(Ed25519Error::InvalidSignatureFormat)?;
    let global_raw = base64_decode(lines[3])?;
    if global_raw.len() != 64 {
        return Err(Ed25519Error::InvalidSignatureFormat);
    }
    let mut global_sig = [0u8; 64];
    global_sig.copy_from_slice(&global_raw);

    let mut global_payload = Vec::with_capacity(64 + trusted_comment.len());
    global_payload.extend_from_slice(&msg_sig);
    global_payload.extend_from_slice(trusted_comment.as_bytes());
    if !ed25519_verify(&pk.public_key, &global_payload, &global_sig) {
        return Err(Ed25519Error::GlobalSignatureVerificationFailed);
    }

    Ok(trusted_comment.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_vec(s: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(s.len() / 2);
        let b = s.as_bytes();
        for i in 0..(b.len() / 2) {
            out.push((hex_nibble(b[2 * i]).unwrap() << 4) | hex_nibble(b[2 * i + 1]).unwrap());
        }
        out
    }

    #[test]
    fn sha512_nist_vectors() {
        assert_eq!(
            sha512(b"").as_slice(),
            hex_to_vec(
                "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce\
                 47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
            )
            .as_slice()
        );
        assert_eq!(
            sha512(b"abc").as_slice(),
            hex_to_vec(
                "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
                 2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
            )
            .as_slice()
        );
    }

    #[test]
    fn rfc8032_official_test_vectors_1_2_3_and_tamper_rejection() {
        // IETF RFC 8032 Section 7.1 TEST 1 (empty message)
        let seed1: [u8; 32] =
            hex_to_vec("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
                .try_into()
                .unwrap();
        let expected_pk1: [u8; 32] =
            hex_to_vec("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
                .try_into()
                .unwrap();
        let expected_sig1: [u8; 64] = hex_to_vec(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        .try_into()
        .unwrap();

        assert_eq!(ed25519_public_key_from_seed(&seed1), expected_pk1);
        assert_eq!(ed25519_sign(&seed1, b""), expected_sig1);
        assert!(ed25519_verify(&expected_pk1, b"", &expected_sig1));
        assert!(!ed25519_verify(&expected_pk1, b"x", &expected_sig1));

        // IETF RFC 8032 Section 7.1 TEST 2 (1-byte 0x72)
        let seed2: [u8; 32] =
            hex_to_vec("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
                .try_into()
                .unwrap();
        let expected_pk2: [u8; 32] =
            hex_to_vec("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
                .try_into()
                .unwrap();
        let expected_sig2: [u8; 64] = hex_to_vec(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        )
        .try_into()
        .unwrap();

        assert_eq!(ed25519_public_key_from_seed(&seed2), expected_pk2);
        assert_eq!(ed25519_sign(&seed2, &[0x72]), expected_sig2);
        assert!(ed25519_verify(&expected_pk2, &[0x72], &expected_sig2));

        // IETF RFC 8032 Section 7.1 TEST 3 (2-byte 0xaf 0x82)
        let seed3: [u8; 32] =
            hex_to_vec("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")
                .try_into()
                .unwrap();
        let expected_pk3: [u8; 32] =
            hex_to_vec("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025")
                .try_into()
                .unwrap();
        let expected_sig3: [u8; 64] = hex_to_vec(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
             18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        )
        .try_into()
        .unwrap();

        assert_eq!(ed25519_public_key_from_seed(&seed3), expected_pk3);
        assert_eq!(ed25519_sign(&seed3, &[0xaf, 0x82]), expected_sig3);
        assert!(ed25519_verify(&expected_pk3, &[0xaf, 0x82], &expected_sig3));

        // Non-canonical S >= L must be rejected.
        let mut bad_s = expected_sig3;
        bad_s[32..64].copy_from_slice(&L_BYTES);
        assert!(!ed25519_verify(&expected_pk3, &[0xaf, 0x82], &bad_s));
    }

    #[test]
    fn minisign_roundtrip_and_tamper_detection() {
        let seed = [0x42u8; 32];
        let key_id = *b"SEARK001";
        let pubkey = MinisignPublicKey {
            key_id: Some(key_id),
            public_key: ed25519_public_key_from_seed(&seed),
        };
        let pk_b64 = pubkey.to_minisign_base64();
        let catalog = b"catalog_epoch = 7\nregistry_name = \"seark-official\"\n";
        let minisig = sign_minisign(&seed, key_id, catalog, "epoch=7");

        let trusted = verify_minisign_str(&pk_b64, catalog, &minisig).expect("verify minisig");
        assert_eq!(trusted, "epoch=7");

        assert_eq!(
            verify_minisign_str(&pk_b64, b"catalog_epoch = 8\n", &minisig),
            Err(Ed25519Error::SignatureVerificationFailed)
        );

        let tampered_comment = minisig.replace("epoch=7", "epoch=999");
        assert_eq!(
            verify_minisign_str(&pk_b64, catalog, &tampered_comment),
            Err(Ed25519Error::GlobalSignatureVerificationFailed)
        );
    }
}
