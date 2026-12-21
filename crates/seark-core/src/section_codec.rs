// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-copy, bounds-checked section codecs for `.srk` v1 Sections 4, 5, 6, and 7,
//! deterministic offline sparse/dense feature extraction, and a self-contained
//! pure-Rust LZ77 frame codec (`std`-only, zero unsafe).

use std::collections::{BTreeMap, HashMap};

use crate::bmw::{PostingBlock, TermPostingList};
use crate::checked_slice::{CheckedSlice, SliceBoundsError};
use crate::hash::xxh3_64;
use crate::ident_index::{
    IdentEntry, IdentIndex, expand_symbol_index_terms, expand_symbol_phonetic_terms,
    extract_query_identifiers,
};
use crate::phonetic::{
    CharScript, ascii_consonant_skeletons, is_japanese_hiragana_stopword,
    katakana_consonant_skeleton, phonetic_term_key, split_script_runs,
};
use crate::srk_format::SrkVerifyError;

/// Section 4 magic (`SparseInverted`).
pub const SPARSE_MAGIC: [u8; 4] = *b"SSPW";
/// Section 6 magic (`CompactMetadata`).
pub const META_MAGIC: [u8; 4] = *b"SMET";
/// Section 7 magic (`BodyChunks`).
pub const BODY_MAGIC: [u8; 4] = *b"SBOD";

/// Maximum postings per block in Section 4 (`SparseInverted`).
pub const SPARSE_BLOCK_SIZE: usize = 128;
/// Maximum top-weighted sparse terms retained per document.
pub const MAX_DOC_SPARSE_TERMS: usize = 64;
/// Maximum unique sparse terms retained per query.
pub const MAX_QUERY_SPARSE_TERMS: usize = 32;
/// Number of documents stored per seekable compressed frame in Sections 6 and 7.
pub const FRAME_DOCS: usize = 64;

const SPARSE_HEADER_LEN: u64 = 12;
const SPARSE_VOCAB_ENTRY_LEN: u64 = 20;
const SPARSE_BLOCK_HEADER_LEN: u64 = 8;

const IDENT_PREFIX_BUCKETS: usize = 65_536;
const IDENT_PREFIX_OFFSETS_LEN: usize = IDENT_PREFIX_BUCKETS + 1;
const IDENT_HEADER_LEN: u64 = 4 + 4 + (IDENT_PREFIX_OFFSETS_LEN as u64) * 4;
const IDENT_ENTRY_LEN: u64 = 20;

const META_HEADER_LEN: u64 = 32;
const META_FIXED_ENTRY_LEN: u64 = 16;
const FRAME_ENTRY_LEN: u64 = 16;
const BODY_HEADER_LEN: u64 = 16;

const LZ_TAG_RAW: u8 = 0x00;
const LZ_TAG_COMPRESSED: u8 = 0x01;

#[inline]
fn codec_err(offset: u64, len: u64, total: usize) -> SrkVerifyError {
    SrkVerifyError::Bounds(SliceBoundsError::OutOfBounds { offset, len, total })
}

// ============================================================================
// Deterministic Query & Doc Feature Extraction
// ============================================================================

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "const", "do", "does", "else",
    "false", "fn", "for", "from", "has", "have", "how", "if", "impl", "in", "into", "is", "it",
    "its", "let", "mut", "not", "of", "on", "or", "pub", "return", "self", "should", "struct",
    "that", "the", "their", "then", "there", "these", "this", "to", "true", "type", "use", "var",
    "was", "were", "what", "when", "where", "which", "who", "will", "with", "would",
];

#[inline]
fn is_stopword(tok: &str) -> bool {
    STOPWORDS.binary_search(&tok).is_ok()
}

/// Splits multilingual + code text into normalized lexical tokens AND cross-script
/// `ph:<skeleton>` consonant-skeleton features.
///
/// - Splits Unicode script transitions (`Katakana` ↔ `Hiragana` ↔ `CjkKanji` ↔ `AsciiAlnum`)
///   so space-free Japanese sentences (`"参照カウントと共有ポインタ"`) separate cleanly.
/// - Splits `camelCase` / `PascalCase` inside ASCII runs while emitting both subwords and
///   their `ph:<skeleton>` keys (at secondary weight for ASCII docs, primary weight for Katakana).
fn extract_sparse_token_events(text: &str, include_ascii_phonetic: bool) -> Vec<(String, u32)> {
    let mut events: Vec<(String, u32)> = Vec::new();

    for (word, script) in split_script_runs(text) {
        match script {
            CharScript::AsciiAlnum => {
                // If `word` is a compound CamelCase word (`HashMap`, `BufReader`, `BTreeMap`),
                // also emit the whole compound's consonant skeleton so single Katakana compounds
                // (`ハッシュマップ`, `バッファリーダ`, `ビーツリーマップ`) match directly!
                let mut subparts: Vec<String> = Vec::new();
                let mut part = String::new();
                let mut prev_is_lower_or_digit = false;
                let chars: Vec<char> = word.chars().collect();
                for (i, &ch) in chars.iter().enumerate() {
                    let next_is_lower = chars.get(i + 1).is_some_and(|c| c.is_lowercase());
                    let split_here = !part.is_empty()
                        && ch.is_uppercase()
                        && (prev_is_lower_or_digit || next_is_lower);
                    if split_here {
                        subparts.push(part.to_lowercase());
                        part.clear();
                    }
                    part.push(ch);
                    prev_is_lower_or_digit = ch.is_lowercase() || ch.is_ascii_digit();
                }
                if !part.is_empty() {
                    subparts.push(part.to_lowercase());
                }

                if subparts.len() >= 2 {
                    let whole_lower = word.to_lowercase();
                    if whole_lower.len() >= 2 && !is_stopword(&whole_lower) {
                        events.push((whole_lower, 2));
                    }
                    if include_ascii_phonetic {
                        for skel in ascii_consonant_skeletons(&word) {
                            events.push((phonetic_term_key(&skel), 1));
                        }
                    }
                }
                for lower in subparts {
                    if lower.len() >= 2 && !is_stopword(&lower) {
                        events.push((lower.clone(), 2));
                        if include_ascii_phonetic {
                            for skel in ascii_consonant_skeletons(&lower) {
                                events.push((phonetic_term_key(&skel), 1));
                            }
                        }
                    }
                }
            }
            CharScript::Katakana => {
                if word.chars().count() >= 2 {
                    events.push((word.clone(), 2));
                }
                if let Some(skel) = katakana_consonant_skeleton(&word) {
                    events.push((phonetic_term_key(&skel), 3));
                }
            }
            CharScript::Hiragana => {
                if !is_japanese_hiragana_stopword(&word) {
                    events.push((word, 1));
                }
            }
            CharScript::CjkKanji => {
                let chars: Vec<char> = word.chars().collect();
                if !chars.is_empty() {
                    events.push((word.clone(), 2));
                    if chars.len() >= 3 {
                        for win in chars.windows(2) {
                            let bg: String = win.iter().collect();
                            events.push((bg, 1));
                        }
                    }
                }
            }
            CharScript::OtherAlnum => {
                let lower = word.to_lowercase();
                if lower.chars().count() >= 2 {
                    events.push((lower, 2));
                }
            }
            CharScript::Separator => {}
        }
    }

    events
}

/// Document-side sparse tokenizer: lowercased alphanumeric/subword + snake/camel +
/// Unicode script-boundary tokens + cross-script `ph:<skeleton>` keys, stopword filtered,
/// log-scaled `u8` weights (`1..=255`), capped at the top [`MAX_DOC_SPARSE_TERMS`] terms.
#[must_use]
pub fn tokenize_sparse_terms(text: &str) -> Vec<(u64, u8)> {
    let events = extract_sparse_token_events(text, true);
    if events.is_empty() {
        return Vec::new();
    }

    let mut counts: HashMap<u64, u32> = HashMap::new();
    for (tok, weight_units) in events {
        let h = xxh3_64(tok.as_bytes());
        *counts.entry(h).or_insert(0) += weight_units;
    }

    let mut weighted: Vec<(u64, u8)> = counts
        .into_iter()
        .map(|(h, tf_units)| {
            // Lexical tokens contribute 2 units per occurrence (`tf = tf_units / 2.0`),
            // while secondary ASCII `ph:` skeletons contribute 1 unit so lexical tokens
            // always take priority before `MAX_DOC_SPARSE_TERMS` truncation.
            let effective_tf = (tf_units as f64) * 0.5;
            let scaled = (1.0 + 32.0 * (1.0 + effective_tf).ln())
                .round()
                .clamp(1.0, 255.0) as u8;
            (h, scaled)
        })
        .collect();

    weighted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    weighted.truncate(MAX_DOC_SPARSE_TERMS);
    weighted.sort_unstable_by_key(|&(h, _)| h);
    weighted
}

/// Query-side sparse tokenizer: up to 32 unique tokens with IDF weight `u16`.
/// Emits `ph:<skeleton>` keys automatically for Katakana loanwords (without diluting
/// pure-English queries with redundant phonetic tokens).
pub fn tokenize_sparse_query(query: &str, idf_lookup: impl Fn(u64) -> u16) -> Vec<(u64, u16)> {
    let events = extract_sparse_token_events(query, false);
    if events.is_empty() {
        return Vec::new();
    }

    let mut seen: BTreeMap<u64, u16> = BTreeMap::new();
    for (tok, _) in events {
        let h = xxh3_64(tok.as_bytes());
        if let std::collections::btree_map::Entry::Vacant(e) = seen.entry(h) {
            let w = idf_lookup(h);
            e.insert(w);
            if seen.len() >= MAX_QUERY_SPARSE_TERMS {
                break;
            }
        }
    }

    seen.into_iter().collect()
}

/// Deterministic L2-normalized feature-hashed character 3/4-gram + word token
/// random-projection embedding (`||v||_2 = 1.0`, `dense_dim` multiple of 64).
#[must_use]
pub fn encode_text_dense_f32(text: &str, dense_dim: usize) -> Vec<f32> {
    if dense_dim == 0 {
        return Vec::new();
    }
    let dim = if dense_dim.is_multiple_of(64) {
        dense_dim
    } else {
        dense_dim.div_ceil(64) * 64
    };
    let mut vec = vec![0.0f32; dim];

    let normalized: String = text
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();

    // Word & cross-script consonant-skeleton features.
    for (tok, weight_units) in extract_sparse_token_events(text, true) {
        let w = if tok.starts_with("ph:") {
            if weight_units >= 3 { 2.2 } else { 0.25 }
        } else {
            2.0
        };
        let h0 = xxh3_64(tok.as_bytes());
        let h1 = h0.rotate_left(17) ^ 0x9E37_79B9_7F4A_7C15;
        let idx0 = (h0 as usize) % dim;
        let sign0 = if (h0 >> 63) == 0 { 1.0 } else { -1.0 };
        let idx1 = (h1 as usize) % dim;
        let sign1 = if (h1 >> 63) == 0 { 1.0 } else { -1.0 };
        vec[idx0] += w * sign0;
        vec[idx1] += w * sign1;
    }

    // Character 3-gram and 4-gram features.
    let chars: Vec<char> = normalized.chars().collect();
    for n in [3usize, 4usize] {
        if chars.len() < n {
            continue;
        }
        let mut gram = String::with_capacity(n * 4);
        for win in chars.windows(n) {
            if win.iter().all(|c| *c == ' ') {
                continue;
            }
            gram.clear();
            gram.push(if n == 3 { '3' } else { '4' });
            gram.push(':');
            for &c in win {
                gram.push(c);
            }
            let h = xxh3_64(gram.as_bytes());
            let idx = (h as usize) % dim;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign;
        }
    }

    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = 1.0 / norm_sq.sqrt();
        for v in &mut vec {
            *v *= inv;
        }
    }
    vec
}

/// Packs an `f32` embedding into LSB-first 1-bit binary codes (`v >= 0.0 -> 1`).
#[must_use]
pub fn pack_binary1b_from_f32(vec: &[f32]) -> Vec<u8> {
    let n_bytes = vec.len().div_ceil(8);
    let mut out = vec![0u8; n_bytes];
    for (i, &v) in vec.iter().enumerate() {
        if v >= 0.0 {
            out[i / 8] |= 1u8 << (i % 8);
        }
    }
    out
}

/// Quantizes an `f32` query embedding into `i8` values clamped to `-127..=127`.
#[must_use]
pub fn quantize_query_i8(vec: &[f32]) -> Vec<i8> {
    let max_abs = vec.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return vec![0i8; vec.len()];
    }
    let scale = 127.0 / max_abs;
    vec.iter()
        .map(|&v| (v * scale).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

// ============================================================================
// Self-Contained Pure-Rust LZ77 Frame Codec
// ============================================================================

/// Compresses `raw` using a deterministic pure-Rust LZ77 byte codec.
/// Stores uncompressed bytes with a `0x00` tag when incompressible.
#[must_use]
pub fn compress_lz77_frame(raw: &[u8]) -> Vec<u8> {
    if raw.len() < 8 {
        let mut out = Vec::with_capacity(1 + raw.len());
        out.push(LZ_TAG_RAW);
        out.extend_from_slice(raw);
        return out;
    }

    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut table = vec![u32::MAX; HASH_SIZE];

    let mut out = Vec::with_capacity(raw.len());
    out.push(LZ_TAG_COMPRESSED);

    let mut literals: Vec<u8> = Vec::with_capacity(128);
    let flush_literals = |lits: &mut Vec<u8>, dst: &mut Vec<u8>| {
        let mut pos = 0;
        while pos < lits.len() {
            let chunk = (lits.len() - pos).min(128);
            dst.push((chunk - 1) as u8);
            dst.extend_from_slice(&lits[pos..pos + chunk]);
            pos += chunk;
        }
        lits.clear();
    };

    let mut i = 0usize;
    while i < raw.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if i + 3 <= raw.len() {
            let h =
                (((raw[i] as usize) << 10) ^ ((raw[i + 1] as usize) << 5) ^ (raw[i + 2] as usize))
                    & (HASH_SIZE - 1);
            let prev = table[h];
            table[h] = i as u32;

            if prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if (1..=65_535).contains(&dist) {
                    let max_len = (raw.len() - i).min(130);
                    let mut m = 0usize;
                    while m < max_len && raw[p + m] == raw[i + m] {
                        m += 1;
                    }
                    if m >= 3 {
                        best_len = m;
                        best_dist = dist;
                    }
                }
            }
        }

        if best_len >= 3 {
            flush_literals(&mut literals, &mut out);
            out.push(0x80 | ((best_len - 3) as u8));
            out.extend_from_slice(&(best_dist as u16).to_le_bytes());
            // Update hash table for skipped positions.
            for k in 1..best_len {
                let idx = i + k;
                if idx + 3 <= raw.len() {
                    let h = (((raw[idx] as usize) << 10)
                        ^ ((raw[idx + 1] as usize) << 5)
                        ^ (raw[idx + 2] as usize))
                        & (HASH_SIZE - 1);
                    table[h] = idx as u32;
                }
            }
            i += best_len;
        } else {
            literals.push(raw[i]);
            if literals.len() == 128 {
                flush_literals(&mut literals, &mut out);
            }
            i += 1;
        }
    }
    flush_literals(&mut literals, &mut out);

    if out.len() > raw.len() {
        let mut fallback = Vec::with_capacity(1 + raw.len());
        fallback.push(LZ_TAG_RAW);
        fallback.extend_from_slice(raw);
        fallback
    } else {
        out
    }
}

/// Decompresses a frame produced by `compress_lz77_frame` with strict bounds checks.
pub fn decompress_lz77_frame(
    comp: CheckedSlice<'_>,
    expected_raw_len: usize,
) -> Result<Vec<u8>, SrkVerifyError> {
    let total = comp.len();
    if total == 0 {
        return Err(codec_err(0, 1, total));
    }
    let tag = comp.read_u8(0)?;
    match tag {
        LZ_TAG_RAW => {
            let payload = comp.subslice(1, expected_raw_len as u64)?;
            Ok(payload.as_bytes().to_vec())
        }
        LZ_TAG_COMPRESSED => {
            let mut out = Vec::with_capacity(expected_raw_len);
            let mut cursor = 1u64;
            let end = total as u64;
            while cursor < end {
                let ctrl = comp.read_u8(cursor)?;
                cursor += 1;
                if ctrl < 128 {
                    let lit_len = (ctrl as usize) + 1;
                    if out.len().saturating_add(lit_len) > expected_raw_len {
                        return Err(codec_err(cursor, lit_len as u64, total));
                    }
                    let lit = comp.subslice(cursor, lit_len as u64)?;
                    out.extend_from_slice(lit.as_bytes());
                    cursor += lit_len as u64;
                } else {
                    let match_len = ((ctrl - 128) as usize) + 3;
                    let dist = comp.read_u16_le(cursor)? as usize;
                    cursor += 2;
                    if dist == 0
                        || dist > out.len()
                        || out.len().saturating_add(match_len) > expected_raw_len
                    {
                        return Err(codec_err(cursor, match_len as u64, total));
                    }
                    for _ in 0..match_len {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
            if out.len() != expected_raw_len {
                return Err(codec_err(
                    cursor,
                    (expected_raw_len.saturating_sub(out.len())) as u64,
                    total,
                ));
            }
            Ok(out)
        }
        _ => Err(codec_err(0, 1, total)),
    }
}

// ============================================================================
// Section 4 (`SparseInverted`) Codec
// ============================================================================

/// Builds Section 4 (`SparseInverted`) bytes from per-document `(term_hash, weight)` lists.
#[must_use]
pub fn build_sparse_section(docs_terms: &[Vec<(u64, u8)>]) -> Vec<u8> {
    let total_docs = docs_terms.len() as u32;
    let mut inverted: BTreeMap<u64, Vec<(u32, u8)>> = BTreeMap::new();

    for (doc_idx, terms) in docs_terms.iter().enumerate() {
        let doc_id = doc_idx as u32;
        for &(term_hash, weight) in terms {
            if weight == 0 {
                continue;
            }
            let list = inverted.entry(term_hash).or_default();
            if let Some(last) = list.last_mut()
                && last.0 == doc_id
            {
                last.1 = last.1.max(weight);
            } else {
                list.push((doc_id, weight));
            }
        }
    }

    let vocab_count = inverted.len() as u32;
    let postings_start =
        (SPARSE_HEADER_LEN + (vocab_count as u64) * SPARSE_VOCAB_ENTRY_LEN) as usize;

    let mut postings_buf = Vec::new();
    let mut dir_buf =
        Vec::with_capacity((vocab_count as usize) * (SPARSE_VOCAB_ENTRY_LEN as usize));

    for (term_hash, postings) in inverted {
        let postings_off = (postings_start + postings_buf.len()) as u32;
        let df = postings.len() as u32;
        let mut global_max_w = 0u8;
        let mut block_count = 0u16;

        for chunk in postings.chunks(SPARSE_BLOCK_SIZE) {
            let max_doc_id = chunk.last().map_or(0, |&(d, _)| d);
            let mut max_w = 0u8;
            for &(_, w) in chunk {
                max_w = max_w.max(w);
            }
            global_max_w = global_max_w.max(max_w);
            let count = chunk.len() as u8;

            postings_buf.extend_from_slice(&max_doc_id.to_le_bytes());
            postings_buf.push(max_w);
            postings_buf.push(count);
            postings_buf.extend_from_slice(&0u16.to_le_bytes());

            for &(doc_id, _) in chunk {
                postings_buf.extend_from_slice(&doc_id.to_le_bytes());
            }
            for &(_, w) in chunk {
                postings_buf.push(w);
            }
            block_count = block_count.saturating_add(1);
        }

        dir_buf.extend_from_slice(&term_hash.to_le_bytes());
        dir_buf.extend_from_slice(&postings_off.to_le_bytes());
        dir_buf.extend_from_slice(&df.to_le_bytes());
        dir_buf.extend_from_slice(&block_count.to_le_bytes());
        dir_buf.push(global_max_w);
        dir_buf.push(0u8); // pad
    }

    let mut out = Vec::with_capacity(postings_start + postings_buf.len());
    out.extend_from_slice(&SPARSE_MAGIC);
    out.extend_from_slice(&vocab_count.to_le_bytes());
    out.extend_from_slice(&total_docs.to_le_bytes());
    out.extend_from_slice(&dir_buf);
    out.extend_from_slice(&postings_buf);
    out
}

/// Deterministic IDF weight (`u16`) computed from `(total_docs, df)`.
#[inline]
#[must_use]
pub fn compute_idf_weight_u16(total_docs: u32, df: u32) -> u16 {
    if total_docs == 0 || df == 0 {
        return 0;
    }
    let idf = (1.0 + (total_docs as f64 + 1.0) / (df as f64 + 0.5)).ln();
    (idf * 64.0).round().clamp(1.0, u16::MAX as f64) as u16
}

/// Zero-copy view over `.srk` Section 4 (`SparseInverted`).
#[derive(Clone, Copy, Debug)]
pub struct SparseSectionView<'a> {
    slice: CheckedSlice<'a>,
    vocab_count: u32,
    total_docs: u32,
}

impl<'a> SparseSectionView<'a> {
    /// Parses and bounds-checks the Section 4 header and vocabulary directory extent.
    pub fn parse(slice: CheckedSlice<'a>) -> Result<Self, SrkVerifyError> {
        let total = slice.len();
        let magic = slice.read_array::<4>(0)?;
        if magic != SPARSE_MAGIC {
            return Err(codec_err(0, 4, total));
        }
        let vocab_count = slice.read_u32_le(4)?;
        let total_docs = slice.read_u32_le(8)?;
        let dir_bytes = u64::from(vocab_count)
            .checked_mul(SPARSE_VOCAB_ENTRY_LEN)
            .ok_or_else(|| codec_err(SPARSE_HEADER_LEN, u64::MAX, total))?;
        let dir_end = SPARSE_HEADER_LEN
            .checked_add(dir_bytes)
            .ok_or_else(|| codec_err(SPARSE_HEADER_LEN, dir_bytes, total))?;
        if dir_end > total as u64 {
            return Err(codec_err(SPARSE_HEADER_LEN, dir_bytes, total));
        }
        Ok(Self {
            slice,
            vocab_count,
            total_docs,
        })
    }

    #[must_use]
    pub const fn vocab_count(&self) -> u32 {
        self.vocab_count
    }

    #[must_use]
    pub const fn total_docs(&self) -> u32 {
        self.total_docs
    }

    /// Binary-searches `term_hash` directly in `CheckedSlice<'a>` (zero heap allocation).
    /// Returns `(postings_off, df, block_count, global_max_w)`.
    pub fn lookup_entry(
        &self,
        term_hash: u64,
    ) -> Result<Option<(u32, u32, u16, u8)>, SrkVerifyError> {
        let mut lo = 0u64;
        let mut hi = u64::from(self.vocab_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = SPARSE_HEADER_LEN + mid * SPARSE_VOCAB_ENTRY_LEN;
            let h = self.slice.read_u64_le(off)?;
            match h.cmp(&term_hash) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let postings_off = self.slice.read_u32_le(off + 8)?;
                    let df = self.slice.read_u32_le(off + 12)?;
                    let block_count = self.slice.read_u16_le(off + 16)?;
                    let global_max_w = self.slice.read_u8(off + 18)?;
                    return Ok(Some((postings_off, df, block_count, global_max_w)));
                }
            }
        }
        Ok(None)
    }

    /// Computes deterministic IDF `u16` for `term_hash` via zero-copy binary search.
    #[must_use]
    pub fn idf_lookup(&self, term_hash: u64) -> u16 {
        match self.lookup_entry(term_hash) {
            Ok(Some((_, df, _, _))) => compute_idf_weight_u16(self.total_docs, df),
            _ => 0,
        }
    }

    /// Materializes a `TermPostingList` for a single matched query term.
    pub fn materialize_term_list(
        &self,
        term_id: u32,
        term_hash: u64,
        query_weight: u16,
    ) -> Result<Option<TermPostingList>, SrkVerifyError> {
        if query_weight == 0 {
            return Ok(None);
        }
        let Some((postings_off, _df, block_count, global_max_w)) = self.lookup_entry(term_hash)?
        else {
            return Ok(None);
        };

        let mut cursor = u64::from(postings_off);
        let mut blocks = Vec::with_capacity(usize::from(block_count));
        for _ in 0..block_count {
            let max_doc_id = self.slice.read_u32_le(cursor)?;
            let max_weight = self.slice.read_u8(cursor + 4)?;
            let count = self.slice.read_u8(cursor + 5)?;
            cursor += SPARSE_BLOCK_HEADER_LEN;

            let n = usize::from(count);
            let doc_bytes = self.slice.subslice(cursor, (n as u64) * 4)?;
            cursor += (n as u64) * 4;
            let weight_bytes = self.slice.subslice(cursor, n as u64)?;
            cursor += n as u64;

            let mut doc_ids = Vec::with_capacity(n);
            for i in 0..n {
                doc_ids.push(doc_bytes.read_u32_le((i as u64) * 4)?);
            }
            let weights = weight_bytes.as_bytes().to_vec();

            blocks.push(PostingBlock {
                max_doc_id,
                max_weight,
                doc_ids,
                weights,
            });
        }

        Ok(Some(TermPostingList {
            term_id,
            query_weight,
            global_max_weight: global_max_w,
            blocks,
        }))
    }

    /// Materializes `TermPostingList`s ONLY for matched query terms (`<= 32` terms)
    /// to feed `crate::bmw::bmw_search_top_k`.
    pub fn materialize_query_lists(
        &self,
        query_terms: &[(u64, u16)],
    ) -> Result<Vec<TermPostingList>, SrkVerifyError> {
        let mut lists = Vec::new();
        for (idx, &(term_hash, qw)) in query_terms.iter().take(MAX_QUERY_SPARSE_TERMS).enumerate() {
            if let Some(list) = self.materialize_term_list(idx as u32, term_hash, qw)? {
                lists.push(list);
            }
        }
        Ok(lists)
    }
}

// ============================================================================
// Section 5 (`IdentifierInverted`) Zero-Copy Lookup
// ============================================================================

/// Builds Section 5 (`IdentifierInverted`) from per-document text/title strings.
/// Returns `(elem_count, section_bytes)`.
#[must_use]
pub fn build_ident_section(doc_texts_and_titles: &[&str]) -> (u64, Vec<u8>) {
    // Map term -> (doc_id -> is_exact_path (ORed if seen exact)).
    let mut term_docs: BTreeMap<String, BTreeMap<u32, bool>> = BTreeMap::new();

    for (doc_idx, text) in doc_texts_and_titles.iter().enumerate() {
        let doc_id = doc_idx as u32;
        for ident in extract_query_identifiers(text) {
            for (term, is_exact) in expand_symbol_index_terms(&ident) {
                let entry = term_docs
                    .entry(term)
                    .or_default()
                    .entry(doc_id)
                    .or_insert(false);
                *entry |= is_exact;
            }
            for (ph_term, is_leaf_exact) in expand_symbol_phonetic_terms(&ident) {
                let entry = term_docs
                    .entry(ph_term)
                    .or_default()
                    .entry(doc_id)
                    .or_insert(false);
                *entry |= is_leaf_exact;
            }
        }
    }

    let mut postings_buf = Vec::new();
    let mut raw_entries: Vec<(String, u64, u32)> = Vec::with_capacity(term_docs.len());

    for (term, docs) in term_docs {
        let postings_off = postings_buf.len() as u64;
        let df = docs.len() as u32;
        for (doc_id, is_exact) in docs {
            let encoded = (doc_id << 1) | u32::from(is_exact);
            postings_buf.extend_from_slice(&encoded.to_le_bytes());
        }
        raw_entries.push((term, postings_off, df));
    }

    let elem_count = raw_entries.len() as u64;
    let index = IdentIndex::build(&raw_entries);
    let index_bytes = index.to_bytes();
    let index_len = index_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + index_bytes.len() + postings_buf.len());
    out.extend_from_slice(&index_len.to_le_bytes());
    out.extend_from_slice(&index_bytes);
    out.extend_from_slice(&postings_buf);
    (elem_count, out)
}

/// Zero-copy identifier lookup inside Section 5 (`IdentifierInverted`).
///
/// Reads ONLY the 2 prefix bucket offsets `prefix_offsets[bucket]` and
/// `prefix_offsets[bucket + 1]` directly from `CheckedSlice` (`offset 8 + 8 + bucket * 4`,
/// WITHOUT allocating the 65,537-entry `Vec<u32>`), binary-searches the bucket's
/// 20-byte `IdentEntry` records in place, and decodes `(local_doc_id, is_exact)` postings.
pub fn lookup_ident_hash_zero_copy(
    section: CheckedSlice<'_>,
    hash_u64: u64,
) -> Result<Vec<(u32, bool)>, SrkVerifyError> {
    let total = section.len();
    let index_len = section.read_u64_le(0)?;
    let index_end = 8u64
        .checked_add(index_len)
        .ok_or_else(|| codec_err(0, index_len, total))?;
    if index_len < IDENT_HEADER_LEN || index_end > total as u64 {
        return Err(codec_err(8, index_len, total));
    }

    let magic = section.read_array::<4>(8)?;
    if &magic != b"SIDX" {
        return Err(codec_err(8, 4, total));
    }
    let entry_count = section.read_u32_le(12)?;

    let bucket = hash_u64 >> 48;
    let b_off = 8u64 + 8u64 + bucket * 4;
    let start = u64::from(section.read_u32_le(b_off)?);
    let end = u64::from(section.read_u32_le(b_off + 4)?);
    if start > end || end > u64::from(entry_count) {
        return Err(codec_err(b_off, 8, total));
    }

    let entries_base = 8u64 + IDENT_HEADER_LEN;
    let mut lo = start;
    let mut hi = end;
    let mut found: Option<IdentEntry> = None;

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = entries_base + mid * IDENT_ENTRY_LEN;
        let h = section.read_u64_le(off)?;
        match h.cmp(&hash_u64) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                let postings_off = section.read_u64_le(off + 8)?;
                let df = section.read_u32_le(off + 16)?;
                found = Some(IdentEntry {
                    hash_u64: h,
                    postings_off,
                    df,
                });
                break;
            }
        }
    }

    let Some(entry) = found else {
        return Ok(Vec::new());
    };

    let p_start = index_end
        .checked_add(entry.postings_off)
        .ok_or_else(|| codec_err(index_end, entry.postings_off, total))?;
    let p_bytes = u64::from(entry.df)
        .checked_mul(4)
        .ok_or_else(|| codec_err(p_start, u64::MAX, total))?;
    let postings = section.subslice(p_start, p_bytes)?;

    let mut out = Vec::with_capacity(entry.df as usize);
    for i in 0..u64::from(entry.df) {
        let raw = postings.read_u32_le(i * 4)?;
        out.push((raw >> 1, (raw & 1) != 0));
    }
    Ok(out)
}

// ============================================================================
// Section 6 (`CompactMetadata`) Zero-Decompression Fixed Index + 64-Doc Frames
// ============================================================================

/// Input metadata record used when building Section 6.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocMetaInput {
    pub url: String,
    pub anchor: String,
    pub title: String,
    pub breadcrumb: String,
    pub doc_type: String,
    pub updated_epoch_days: u16,
    pub scope_tag: String,
}

/// Zero-decompression 16-byte fixed metadata header per document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedMeta {
    pub doc_key_hash: u64,
    pub updated_epoch_days: u16,
    pub scope_tag_id: u16,
    pub frame_id: u32,
    pub local_idx: u8,
}

/// Full decoded document metadata (decompressed only for Stage 3 Top-K winners).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedDocMeta {
    pub url: String,
    pub anchor: String,
    pub title: String,
    pub breadcrumb: String,
    pub doc_type: String,
    pub scope_tag: String,
    pub scope_tag_id: u16,
    pub updated_epoch_days: u16,
    pub doc_key_hash: u64,
}

/// Computes `xxh3_64` of the canonical URL stripped of any `#fragment`.
#[must_use]
pub fn canonicalize_url_key_hash(url: &str) -> u64 {
    let base = url.split('#').next().unwrap_or(url);
    xxh3_64(base.as_bytes())
}

fn split_url_prefix(url: &str) -> (&str, &str) {
    if let Some(scheme_idx) = url.find("://") {
        let rest_start = scheme_idx + 3;
        if let Some(slash_rel) = url[rest_start..].find('/') {
            let split = rest_start + slash_rel + 1;
            return (&url[..split], &url[split..]);
        }
        return (url, "");
    }
    ("", url)
}

fn write_len_u16_str(dst: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize);
    dst.extend_from_slice(&(len as u16).to_le_bytes());
    dst.extend_from_slice(&bytes[..len]);
}

fn read_len_u16_str(src: CheckedSlice<'_>, cursor: &mut u64) -> Result<String, SrkVerifyError> {
    let len = src.read_u16_le(*cursor)? as u64;
    *cursor += 2;
    let slice = src.subslice(*cursor, len)?;
    *cursor += len;
    String::from_utf8(slice.as_bytes().to_vec())
        .map_err(|_| codec_err(*cursor - len, len, src.len()))
}

/// Builds Section 6 (`CompactMetadata`) with scope/prefix dictionaries,
/// `N * 16 B` zero-decompression fixed index, and 64-doc seekable LZ77 frames.
#[must_use]
pub fn build_metadata_section(docs: &[DocMetaInput]) -> Vec<u8> {
    let mut scope_map: BTreeMap<String, u16> = BTreeMap::new();
    let mut scopes: Vec<String> = Vec::new();
    let mut prefix_map: BTreeMap<String, u16> = BTreeMap::new();
    let mut prefixes: Vec<String> = Vec::new();

    let mut scope_ids = Vec::with_capacity(docs.len());
    let mut prefix_parts: Vec<(u16, &str)> = Vec::with_capacity(docs.len());

    for doc in docs {
        let sid = if doc.scope_tag.is_empty() {
            0
        } else if let Some(&id) = scope_map.get(&doc.scope_tag) {
            id
        } else if scopes.len() < u16::MAX as usize {
            let id = (scopes.len() + 1) as u16;
            scopes.push(doc.scope_tag.clone());
            scope_map.insert(doc.scope_tag.clone(), id);
            id
        } else {
            0
        };
        scope_ids.push(sid);

        let (pfx, suffix) = split_url_prefix(&doc.url);
        let pid = if pfx.is_empty() {
            0
        } else if let Some(&id) = prefix_map.get(pfx) {
            id
        } else if prefixes.len() < u16::MAX as usize {
            let id = (prefixes.len() + 1) as u16;
            prefixes.push(pfx.to_string());
            prefix_map.insert(pfx.to_string(), id);
            id
        } else {
            0
        };
        prefix_parts.push((pid, if pid == 0 { doc.url.as_str() } else { suffix }));
    }

    let mut dict_buf = Vec::new();
    for s in &scopes {
        write_len_u16_str(&mut dict_buf, s);
    }
    for p in &prefixes {
        write_len_u16_str(&mut dict_buf, p);
    }

    let num_docs = docs.len() as u32;
    let frame_count = docs.len().div_ceil(FRAME_DOCS) as u32;
    let fixed_table_off = META_HEADER_LEN + dict_buf.len() as u64;
    let frame_table_off = fixed_table_off + (num_docs as u64) * META_FIXED_ENTRY_LEN;
    let frames_data_start = frame_table_off + (frame_count as u64) * FRAME_ENTRY_LEN;

    let mut fixed_buf = Vec::with_capacity(docs.len() * META_FIXED_ENTRY_LEN as usize);
    for (i, doc) in docs.iter().enumerate() {
        let doc_key_hash = canonicalize_url_key_hash(&doc.url);
        let frame_id = (i / FRAME_DOCS) as u32;
        let local_idx = (i % FRAME_DOCS) as u32;
        let packed = (frame_id << 8) | local_idx;

        fixed_buf.extend_from_slice(&doc_key_hash.to_le_bytes());
        fixed_buf.extend_from_slice(&doc.updated_epoch_days.to_le_bytes());
        fixed_buf.extend_from_slice(&scope_ids[i].to_le_bytes());
        fixed_buf.extend_from_slice(&packed.to_le_bytes());
    }

    let mut frame_table_buf =
        Vec::with_capacity((frame_count as usize) * (FRAME_ENTRY_LEN as usize));
    let mut frames_buf = Vec::new();

    for f in 0..frame_count as usize {
        let start = f * FRAME_DOCS;
        let end = (start + FRAME_DOCS).min(docs.len());
        let mut raw_frame = Vec::new();
        for i in start..end {
            let doc = &docs[i];
            let (pid, suffix) = prefix_parts[i];
            raw_frame.extend_from_slice(&pid.to_le_bytes());
            write_len_u16_str(&mut raw_frame, suffix);
            write_len_u16_str(&mut raw_frame, &doc.anchor);
            write_len_u16_str(&mut raw_frame, &doc.title);
            write_len_u16_str(&mut raw_frame, &doc.breadcrumb);
            write_len_u16_str(&mut raw_frame, &doc.doc_type);
        }
        let comp = compress_lz77_frame(&raw_frame);
        let off = frames_data_start + frames_buf.len() as u64;
        let comp_len = comp.len() as u32;
        let raw_len = raw_frame.len() as u32;

        frame_table_buf.extend_from_slice(&off.to_le_bytes());
        frame_table_buf.extend_from_slice(&comp_len.to_le_bytes());
        frame_table_buf.extend_from_slice(&raw_len.to_le_bytes());
        frames_buf.extend_from_slice(&comp);
    }

    let mut out = Vec::with_capacity(frames_data_start as usize + frames_buf.len());
    out.extend_from_slice(&META_MAGIC);
    out.extend_from_slice(&num_docs.to_le_bytes());
    out.extend_from_slice(&frame_count.to_le_bytes());
    out.extend_from_slice(&(scopes.len() as u16).to_le_bytes());
    out.extend_from_slice(&(prefixes.len() as u16).to_le_bytes());
    out.extend_from_slice(&fixed_table_off.to_le_bytes());
    out.extend_from_slice(&frame_table_off.to_le_bytes());
    out.extend_from_slice(&dict_buf);
    out.extend_from_slice(&fixed_buf);
    out.extend_from_slice(&frame_table_buf);
    out.extend_from_slice(&frames_buf);
    out
}

/// Zero-copy view over `.srk` Section 6 (`CompactMetadata`).
#[derive(Clone, Debug)]
pub struct MetaSectionView<'a> {
    slice: CheckedSlice<'a>,
    num_docs: u32,
    frame_count: u32,
    fixed_table_off: u64,
    frame_table_off: u64,
    scopes: Vec<String>,
    prefixes: Vec<String>,
}

impl<'a> MetaSectionView<'a> {
    /// Parses the Section 6 header and small scope/URL-prefix dictionaries.
    pub fn parse(slice: CheckedSlice<'a>) -> Result<Self, SrkVerifyError> {
        let total = slice.len();
        let magic = slice.read_array::<4>(0)?;
        if magic != META_MAGIC {
            return Err(codec_err(0, 4, total));
        }
        let num_docs = slice.read_u32_le(4)?;
        let frame_count = slice.read_u32_le(8)?;
        let scope_count = slice.read_u16_le(12)?;
        let prefix_count = slice.read_u16_le(14)?;
        let fixed_table_off = slice.read_u64_le(16)?;
        let frame_table_off = slice.read_u64_le(24)?;

        let mut cursor = META_HEADER_LEN;
        let mut scopes = Vec::with_capacity(usize::from(scope_count));
        for _ in 0..scope_count {
            scopes.push(read_len_u16_str(slice, &mut cursor)?);
        }
        let mut prefixes = Vec::with_capacity(usize::from(prefix_count));
        for _ in 0..prefix_count {
            prefixes.push(read_len_u16_str(slice, &mut cursor)?);
        }

        let fixed_len = u64::from(num_docs)
            .checked_mul(META_FIXED_ENTRY_LEN)
            .ok_or_else(|| codec_err(fixed_table_off, u64::MAX, total))?;
        let _ = slice.subslice(fixed_table_off, fixed_len)?;

        let ft_len = u64::from(frame_count)
            .checked_mul(FRAME_ENTRY_LEN)
            .ok_or_else(|| codec_err(frame_table_off, u64::MAX, total))?;
        let _ = slice.subslice(frame_table_off, ft_len)?;

        Ok(Self {
            slice,
            num_docs,
            frame_count,
            fixed_table_off,
            frame_table_off,
            scopes,
            prefixes,
        })
    }

    #[must_use]
    pub const fn num_docs(&self) -> u32 {
        self.num_docs
    }

    /// Resolves a scope tag string to its dictionary `scope_tag_id` (`1..=65535`).
    #[must_use]
    pub fn lookup_scope_tag_id(&self, tag: &str) -> Option<u16> {
        if tag.is_empty() {
            return Some(0);
        }
        self.scopes
            .iter()
            .position(|s| s == tag)
            .map(|idx| (idx + 1) as u16)
    }

    /// Returns the scope tag string for `scope_tag_id` (`0 -> ""`).
    pub fn read_scope_tag(&self, scope_tag_id: u16) -> Result<String, SrkVerifyError> {
        if scope_tag_id == 0 {
            return Ok(String::new());
        }
        let idx = usize::from(scope_tag_id - 1);
        self.scopes
            .get(idx)
            .cloned()
            .ok_or_else(|| codec_err(u64::from(scope_tag_id), 1, self.scopes.len()))
    }

    /// Reads the 16-byte fixed metadata header directly via `CheckedSlice` with
    /// **zero frame decompression**.
    pub fn read_fixed_meta(&self, doc_id: u32) -> Result<FixedMeta, SrkVerifyError> {
        if doc_id >= self.num_docs {
            return Err(SrkVerifyError::DocIdOutOfRange {
                local_doc_id: doc_id,
                num_docs: self.num_docs,
            });
        }
        let off = self.fixed_table_off + u64::from(doc_id) * META_FIXED_ENTRY_LEN;
        let doc_key_hash = self.slice.read_u64_le(off)?;
        let updated_epoch_days = self.slice.read_u16_le(off + 8)?;
        let scope_tag_id = self.slice.read_u16_le(off + 10)?;
        let packed = self.slice.read_u32_le(off + 12)?;
        Ok(FixedMeta {
            doc_key_hash,
            updated_epoch_days,
            scope_tag_id,
            frame_id: packed >> 8,
            local_idx: (packed & 0xFF) as u8,
        })
    }

    /// Decodes the containing 64-doc frame and returns full metadata for `doc_id`.
    /// Intended ONLY for final Stage 3 Top-K winners.
    pub fn decode_doc_meta(&self, doc_id: u32) -> Result<DecodedDocMeta, SrkVerifyError> {
        let fixed = self.read_fixed_meta(doc_id)?;
        if fixed.frame_id >= self.frame_count {
            return Err(codec_err(
                u64::from(fixed.frame_id),
                1,
                self.frame_count as usize,
            ));
        }

        let ft_off = self.frame_table_off + u64::from(fixed.frame_id) * FRAME_ENTRY_LEN;
        let frame_off = self.slice.read_u64_le(ft_off)?;
        let comp_len = self.slice.read_u32_le(ft_off + 8)?;
        let raw_len = self.slice.read_u32_le(ft_off + 12)?;

        let comp = self.slice.subslice(frame_off, u64::from(comp_len))?;
        let raw = decompress_lz77_frame(comp, raw_len as usize)?;
        let raw_cs = CheckedSlice::new(&raw);

        let mut cursor = 0u64;
        let target = usize::from(fixed.local_idx);
        for i in 0..=target {
            let prefix_id = raw_cs.read_u16_le(cursor)?;
            cursor += 2;
            let suffix = read_len_u16_str(raw_cs, &mut cursor)?;
            let anchor = read_len_u16_str(raw_cs, &mut cursor)?;
            let title = read_len_u16_str(raw_cs, &mut cursor)?;
            let breadcrumb = read_len_u16_str(raw_cs, &mut cursor)?;
            let doc_type = read_len_u16_str(raw_cs, &mut cursor)?;

            if i == target {
                let url = if prefix_id == 0 {
                    suffix
                } else {
                    let pfx = self
                        .prefixes
                        .get(usize::from(prefix_id - 1))
                        .ok_or_else(|| codec_err(u64::from(prefix_id), 1, self.prefixes.len()))?;
                    format!("{pfx}{suffix}")
                };
                let scope_tag = self.read_scope_tag(fixed.scope_tag_id)?;
                return Ok(DecodedDocMeta {
                    url,
                    anchor,
                    title,
                    breadcrumb,
                    doc_type,
                    scope_tag,
                    scope_tag_id: fixed.scope_tag_id,
                    updated_epoch_days: fixed.updated_epoch_days,
                    doc_key_hash: fixed.doc_key_hash,
                });
            }
        }

        Err(codec_err(cursor, 1, raw.len()))
    }
}

// ============================================================================
// Section 7 (`BodyChunks`) Seekable 64-Doc Frames
// ============================================================================

/// Builds Section 7 (`BodyChunks`) from per-document UTF-8 body strings.
#[must_use]
pub fn build_body_section(bodies: &[&str]) -> Vec<u8> {
    let num_docs = bodies.len() as u32;
    let frame_count = bodies.len().div_ceil(FRAME_DOCS) as u32;
    let frames_data_start = BODY_HEADER_LEN + (frame_count as u64) * FRAME_ENTRY_LEN;

    let mut frame_table = Vec::with_capacity((frame_count as usize) * (FRAME_ENTRY_LEN as usize));
    let mut frames_buf = Vec::new();

    for f in 0..frame_count as usize {
        let start = f * FRAME_DOCS;
        let end = (start + FRAME_DOCS).min(bodies.len());
        let mut raw_frame = Vec::new();
        for &body in &bodies[start..end] {
            let b = body.as_bytes();
            raw_frame.extend_from_slice(&(b.len() as u32).to_le_bytes());
            raw_frame.extend_from_slice(b);
        }
        let comp = compress_lz77_frame(&raw_frame);
        let off = frames_data_start + frames_buf.len() as u64;
        let comp_len = comp.len() as u32;
        let raw_len = raw_frame.len() as u32;

        frame_table.extend_from_slice(&off.to_le_bytes());
        frame_table.extend_from_slice(&comp_len.to_le_bytes());
        frame_table.extend_from_slice(&raw_len.to_le_bytes());
        frames_buf.extend_from_slice(&comp);
    }

    let mut out = Vec::with_capacity(frames_data_start as usize + frames_buf.len());
    out.extend_from_slice(&BODY_MAGIC);
    out.extend_from_slice(&num_docs.to_le_bytes());
    out.extend_from_slice(&frame_count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved
    out.extend_from_slice(&frame_table);
    out.extend_from_slice(&frames_buf);
    out
}

/// Decodes the UTF-8 body span for `doc_id` from Section 7 (`BodyChunks`),
/// decompressing only the single containing 64-doc frame.
pub fn decode_body_chunk(section: CheckedSlice<'_>, doc_id: u32) -> Result<String, SrkVerifyError> {
    let total = section.len();
    let magic = section.read_array::<4>(0)?;
    if magic != BODY_MAGIC {
        return Err(codec_err(0, 4, total));
    }
    let num_docs = section.read_u32_le(4)?;
    let frame_count = section.read_u32_le(8)?;
    if doc_id >= num_docs {
        return Err(SrkVerifyError::DocIdOutOfRange {
            local_doc_id: doc_id,
            num_docs,
        });
    }

    let frame_id = doc_id / (FRAME_DOCS as u32);
    let local_idx = (doc_id % (FRAME_DOCS as u32)) as usize;
    if frame_id >= frame_count {
        return Err(codec_err(u64::from(frame_id), 1, frame_count as usize));
    }

    let ft_off = BODY_HEADER_LEN + u64::from(frame_id) * FRAME_ENTRY_LEN;
    let frame_off = section.read_u64_le(ft_off)?;
    let comp_len = section.read_u32_le(ft_off + 8)?;
    let raw_len = section.read_u32_le(ft_off + 12)?;

    let comp = section.subslice(frame_off, u64::from(comp_len))?;
    let raw = decompress_lz77_frame(comp, raw_len as usize)?;
    let raw_cs = CheckedSlice::new(&raw);

    let mut cursor = 0u64;
    for i in 0..=local_idx {
        let len = raw_cs.read_u32_le(cursor)? as u64;
        cursor += 4;
        let span = raw_cs.subslice(cursor, len)?;
        cursor += len;
        if i == local_idx {
            return String::from_utf8(span.as_bytes().to_vec())
                .map_err(|_| codec_err(cursor - len, len, raw.len()));
        }
    }

    Err(codec_err(cursor, 1, raw.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bmw::bmw_search_top_k;

    #[test]
    fn feature_extraction_and_dense_normalization() {
        let terms = tokenize_sparse_terms("Rust async_runtime FooBarBaz the and fn async_runtime");
        assert!(!terms.is_empty());
        assert!(terms.len() <= MAX_DOC_SPARSE_TERMS);
        let q_terms = tokenize_sparse_query("FooBar async_runtime", |_| 120);
        assert!(q_terms.len() <= MAX_QUERY_SPARSE_TERMS);
        assert!(q_terms.iter().all(|&(_, w)| w == 120));

        let v = encode_text_dense_f32("Block-Max WAND sparse retrieval in Rust", 128);
        assert_eq!(v.len(), 128);
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");

        let packed = pack_binary1b_from_f32(&v);
        assert_eq!(packed.len(), 16);
        let qi8 = quantize_query_i8(&v);
        assert_eq!(qi8.len(), 128);
        assert!(qi8.iter().all(|&x| (-127..=127).contains(&x)));
    }

    #[test]
    fn lz77_roundtrip_compressible_and_incompressible() {
        let rep = b"seark zero-copy section frame ".repeat(20);
        let comp = compress_lz77_frame(&rep);
        assert!(comp.len() < rep.len());
        let decomp = decompress_lz77_frame(CheckedSlice::new(&comp), rep.len()).unwrap();
        assert_eq!(decomp, rep);

        let tiny = b"abc";
        let comp_tiny = compress_lz77_frame(tiny);
        let decomp_tiny = decompress_lz77_frame(CheckedSlice::new(&comp_tiny), tiny.len()).unwrap();
        assert_eq!(decomp_tiny, tiny);
    }

    #[test]
    fn sparse_section_roundtrip_and_bmw() {
        let docs = vec![
            tokenize_sparse_terms("rust memory safety borrow checker"),
            tokenize_sparse_terms("rust async tokio runtime performance"),
            tokenize_sparse_terms("python numpy matrix multiplication"),
        ];
        let bytes = build_sparse_section(&docs);
        let view = SparseSectionView::parse(CheckedSlice::new(&bytes)).unwrap();
        assert_eq!(view.total_docs(), 3);
        assert!(view.vocab_count() > 0);

        let q = tokenize_sparse_query("rust borrow checker", |h| view.idf_lookup(h));
        let lists = view.materialize_query_lists(&q).unwrap();
        let top = bmw_search_top_k(&lists, 3);
        assert!(!top.is_empty());
        assert_eq!(top[0].0, 0);
    }

    #[test]
    fn ident_section_zero_copy_lookup() {
        let docs = [
            "Using std::net::Ipv4Addr and EINVAL",
            "Handling E0597 lifetime error with net::Ipv4Addr",
            "No identifiers here at all",
        ];
        let (elem_count, bytes) = build_ident_section(&docs);
        assert!(elem_count >= 3);
        let cs = CheckedSlice::new(&bytes);

        let exact_h = xxh3_64(b"std::net::ipv4addr");
        let hits = lookup_ident_hash_zero_copy(cs, exact_h).unwrap();
        assert_eq!(hits, vec![(0, true)]);

        let suffix_h = xxh3_64(b"net::ipv4addr");
        let hits_suf = lookup_ident_hash_zero_copy(cs, suffix_h).unwrap();
        assert_eq!(hits_suf, vec![(0, false), (1, true)]);

        let miss = lookup_ident_hash_zero_copy(cs, xxh3_64(b"nonexistent::sym")).unwrap();
        assert!(miss.is_empty());
    }

    #[test]
    fn meta_and_body_sections_seekable_frames() {
        let mut metas = Vec::new();
        let mut bodies_owned = Vec::new();
        for i in 0..70 {
            metas.push(DocMetaInput {
                url: format!("https://docs.example.com/page/{i}#sec"),
                anchor: "sec".to_string(),
                title: format!("Title {i}"),
                breadcrumb: "Docs > Core".to_string(),
                doc_type: "api".to_string(),
                updated_epoch_days: 20_000 + (i as u16),
                scope_tag: if i % 2 == 0 { "rust" } else { "wasm" }.to_string(),
            });
            bodies_owned.push(format!(
                "Body content for document {i} with repeated text repeated text."
            ));
        }
        let body_refs: Vec<&str> = bodies_owned.iter().map(String::as_str).collect();

        let meta_bytes = build_metadata_section(&metas);
        let body_bytes = build_body_section(&body_refs);

        let meta_view = MetaSectionView::parse(CheckedSlice::new(&meta_bytes)).unwrap();
        assert_eq!(meta_view.num_docs(), 70);

        let fixed0 = meta_view.read_fixed_meta(0).unwrap();
        let fixed69 = meta_view.read_fixed_meta(69).unwrap();
        assert_eq!(fixed0.frame_id, 0);
        assert_eq!(fixed0.local_idx, 0);
        assert_eq!(fixed69.frame_id, 1);
        assert_eq!(fixed69.local_idx, 5);
        assert_eq!(
            fixed0.doc_key_hash,
            canonicalize_url_key_hash("https://docs.example.com/page/0")
        );

        let decoded69 = meta_view.decode_doc_meta(69).unwrap();
        assert_eq!(decoded69.url, "https://docs.example.com/page/69#sec");
        assert_eq!(decoded69.title, "Title 69");
        assert_eq!(decoded69.scope_tag, "wasm");

        let body69 = decode_body_chunk(CheckedSlice::new(&body_bytes), 69).unwrap();
        assert_eq!(body69, bodies_owned[69]);
    }
}
