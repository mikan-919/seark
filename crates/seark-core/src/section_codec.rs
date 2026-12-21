// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-copy, bounds-checked section codecs for `.srk` v1 Sections 4, 5, 6, and 7,
//! deterministic offline sparse/dense feature extraction, and a self-contained
//! pure-Rust LZ77 frame codec (`std`-only, zero unsafe).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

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
pub const MAX_DOC_SPARSE_TERMS: usize = 96;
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

/// Structured document fields for corpus-calibrated Impact-Quantized BM25F + BM25+ indexing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DocSparseFields<'a> {
    pub title: &'a str,
    pub anchor: &'a str,
    pub breadcrumb: &'a str,
    pub body: &'a str,
}

#[inline]
fn collapse_double_consonant(s: &[u8]) -> &[u8] {
    let len = s.len();
    if len >= 4 && s[len - 1] == s[len - 2] {
        match s[len - 1] {
            b'b' | b'd' | b'g' | b'm' | b'n' | b'p' | b'r' | b't' => &s[..len - 1],
            _ => s,
        }
    } else {
        s
    }
}

/// Deterministic, zero-dependency English light inflection & CS derivational stemmer
/// for pure ASCII lowercase tokens (`len >= 4`).
/// Returns `Some(stem)` only when `stem != lower` and `stem.len() >= 3`.
#[must_use]
pub fn ascii_light_stem(lower: &str) -> Option<String> {
    let bytes = lower.as_bytes();
    let n = bytes.len();
    if n < 4 || !bytes.iter().all(u8::is_ascii_lowercase) {
        return None;
    }

    if n >= 8 && (lower.ends_with("ability") || lower.ends_with("ibility")) {
        let s = &lower[..n - 7];
        if s.len() >= 4 && !is_stopword(s) {
            return Some(s.to_owned());
        }
    }

    if n >= 7 && (lower.ends_with("able") || lower.ends_with("ible")) {
        let s = &lower[..n - 4];
        if s.len() >= 4 && !is_stopword(s) {
            return Some(s.to_owned());
        }
    }

    if n >= 6 && lower.ends_with("bly") {
        let mut s = String::with_capacity(n - 1);
        s.push_str(&lower[..n - 2]);
        s.push('e');
        if s.len() >= 4 && !is_stopword(&s) {
            return Some(s);
        }
    }

    if n >= 7 && lower.ends_with("ional") {
        let s = &lower[..n - 2];
        if s.len() >= 4 && !is_stopword(s) {
            return Some(s.to_owned());
        }
    }

    if n >= 6 && lower.ends_with("ing") {
        let base = collapse_double_consonant(&bytes[..n - 3]);
        if base.len() >= 3 {
            let s = String::from_utf8_lossy(base).into_owned();
            if !is_stopword(&s) {
                return Some(s);
            }
        }
    }

    if n >= 5 && lower.ends_with("ied") {
        let mut s = String::with_capacity(n - 2);
        s.push_str(&lower[..n - 3]);
        s.push('y');
        if s.len() >= 3 && !is_stopword(&s) {
            return Some(s);
        }
    }

    if n >= 5
        && lower.ends_with("ed")
        && !lower.ends_with("eed")
        && !lower.ends_with("ored")
        && !lower.ends_with("ered")
    {
        let base = collapse_double_consonant(&bytes[..n - 2]);
        if base.len() >= 3 {
            let s = String::from_utf8_lossy(base).into_owned();
            if !is_stopword(&s) {
                return Some(s);
            }
        }
    }

    if n >= 5 && lower.ends_with("ies") {
        let mut s = String::with_capacity(n - 2);
        s.push_str(&lower[..n - 3]);
        s.push('y');
        if s.len() >= 3 && !is_stopword(&s) {
            return Some(s);
        }
    }

    if n >= 5
        && (lower.ends_with("sses")
            || lower.ends_with("xes")
            || lower.ends_with("ches")
            || lower.ends_with("shes")
            || lower.ends_with("zes"))
    {
        let s = &lower[..n - 2];
        if s.len() >= 3 && !is_stopword(s) {
            return Some(s.to_owned());
        }
    }

    if lower.ends_with('s')
        && !lower.ends_with("ss")
        && !lower.ends_with("us")
        && !lower.ends_with("is")
        && !lower.ends_with("as")
        && !lower.ends_with("os")
    {
        let s = &lower[..n - 1];
        if s.len() >= 3 && !is_stopword(s) {
            return Some(s.to_owned());
        }
    }

    None
}

/// Fixed-point BM25F + BM25+ saturation & `u8` (`1..=255`) impact quantizer kernel (Kani P11).
///
/// Maps Q24.8 field-weighted length-normalized term frequency `tf_q8` (`256 == 1.0`, $k_1 = 1.2 \approx 307 / 256$)
/// and Q8.8 token-kind prior `prior_q8` (`0..=256`, $\delta = 0.5$) onto `1..=255`:
/// `clamp_{1..=255}((208 * tf_q8) / (307 + tf_q8) + ((47 * prior_q8 + 128) >> 8))`.
#[inline]
#[must_use]
pub const fn quantize_bm25f_impact_q8_kernel(tf_q8: u32, prior_q8: u16) -> u8 {
    if tf_q8 == 0 {
        return 0;
    }
    let p = if prior_q8 > 256 {
        256u32
    } else {
        prior_q8 as u32
    };
    let sat = (208u64 * (tf_q8 as u64)) / (307u64 + (tf_q8 as u64));
    let lower_bound = ((47u32 * p) + 128u32) >> 8;
    let total = sat + (lower_bound as u64);
    if total == 0 {
        1
    } else if total > 255 {
        255
    } else {
        total as u8
    }
}

/// Splits multilingual + code text into normalized lexical tokens, auxiliary English inflection stems,
/// AND cross-script `ph:<skeleton>` consonant-skeleton features.
///
/// `weight_units`:
/// - `4`: primary Katakana phonetic skeleton `ph:<skeleton>`
/// - `3`: primary exact lexical word / compound / CJK token
/// - `2`: auxiliary English inflection stem or Hiragana content word or CJK bigram
/// - `1`: secondary ASCII `ph:<skeleton>`
fn extract_sparse_token_events(
    text: &str,
    include_ascii_phonetic: bool,
    include_light_stems: bool,
) -> Vec<(String, u32)> {
    let mut events: Vec<(String, u32)> = Vec::new();

    // Emit cross-script `snake_case` 2-word phonetic compounds (`binary_search` -> `ph:bnrs`,
    // `filter_map` -> `ph:frtmp`) so space-free Japanese Katakana compounds hit Section 4 directly.
    if include_ascii_phonetic && text.as_bytes().contains(&b'_') {
        for tok in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if tok.contains('_') {
                let subs: Vec<&str> = tok.split('_').filter(|s| s.len() >= 2).collect();
                for win in subs.windows(2) {
                    let joined = format!("{}{}", win[0], win[1]);
                    for skel in ascii_consonant_skeletons(&joined) {
                        events.push((phonetic_term_key(&skel), 1));
                    }
                }
            }
        }
    }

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
                        events.push((whole_lower, 3));
                    }
                    if include_ascii_phonetic {
                        for skel in ascii_consonant_skeletons(&word) {
                            events.push((phonetic_term_key(&skel), 1));
                        }
                    }
                }
                for lower in subparts {
                    if lower.len() >= 2 && !is_stopword(&lower) {
                        if include_light_stems && let Some(stem) = ascii_light_stem(&lower) {
                            events.push((stem, 2));
                        }
                        if include_ascii_phonetic {
                            for skel in ascii_consonant_skeletons(&lower) {
                                events.push((phonetic_term_key(&skel), 1));
                            }
                        }
                        events.push((lower, 3));
                    }
                }
            }
            CharScript::Katakana => {
                if word.chars().count() >= 2 {
                    events.push((word.clone(), 3));
                }
                if let Some(skel) = katakana_consonant_skeleton(&word) {
                    events.push((phonetic_term_key(&skel), 4));
                }
            }
            CharScript::Hiragana => {
                if !is_japanese_hiragana_stopword(&word) {
                    events.push((word, 2));
                }
            }
            CharScript::CjkKanji => {
                let chars: Vec<char> = word.chars().collect();
                if !chars.is_empty() {
                    events.push((word.clone(), 3));
                    if chars.len() >= 3 {
                        for win in chars.windows(2) {
                            let bg: String = win.iter().collect();
                            events.push((bg, 2));
                        }
                    }
                }
            }
            CharScript::OtherAlnum => {
                let lower = word.to_lowercase();
                if lower.chars().count() >= 2 {
                    events.push((lower, 3));
                }
            }
            CharScript::Separator => {}
        }
    }

    events
}

#[inline]
fn event_unit_tf_and_prior(weight_units: u32) -> (f64, u16, bool) {
    match weight_units {
        // Primary Katakana phonetic skeleton
        4 => (1.15, 256, true),
        // Primary exact lexical word / compound / CJK token
        3 => (1.00, 256, true),
        // Auxiliary stem / Hiragana / CJK bigram
        2 => (0.38, 96, false),
        // Secondary ASCII phonetic skeleton
        _ => (0.35, 90, false),
    }
}

/// Corpus-calibrated Impact-Quantized **BM25F + BM25+** sparse feature extractor.
///
/// Computes exact per-field average lengths (`avgdl_title`, `avgdl_anchor`, `avgdl_breadcrumb`,
/// `avgdl_body`) across `docs`, applies Robertson BM25F per-field length normalization
/// (`title`: $w=2.2, b=0.25$; `anchor`: $w=1.8, b=0.15$; `breadcrumb`: $w=1.3, b=0.15$;
/// `body`: $w=1.0, b=0.55$), and quantizes the BM25+ saturation curve ($k_1 = 1.2, \delta = 0.5$)
/// into `u8` (`1..=255`) impacts via [`quantize_bm25f_impact_q8_kernel`].
#[must_use]
pub fn tokenize_bm25f_corpus(docs: &[DocSparseFields<'_>]) -> Vec<Vec<(u64, u8)>> {
    if docs.is_empty() {
        return Vec::new();
    }

    const FIELD_WEIGHTS: [f64; 4] = [2.2, 1.8, 1.3, 1.0];
    const FIELD_SLOPES_B: [f64; 4] = [0.25, 0.15, 0.15, 0.55];

    type FieldEvents = (Vec<(u64, f64, u16)>, u32);
    let extract_doc = |d: &DocSparseFields<'_>| -> [FieldEvents; 4] {
        let fields = [d.title, d.anchor, d.breadcrumb, d.body];
        fields.map(|text| {
            if text.is_empty() {
                return (Vec::new(), 0);
            }
            let raw = extract_sparse_token_events(text, true, true);
            let mut primary_len = 0u32;
            let mut events = Vec::with_capacity(raw.len());
            for (tok, wu) in raw {
                let (tf_unit, prior_q8, is_primary) = event_unit_tf_and_prior(wu);
                if is_primary {
                    primary_len = primary_len.saturating_add(1);
                }
                events.push((xxh3_64(tok.as_bytes()), tf_unit, prior_q8));
            }
            (events, primary_len)
        })
    };

    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16);

    let extracted: Vec<[FieldEvents; 4]> = if docs.len() >= 512 && n_threads > 1 {
        let chunk_size = docs.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            let handles: Vec<_> = docs
                .chunks(chunk_size)
                .map(|slice| s.spawn(move || slice.iter().map(extract_doc).collect::<Vec<_>>()))
                .collect();
            let mut all = Vec::with_capacity(docs.len());
            for h in handles {
                if let Ok(part) = h.join() {
                    all.extend(part);
                }
            }
            all
        })
    } else {
        docs.iter().map(extract_doc).collect()
    };

    let mut sum_lens = [0u64; 4];
    let mut non_empty_counts = [0u64; 4];
    for doc_fields in &extracted {
        for f in 0..4 {
            let len = u64::from(doc_fields[f].1);
            if len > 0 {
                sum_lens[f] += len;
                non_empty_counts[f] += 1;
            }
        }
    }
    let avg_lens: [f64; 4] = [0, 1, 2, 3].map(|f| {
        if non_empty_counts[f] == 0 {
            1.0
        } else {
            (sum_lens[f] as f64 / non_empty_counts[f] as f64).max(1.0)
        }
    });

    let score_doc = |doc_fields: &[FieldEvents; 4]| -> Vec<(u64, u8)> {
        let mut accum: HashMap<u64, (f64, u16)> = HashMap::new();
        for f in 0..4 {
            let (ref evs, flen) = doc_fields[f];
            if evs.is_empty() {
                continue;
            }
            let b = FIELD_SLOPES_B[f];
            let norm = (1.0 - b + b * (f64::from(flen.max(1)) / avg_lens[f])).max(0.25);
            let field_scale = FIELD_WEIGHTS[f] / norm;
            for &(h, tf_unit, prior_q8) in evs {
                let entry = accum.entry(h).or_insert((0.0, 0));
                entry.0 += tf_unit * field_scale;
                entry.1 = entry.1.max(prior_q8);
            }
        }
        if accum.is_empty() {
            return Vec::new();
        }
        let mut weighted: Vec<(u64, u8)> = accum
            .into_iter()
            .filter_map(|(h, (tf_norm, max_prior))| {
                let tf_q8 = (tf_norm * 256.0).round().clamp(1.0, f64::from(u32::MAX)) as u32;
                let w = quantize_bm25f_impact_q8_kernel(tf_q8, max_prior);
                (w > 0).then_some((h, w))
            })
            .collect();
        weighted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        weighted.truncate(MAX_DOC_SPARSE_TERMS);
        weighted.sort_unstable_by_key(|&(h, _)| h);
        weighted
    };

    if extracted.len() >= 1024 && n_threads > 1 {
        let chunk_size = extracted.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            let handles: Vec<_> = extracted
                .chunks(chunk_size)
                .map(|slice| s.spawn(move || slice.iter().map(score_doc).collect::<Vec<_>>()))
                .collect();
            let mut out = Vec::with_capacity(extracted.len());
            for h in handles {
                if let Ok(part) = h.join() {
                    out.extend(part);
                }
            }
            out
        })
    } else {
        extracted.iter().map(score_doc).collect()
    }
}

/// Single-document sparse tokenizer using BM25+ saturation (`k1 = 1.2, b = 0.65, avgdl = 40.0`)
/// and `u8` (`1..=255`) impact quantization, capped at the top [`MAX_DOC_SPARSE_TERMS`] terms.
#[must_use]
pub fn tokenize_sparse_terms(text: &str) -> Vec<(u64, u8)> {
    let events = extract_sparse_token_events(text, true, true);
    if events.is_empty() {
        return Vec::new();
    }

    let mut primary_len = 0u32;
    let mut counts: HashMap<u64, (f64, u16)> = HashMap::new();
    for (tok, weight_units) in events {
        let (tf_unit, prior_q8, is_primary) = event_unit_tf_and_prior(weight_units);
        if is_primary {
            primary_len = primary_len.saturating_add(1);
        }
        let h = xxh3_64(tok.as_bytes());
        let entry = counts.entry(h).or_insert((0.0, 0));
        entry.0 += tf_unit;
        entry.1 = entry.1.max(prior_q8);
    }

    let norm = (1.0 - 0.65 + 0.65 * (f64::from(primary_len.max(1)) / 40.0)).max(0.35);
    let mut weighted: Vec<(u64, u8)> = counts
        .into_iter()
        .filter_map(|(h, (tf_sum, max_prior))| {
            let tf_q8 = ((tf_sum / norm) * 256.0)
                .round()
                .clamp(1.0, f64::from(u32::MAX)) as u32;
            let w = quantize_bm25f_impact_q8_kernel(tf_q8, max_prior);
            (w > 0).then_some((h, w))
        })
        .collect();

    weighted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    weighted.truncate(MAX_DOC_SPARSE_TERMS);
    weighted.sort_unstable_by_key(|&(h, _)| h);
    weighted
}

/// Query-side sparse tokenizer: up to 32 unique tokens with IDF weight `u16`.
/// Emits exact lexical tokens first, then auxiliary English inflection stems (when room remains),
/// and `ph:<skeleton>` keys automatically for Katakana loanwords (without diluting pure-English
/// queries with redundant phonetic tokens).
pub fn tokenize_sparse_query(query: &str, idf_lookup: impl Fn(u64) -> u16) -> Vec<(u64, u16)> {
    let events = extract_sparse_token_events(query, false, true);
    if events.is_empty() {
        return Vec::new();
    }

    let mut seen: BTreeMap<u64, u16> = BTreeMap::new();
    for (tok, wu) in &events {
        if *wu < 3 {
            continue;
        }
        let h = xxh3_64(tok.as_bytes());
        if let std::collections::btree_map::Entry::Vacant(e) = seen.entry(h) {
            e.insert(idf_lookup(h));
            if seen.len() >= MAX_QUERY_SPARSE_TERMS {
                return seen.into_iter().collect();
            }
        }
    }
    for (tok, wu) in &events {
        if *wu >= 3 {
            continue;
        }
        let h = xxh3_64(tok.as_bytes());
        if let std::collections::btree_map::Entry::Vacant(e) = seen.entry(h) {
            e.insert(idf_lookup(h));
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
    for (tok, weight_units) in extract_sparse_token_events(text, true, false) {
        let w = if tok.starts_with("ph:") {
            if weight_units >= 4 { 2.2 } else { 0.25 }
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
                    if dist >= match_len {
                        let start = out.len() - dist;
                        out.extend_from_within(start..start + match_len);
                    } else {
                        for _ in 0..match_len {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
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

/// Streaming prefix-only LZ77 frame reader that avoids decompressing past the target
/// `local_idx` inside a 64-doc metadata/body frame and avoids allocating skipped strings.
enum Lz77PrefixDecoder<'a> {
    Raw(CheckedSlice<'a>),
    Compressed {
        comp: CheckedSlice<'a>,
        expected_raw_len: usize,
        comp_cursor: u64,
        comp_end: u64,
        out: Vec<u8>,
    },
}

impl<'a> Lz77PrefixDecoder<'a> {
    fn new(
        comp: CheckedSlice<'a>,
        expected_raw_len: usize,
        est_prefix_bytes: usize,
    ) -> Result<Self, SrkVerifyError> {
        let total = comp.len();
        if total == 0 {
            return Err(codec_err(0, 1, total));
        }
        match comp.read_u8(0)? {
            LZ_TAG_RAW => {
                let payload = comp.subslice(1, expected_raw_len as u64)?;
                Ok(Self::Raw(payload))
            }
            LZ_TAG_COMPRESSED => Ok(Self::Compressed {
                comp,
                expected_raw_len,
                comp_cursor: 1,
                comp_end: total as u64,
                out: Vec::with_capacity(est_prefix_bytes.clamp(64, expected_raw_len.max(64))),
            }),
            _ => Err(codec_err(0, 1, total)),
        }
    }

    #[inline]
    fn ensure_len(&mut self, needed_end: usize) -> Result<(), SrkVerifyError> {
        match self {
            Self::Raw(payload) => {
                if needed_end > payload.len() {
                    return Err(codec_err(
                        payload.len() as u64,
                        (needed_end - payload.len()) as u64,
                        payload.len(),
                    ));
                }
                Ok(())
            }
            Self::Compressed {
                comp,
                expected_raw_len,
                comp_cursor,
                comp_end,
                out,
            } => {
                let total = comp.len();
                if needed_end > *expected_raw_len {
                    return Err(codec_err(
                        *comp_cursor,
                        (needed_end - *expected_raw_len) as u64,
                        total,
                    ));
                }
                while out.len() < needed_end && *comp_cursor < *comp_end {
                    let ctrl = comp.read_u8(*comp_cursor)?;
                    *comp_cursor += 1;
                    if ctrl < 128 {
                        let lit_len = (ctrl as usize) + 1;
                        if out.len().saturating_add(lit_len) > *expected_raw_len {
                            return Err(codec_err(*comp_cursor, lit_len as u64, total));
                        }
                        let lit = comp.subslice(*comp_cursor, lit_len as u64)?;
                        out.extend_from_slice(lit.as_bytes());
                        *comp_cursor += lit_len as u64;
                    } else {
                        let match_len = ((ctrl - 128) as usize) + 3;
                        let dist = comp.read_u16_le(*comp_cursor)? as usize;
                        *comp_cursor += 2;
                        if dist == 0
                            || dist > out.len()
                            || out.len().saturating_add(match_len) > *expected_raw_len
                        {
                            return Err(codec_err(*comp_cursor, match_len as u64, total));
                        }
                        if dist >= match_len {
                            let start = out.len() - dist;
                            out.extend_from_within(start..start + match_len);
                        } else {
                            for _ in 0..match_len {
                                let b = out[out.len() - dist];
                                out.push(b);
                            }
                        }
                    }
                }
                if out.len() < needed_end {
                    return Err(codec_err(
                        *comp_cursor,
                        (needed_end - out.len()) as u64,
                        total,
                    ));
                }
                Ok(())
            }
        }
    }

    #[inline]
    fn read_u16_le(&mut self, offset: usize) -> Result<u16, SrkVerifyError> {
        let end = offset
            .checked_add(2)
            .ok_or_else(|| codec_err(offset as u64, 2, 0))?;
        self.ensure_len(end)?;
        match self {
            Self::Raw(cs) => Ok(cs.read_u16_le(offset as u64)?),
            Self::Compressed { out, .. } => Ok(u16::from_le_bytes([out[offset], out[offset + 1]])),
        }
    }

    #[inline]
    fn read_u32_le(&mut self, offset: usize) -> Result<u32, SrkVerifyError> {
        let end = offset
            .checked_add(4)
            .ok_or_else(|| codec_err(offset as u64, 4, 0))?;
        self.ensure_len(end)?;
        match self {
            Self::Raw(cs) => Ok(cs.read_u32_le(offset as u64)?),
            Self::Compressed { out, .. } => Ok(u32::from_le_bytes([
                out[offset],
                out[offset + 1],
                out[offset + 2],
                out[offset + 3],
            ])),
        }
    }

    #[inline]
    fn read_str(&mut self, offset: usize, len: usize) -> Result<String, SrkVerifyError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| codec_err(offset as u64, len as u64, 0))?;
        self.ensure_len(end)?;
        let bytes = match self {
            Self::Raw(cs) => cs.subslice(offset as u64, len as u64)?.as_bytes(),
            Self::Compressed { out, .. } => &out[offset..end],
        };
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| codec_err(offset as u64, len as u64, end))
    }

    #[inline]
    fn skip_len_u16(&mut self, cursor: &mut usize) -> Result<(), SrkVerifyError> {
        let len = usize::from(self.read_u16_le(*cursor)?);
        *cursor += 2;
        let end = cursor
            .checked_add(len)
            .ok_or_else(|| codec_err(*cursor as u64, len as u64, 0))?;
        self.ensure_len(end)?;
        *cursor = end;
        Ok(())
    }

    #[inline]
    fn read_len_u16_str(&mut self, cursor: &mut usize) -> Result<String, SrkVerifyError> {
        let len = usize::from(self.read_u16_le(*cursor)?);
        *cursor += 2;
        let s = self.read_str(*cursor, len)?;
        *cursor += len;
        Ok(s)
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

/// Non-negative Robertson–Sparck Jones BM25 IDF weight (`u16`, `1..=65535`) computed from `(total_docs, df)`:
/// `round(256.0 * ln(1 + (max(0, N - df) + 0.5) / (df + 0.5)))`.
#[inline]
#[must_use]
pub fn compute_idf_weight_u16(total_docs: u32, df: u32) -> u16 {
    if total_docs == 0 || df == 0 {
        return 0;
    }
    let n = f64::from(total_docs);
    let d = f64::from(df.min(total_docs));
    let idf = (1.0 + (n - d + 0.5) / (d + 0.5)).ln();
    (idf * 256.0).round().clamp(1.0, f64::from(u16::MAX)) as u16
}

/// Overflow-free Section 4 block extent validator kernel (Kani P11).
///
/// Given `block_off`, `count` (`0..=255`), and `section_len`, returns
/// `Some((docs_off, weights_off, next_block_off))` iff the 8-byte block header,
/// `count * 4` little-endian `doc_id` bytes, and `count` `u8` impact bytes all lie
/// strictly within `0..=section_len`.
#[inline]
#[must_use]
pub const fn validate_sparse_block_extent_kernel(
    block_off: u64,
    count: u8,
    section_len: usize,
) -> Option<(u64, u64, u64)> {
    let n = count as u64;
    let docs_bytes = n << 2;
    let Some(docs_off) = block_off.checked_add(SPARSE_BLOCK_HEADER_LEN) else {
        return None;
    };
    let Some(weights_off) = docs_off.checked_add(docs_bytes) else {
        return None;
    };
    let Some(next_block_off) = weights_off.checked_add(n) else {
        return None;
    };
    if next_block_off <= (section_len as u64) {
        Some((docs_off, weights_off, next_block_off))
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ZeroCopyWorstEntry {
    score: u64,
    doc_id: u32,
}

impl Ord for ZeroCopyWorstEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        Reverse(self.score)
            .cmp(&Reverse(other.score))
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for ZeroCopyWorstEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn push_zero_copy_top_k(
    heap: &mut BinaryHeap<ZeroCopyWorstEntry>,
    top_k: usize,
    doc_id: u32,
    score: u64,
) {
    let cand = ZeroCopyWorstEntry { score, doc_id };
    if heap.len() < top_k {
        heap.push(cand);
    } else if let Some(&worst) = heap.peek()
        && (score > worst.score || (score == worst.score && doc_id < worst.doc_id))
    {
        let _ = heap.pop();
        heap.push(cand);
    }
}

#[derive(Clone, Copy)]
struct ZeroCopySparseCursor<'a> {
    slice: CheckedSlice<'a>,
    query_weight: u64,
    global_ub: u64,
    remaining_blocks: u16,
    next_block_off: u64,
    cur_block_max_doc: u32,
    cur_block_max_w: u8,
    cur_block_count: u8,
    cur_pos: u8,
    cur_docs_off: u64,
    cur_weights_off: u64,
    cur_doc_id: u32,
    exhausted: bool,
}

impl<'a> ZeroCopySparseCursor<'a> {
    fn new(
        slice: CheckedSlice<'a>,
        query_weight: u16,
        global_max_w: u8,
        postings_off: u64,
        block_count: u16,
    ) -> Result<Option<Self>, SrkVerifyError> {
        if query_weight == 0 || block_count == 0 {
            return Ok(None);
        }
        let qw = u64::from(query_weight);
        let mut cursor = Self {
            slice,
            query_weight: qw,
            global_ub: qw * u64::from(global_max_w),
            remaining_blocks: block_count,
            next_block_off: postings_off,
            cur_block_max_doc: 0,
            cur_block_max_w: 0,
            cur_block_count: 0,
            cur_pos: 0,
            cur_docs_off: 0,
            cur_weights_off: 0,
            cur_doc_id: 0,
            exhausted: false,
        };
        if cursor.load_next_nonempty_block()? {
            Ok(Some(cursor))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn current_weight(&self) -> Result<u8, SrkVerifyError> {
        Ok(self
            .slice
            .read_u8(self.cur_weights_off + u64::from(self.cur_pos))?)
    }

    fn load_next_nonempty_block(&mut self) -> Result<bool, SrkVerifyError> {
        while self.remaining_blocks > 0 {
            let b_off = self.next_block_off;
            let max_doc_id = self.slice.read_u32_le(b_off)?;
            let max_w = self.slice.read_u8(b_off + 4)?;
            let count = self.slice.read_u8(b_off + 5)?;
            let (docs_off, weights_off, after_off) =
                validate_sparse_block_extent_kernel(b_off, count, self.slice.len())
                    .ok_or_else(|| codec_err(b_off, 8 + 5 * u64::from(count), self.slice.len()))?;
            self.remaining_blocks -= 1;
            self.next_block_off = after_off;
            if count == 0 {
                continue;
            }
            self.cur_block_max_doc = max_doc_id;
            self.cur_block_max_w = max_w;
            self.cur_block_count = count;
            self.cur_pos = 0;
            self.cur_docs_off = docs_off;
            self.cur_weights_off = weights_off;
            self.cur_doc_id = self.slice.read_u32_le(docs_off)?;
            return Ok(true);
        }
        self.exhausted = true;
        Ok(false)
    }

    fn skip_blocks_until(&mut self, target: u32) -> Result<bool, SrkVerifyError> {
        while self.remaining_blocks > 0 {
            let b_off = self.next_block_off;
            let max_doc_id = self.slice.read_u32_le(b_off)?;
            let max_w = self.slice.read_u8(b_off + 4)?;
            let count = self.slice.read_u8(b_off + 5)?;
            let (docs_off, weights_off, after_off) =
                validate_sparse_block_extent_kernel(b_off, count, self.slice.len())
                    .ok_or_else(|| codec_err(b_off, 8 + 5 * u64::from(count), self.slice.len()))?;
            self.remaining_blocks -= 1;
            self.next_block_off = after_off;
            if count == 0 || max_doc_id < target {
                continue;
            }
            self.cur_block_max_doc = max_doc_id;
            self.cur_block_max_w = max_w;
            self.cur_block_count = count;
            self.cur_pos = 0;
            self.cur_docs_off = docs_off;
            self.cur_weights_off = weights_off;
            self.cur_doc_id = self.slice.read_u32_le(docs_off)?;
            return Ok(true);
        }
        self.exhausted = true;
        Ok(false)
    }

    #[inline]
    fn advance_one(&mut self) -> Result<(), SrkVerifyError> {
        let next_pos = self.cur_pos.saturating_add(1);
        if next_pos < self.cur_block_count {
            self.cur_pos = next_pos;
            self.cur_doc_id = self
                .slice
                .read_u32_le(self.cur_docs_off + u64::from(next_pos) * 4)?;
        } else {
            let _ = self.load_next_nonempty_block()?;
        }
        Ok(())
    }

    fn advance_to(&mut self, target: u32) -> Result<(), SrkVerifyError> {
        if self.exhausted || self.cur_doc_id >= target {
            return Ok(());
        }
        if self.cur_block_max_doc < target && !self.skip_blocks_until(target)? {
            return Ok(());
        }
        if self.cur_doc_id >= target {
            return Ok(());
        }
        let mut lo = u64::from(self.cur_pos) + 1;
        let mut hi = u64::from(self.cur_block_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let d = self.slice.read_u32_le(self.cur_docs_off + mid * 4)?;
            if d < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < u64::from(self.cur_block_count) {
            self.cur_pos = lo as u8;
            self.cur_doc_id = self.slice.read_u32_le(self.cur_docs_off + lo * 4)?;
        } else {
            let _ = self.skip_blocks_until(target)?;
        }
        Ok(())
    }

    #[inline]
    fn peek_block_covering(&self, pivot_doc: u32) -> Result<Option<(u32, u8)>, SrkVerifyError> {
        if self.cur_block_max_doc >= pivot_doc {
            return Ok(Some((self.cur_block_max_doc, self.cur_block_max_w)));
        }
        let mut rem = self.remaining_blocks;
        let mut off = self.next_block_off;
        while rem > 0 {
            let b_max_doc = self.slice.read_u32_le(off)?;
            let b_max_w = self.slice.read_u8(off + 4)?;
            let b_cnt = self.slice.read_u8(off + 5)?;
            let (_, _, after_off) =
                validate_sparse_block_extent_kernel(off, b_cnt, self.slice.len())
                    .ok_or_else(|| codec_err(off, 8 + 5 * u64::from(b_cnt), self.slice.len()))?;
            off = after_off;
            rem -= 1;
            if b_cnt > 0 && b_max_doc >= pivot_doc {
                return Ok(Some((b_max_doc, b_max_w)));
            }
        }
        Ok(None)
    }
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

    /// Zero-copy, lazy Block-Max WAND search directly over `CheckedSlice<'a>`.
    ///
    /// Never materializes `PostingBlock`s, `Vec<u32>`, or `Vec<u8>`: skips pruned 128-doc blocks
    /// in O(1) 8-byte header hops (`8 + 5 * count`) and binary-searches 4-byte LE `doc_id`s
    /// directly inside the memory-mapped `.srk` buffer.
    ///
    /// Returns `(top_k_hits, sparse_theoretical_max_dot)` sorted by `raw_score DESC, doc_id ASC`.
    pub fn bmw_search_top_k_zero_copy(
        &self,
        query_terms: &[(u64, u16)],
        top_k: usize,
    ) -> Result<(Vec<(u32, u64)>, u64), SrkVerifyError> {
        if top_k == 0 || query_terms.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let mut cursors: Vec<ZeroCopySparseCursor<'a>> =
            Vec::with_capacity(query_terms.len().min(MAX_QUERY_SPARSE_TERMS));
        let mut sparse_max_dot: u64 = 0;

        for &(term_hash, qw) in query_terms.iter().take(MAX_QUERY_SPARSE_TERMS) {
            if qw == 0 {
                continue;
            }
            let Some((postings_off, _df, block_count, global_max_w)) =
                self.lookup_entry(term_hash)?
            else {
                continue;
            };
            sparse_max_dot = sparse_max_dot.saturating_add(u64::from(qw) * u64::from(global_max_w));
            if let Some(c) = ZeroCopySparseCursor::new(
                self.slice,
                qw,
                global_max_w,
                u64::from(postings_off),
                block_count,
            )? {
                cursors.push(c);
            }
        }

        if cursors.is_empty() {
            return Ok((Vec::new(), sparse_max_dot));
        }

        let mut heap: BinaryHeap<ZeroCopyWorstEntry> = BinaryHeap::with_capacity(top_k);

        while !cursors.is_empty() {
            cursors.sort_unstable_by_key(|c| c.cur_doc_id);

            let theta = if heap.len() == top_k {
                heap.peek().map_or(0, |e| e.score)
            } else {
                0
            };

            let mut ub_sum: u64 = 0;
            let mut pivot_idx: Option<usize> = None;
            for (i, c) in cursors.iter().enumerate() {
                ub_sum += c.global_ub;
                if heap.len() < top_k || ub_sum >= theta {
                    pivot_idx = Some(i);
                    break;
                }
            }

            let Some(mut p_idx) = pivot_idx else {
                break;
            };

            let pivot_doc = cursors[p_idx].cur_doc_id;
            while p_idx + 1 < cursors.len() && cursors[p_idx + 1].cur_doc_id == pivot_doc {
                p_idx += 1;
            }

            if cursors[0].cur_doc_id == pivot_doc {
                let mut score: u64 = 0;
                for c in &mut cursors {
                    if c.cur_doc_id == pivot_doc {
                        let w = c.current_weight()?;
                        score += c.query_weight * u64::from(w);
                        c.advance_one()?;
                    } else {
                        break;
                    }
                }
                push_zero_copy_top_k(&mut heap, top_k, pivot_doc, score);
                cursors.retain(|c| !c.exhausted);
            } else {
                let mut block_ub_sum: u64 = 0;
                let mut min_block_end: u32 = u32::MAX;
                for c in &cursors[..=p_idx] {
                    if let Some((b_max_doc, b_max_w)) = c.peek_block_covering(pivot_doc)? {
                        block_ub_sum += c.query_weight * u64::from(b_max_w);
                        min_block_end = min_block_end.min(b_max_doc);
                    }
                }

                if heap.len() == top_k && block_ub_sum < theta {
                    let next_after_pivot =
                        cursors.get(p_idx + 1).map_or(u32::MAX, |c| c.cur_doc_id);
                    let block_end_next = min_block_end.saturating_add(1);
                    let target = block_end_next.min(next_after_pivot).max(pivot_doc);
                    let target = if target == pivot_doc {
                        pivot_doc.saturating_add(1)
                    } else {
                        target
                    };
                    let skip_idx = (0..=p_idx)
                        .max_by_key(|&i| cursors[i].global_ub)
                        .unwrap_or(0);
                    cursors[skip_idx].advance_to(target)?;
                    if cursors[skip_idx].exhausted {
                        cursors.swap_remove(skip_idx);
                    }
                } else {
                    cursors[0].advance_to(pivot_doc)?;
                    if cursors[0].exhausted {
                        cursors.swap_remove(0);
                    }
                }
            }
        }

        let mut out: Vec<(u32, u64)> = heap.into_iter().map(|e| (e.doc_id, e.score)).collect();
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok((out, sparse_max_dot))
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
        let target = usize::from(fixed.local_idx);
        let raw_usize = raw_len as usize;
        let est_prefix = (raw_usize / FRAME_DOCS).saturating_mul(target + 2);
        let mut dec = Lz77PrefixDecoder::new(comp, raw_usize, est_prefix)?;

        let mut cursor = 0usize;
        for i in 0..=target {
            let prefix_id = dec.read_u16_le(cursor)?;
            cursor += 2;
            if i < target {
                dec.skip_len_u16(&mut cursor)?;
                dec.skip_len_u16(&mut cursor)?;
                dec.skip_len_u16(&mut cursor)?;
                dec.skip_len_u16(&mut cursor)?;
                dec.skip_len_u16(&mut cursor)?;
            } else {
                let suffix = dec.read_len_u16_str(&mut cursor)?;
                let anchor = dec.read_len_u16_str(&mut cursor)?;
                let title = dec.read_len_u16_str(&mut cursor)?;
                let breadcrumb = dec.read_len_u16_str(&mut cursor)?;
                let doc_type = dec.read_len_u16_str(&mut cursor)?;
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

        Err(codec_err(cursor as u64, 1, raw_usize))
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
    let raw_usize = raw_len as usize;
    let est_prefix = (raw_usize / FRAME_DOCS).saturating_mul(local_idx + 2);
    let mut dec = Lz77PrefixDecoder::new(comp, raw_usize, est_prefix)?;

    let mut cursor = 0usize;
    for i in 0..=local_idx {
        let len = dec.read_u32_le(cursor)? as usize;
        cursor += 4;
        if i < local_idx {
            let next = cursor
                .checked_add(len)
                .ok_or_else(|| codec_err(cursor as u64, len as u64, raw_usize))?;
            dec.ensure_len(next)?;
            cursor = next;
        } else {
            return dec.read_str(cursor, len);
        }
    }

    Err(codec_err(cursor as u64, 1, raw_usize))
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

    #[test]
    fn zero_copy_bmw_matches_materialized_and_exhaustive_across_multi_block_trials() {
        use crate::bmw::exhaustive_search_top_k;

        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let num_docs = 420usize;
        let mut docs_terms: Vec<Vec<(u64, u8)>> = Vec::with_capacity(num_docs);
        for _ in 0..num_docs {
            let mut terms = Vec::new();
            for term_id in 0..18u64 {
                if (next_u64() % (2 + (term_id % 5))) == 0 {
                    let w = 1 + (next_u64() % 255) as u8;
                    terms.push((0xABCD_0000 + term_id, w));
                }
            }
            docs_terms.push(terms);
        }

        let sec_bytes = build_sparse_section(&docs_terms);
        let view = SparseSectionView::parse(CheckedSlice::new(&sec_bytes)).unwrap();

        for trial in 0..200u32 {
            let q_len = (next_u64() % 8) as usize;
            let mut q_map = BTreeMap::new();
            for _ in 0..q_len {
                let tid = 0xABCD_0000 + (next_u64() % 20);
                let qw = (next_u64() % 2_000) as u16;
                q_map.insert(tid, qw);
            }
            let q_terms: Vec<(u64, u16)> = q_map.into_iter().collect();
            let lists = view.materialize_query_lists(&q_terms).unwrap();
            let expected_max_dot: u64 = lists
                .iter()
                .map(|l| u64::from(l.query_weight) * u64::from(l.global_max_weight))
                .sum();

            for top_k in [0usize, 1, 3, 10, 32, 128] {
                let (zc_hits, zc_max) = view.bmw_search_top_k_zero_copy(&q_terms, top_k).unwrap();
                let mat_hits = bmw_search_top_k(&lists, top_k);
                let exh_hits = exhaustive_search_top_k(&lists, top_k);
                assert_eq!(
                    zc_hits, mat_hits,
                    "zc vs mat mismatch trial={trial} k={top_k}"
                );
                assert_eq!(
                    zc_hits, exh_hits,
                    "zc vs exh mismatch trial={trial} k={top_k}"
                );
                if top_k > 0 && !q_terms.is_empty() {
                    assert_eq!(zc_max, expected_max_dot);
                }
            }
        }
    }

    #[test]
    fn bm25f_field_hierarchy_and_light_stemming() {
        let corpus = [
            DocSparseFields {
                title: "Mutex in std::sync",
                anchor: "method.lock",
                breadcrumb: "std::sync",
                body: "Acquires a mutex, blocking the current thread until it is able to do so.",
            },
            DocSparseFields {
                title: "Thread scheduling notes",
                anchor: "",
                breadcrumb: "guide",
                body: "When threads contend on a mutex, mutex contention can block other tasks using a mutex in long tutorial prose with many filler tokens repeated over and over again to simulate a verbose guide page.",
            },
        ];
        let indexed = tokenize_bm25f_corpus(&corpus);
        let bytes = build_sparse_section(&indexed);
        let view = SparseSectionView::parse(CheckedSlice::new(&bytes)).unwrap();
        let q = tokenize_sparse_query("mutex locking", |h| view.idf_lookup(h));
        let (hits, _) = view.bmw_search_top_k_zero_copy(&q, 2).unwrap();
        assert_eq!(
            hits[0].0, 0,
            "title+anchor+stem match must beat verbose body repetition"
        );
        assert_eq!(ascii_light_stem("bytes").as_deref(), Some("byte"));
        assert_eq!(ascii_light_stem("counting").as_deref(), Some("count"));
        assert_eq!(ascii_light_stem("counted").as_deref(), Some("count"));
        assert_eq!(ascii_light_stem("entries").as_deref(), Some("entry"));
        assert_eq!(ascii_light_stem("status"), None);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn prove_p11_zero_copy_block_extent_and_bm25f_impact_monotonic() {
        let block_off: u64 = kani::any();
        let count: u8 = kani::any();
        let section_len: usize = kani::any();
        let pos: u8 = kani::any();

        if let Some((docs_off, weights_off, next_off)) =
            validate_sparse_block_extent_kernel(block_off, count, section_len)
        {
            assert!(docs_off == block_off + 8);
            assert!(weights_off >= docs_off);
            assert!(next_off >= weights_off);
            assert!(next_off <= section_len as u64);
            if pos < count {
                let doc_end = docs_off + (u64::from(pos) << 2) + 4;
                let weight_end = weights_off + u64::from(pos) + 1;
                assert!(doc_end <= weights_off);
                assert!(weight_end <= next_off);
                assert!(weight_end <= section_len as u64);
            }
        }

        let t1: u8 = kani::any();
        let t2: u8 = kani::any();
        let p: u8 = kani::any();
        kani::assume(t1 >= 1 && t1 <= t2 && t2 <= 63 && p <= 16);
        let tf1_q8 = u32::from(t1) << 5;
        let tf2_q8 = u32::from(t2) << 5;
        let prior_q8 = u16::from(p) << 4;

        let imp1 = quantize_bm25f_impact_q8_kernel(tf1_q8, prior_q8);
        let imp2 = quantize_bm25f_impact_q8_kernel(tf2_q8, prior_q8);
        assert!(imp1 >= 1);
        assert!(imp1 <= imp2);
        assert_eq!(quantize_bm25f_impact_q8_kernel(0, prior_q8), 0);
        assert!(quantize_bm25f_impact_q8_kernel(1, 256) >= 47);
    }
}
