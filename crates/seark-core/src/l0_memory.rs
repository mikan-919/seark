// SPDX-License-Identifier: MIT OR Apache-2.0
//! Verified Autonomous L0 Working Memory (`.smem` v1 / `SRKMEM\0\0`), deterministic Q0.16
//! TTL decay & reinforcement scoring, L0 + L1 hybrid response fusion, lossless promotion
//! into `.srk` v1 (`base.srk` or `delta-NNNN.srk`), and Kani Proof Obligation **P8**
//! (`#![forbid(unsafe_code)]`, `std`-only).

use core::fmt;
use std::collections::HashMap;
use std::time::Instant;

use crate::checked_slice::{CheckedSlice, SliceBoundsError};
use crate::fusion::{
    FusionWeightsQ16, ScoreQ16, fuse_scores_q16, normalize_sparse_q16, should_fallback_to_l2,
};
use crate::hash::{blake3_hash, crc32c, xxh3_64};
use crate::ident_index::{
    SUFFIX_MATCH_WEIGHT_Q16, expand_symbol_index_terms, expand_symbol_phonetic_terms,
    extract_query_identifiers,
};
use crate::l1_engine::{L1SearchError, SearchHit, SearchParams, SearchResponse, SearchTimings};
use crate::rabitq::{encode_rabitq_doc, encode_sq4_doc, score_sq4_doc_q16, sq4_record_size};
use crate::section_codec::{
    DecodedDocMeta, DocMetaInput, DocSparseFields, build_body_section, build_ident_section,
    build_metadata_section, build_sparse_section, canonicalize_url_key_hash,
    compute_idf_weight_u16, encode_text_dense_f32, pack_binary1b_from_f32, quantize_query_i8,
    tokenize_bm25f_corpus, tokenize_sparse_query, tokenize_sparse_terms,
};
use crate::srk_format::{DenseQuant, SectionKind, SrkFlags, SrkVerifyError};
use crate::srk_writer::{SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset};
use crate::tombstone::{DocRef, OverlayTombstones, PackGenLayer};

/// `.smem` v1 fixed 8-byte header magic.
pub const SMEM_MAGIC: [u8; 8] = *b"SRKMEM\0\0";
/// `.smem` binary format version (`1`).
pub const SMEM_VERSION: u16 = 1;
/// `.smem` fixed header byte length (`64` bytes).
pub const SMEM_HEADER_LEN: u64 = 64;
/// `.smem` trailing BLAKE3 digest byte length (`32` bytes).
pub const SMEM_FOOTER_LEN: u64 = 32;
/// Minimum valid `.smem` byte length (`96` bytes: header + BLAKE3 footer).
pub const SMEM_MIN_FILE_LEN: u64 = SMEM_HEADER_LEN + SMEM_FOOTER_LEN;
/// Maximum slots permitted in a single `.smem` working-memory store.
pub const SMEM_MAX_ENTRIES: u32 = 65_536;
/// Default dense embedding dimension for `.smem` precomputed SQ4 vectors.
pub const SMEM_DEFAULT_DENSE_DIM: u16 = 512;
/// Maximum UTF-8 byte length of a single L0 memory body (`64 KiB`).
pub const MAX_MEMORY_BODY_BYTES: usize = 65_536;
/// Default TTL for unpinned working-memory findings (`14` days in seconds).
pub const DEFAULT_MEMORY_TTL_SECS: u32 = 14 * 86_400;
/// Default reinforcement hit threshold for automatic L0 -> L1 `.srk` promotion.
pub const DEFAULT_PROMOTE_MIN_HITS: u16 = 2;
/// Reserved `gen_id` distinguishing L0 working-memory hits from L1 `.srk` base (`0`)
/// and `.srk` delta generations (`1..=65534`).
pub const L0_MEMORY_GEN_ID: u16 = u16::MAX;
/// Domain-separation salt mixed into `workspace_id_hash` for L0 `pack_id_hash`.
pub const L0_MEMORY_PACK_SALT: u64 = 0x5352_4B4D_454D_4C30;

const ENTRY_FLAG_PINNED: u8 = 1 << 0;
const ENTRY_FLAG_DELETED: u8 = 1 << 1;
const ENTRY_KNOWN_FLAGS: u8 = ENTRY_FLAG_PINNED | ENTRY_FLAG_DELETED;

/// Returns `true` if a [`SearchHit`] originated from L0 working memory rather than an L1 `.srk` pack.
#[inline]
#[must_use]
pub const fn is_l0_memory_hit(hit: &SearchHit) -> bool {
    hit.doc.get().gen_id == L0_MEMORY_GEN_ID
}

/// Proof witness (**P8**) guaranteeing that an L0 working-memory slot was verified
/// non-deleted AND non-expired (or `pinned == true`) at evaluation timestamp `now_secs`.
///
/// The constructor is private to `l0_memory` and can only be minted by [`admit_live_memory_slot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LiveMemoryRef {
    slot_id: u32,
    decay_q16: ScoreQ16,
}

impl LiveMemoryRef {
    #[inline]
    #[must_use]
    pub const fn slot_id(self) -> u32 {
        self.slot_id
    }

    #[inline]
    #[must_use]
    pub const fn decay_q16(self) -> ScoreQ16 {
        self.decay_q16
    }
}

/// Computes deterministic Q0.16 linear TTL decay in `[0, 65_536]` without floating point.
///
/// - `pinned == true` always returns `ScoreQ16::ONE` (`65_536`).
/// - `ttl_secs == 0` or `now_secs - last_reinforced_secs >= ttl_secs` returns `ScoreQ16::ZERO` (`0`).
/// - Interior live entries (`0 <= elapsed < ttl_secs`) return `>= 1` and `<= 65_536`.
#[inline]
#[must_use]
pub const fn compute_ttl_decay_q16(
    now_secs: u64,
    last_reinforced_secs: u64,
    ttl_secs: u32,
    pinned: bool,
) -> ScoreQ16 {
    if pinned {
        return ScoreQ16::ONE;
    }
    if ttl_secs == 0 {
        return ScoreQ16::ZERO;
    }
    let elapsed = now_secs.saturating_sub(last_reinforced_secs);
    let ttl = ttl_secs as u64;
    if elapsed >= ttl {
        return ScoreQ16::ZERO;
    }
    if elapsed == 0 {
        return ScoreQ16::ONE;
    }
    let rem = ttl - elapsed;
    let raw = ((rem << 16) / ttl) as u32;
    let clamped = if raw == 0 { 1 } else { raw };
    ScoreQ16::new_clamped(clamped)
}

/// Admits an L0 slot into a [`LiveMemoryRef`] witness if and only if it is neither deleted
/// nor TTL-expired at `now_secs` (**Proof Obligation P8a**).
#[inline]
#[must_use]
pub const fn admit_live_memory_slot(
    slot_id: u32,
    deleted: bool,
    pinned: bool,
    now_secs: u64,
    last_reinforced_secs: u64,
    ttl_secs: u32,
) -> Option<LiveMemoryRef> {
    if deleted {
        return None;
    }
    if pinned {
        return Some(LiveMemoryRef {
            slot_id,
            decay_q16: ScoreQ16::ONE,
        });
    }
    if ttl_secs == 0 || now_secs.saturating_sub(last_reinforced_secs) >= (ttl_secs as u64) {
        return None;
    }
    let decay_q16 = compute_ttl_decay_q16(now_secs, last_reinforced_secs, ttl_secs, false);
    if decay_q16.raw() == 0 {
        None
    } else {
        Some(LiveMemoryRef { slot_id, decay_q16 })
    }
}

/// Computes effective Q0.16 freshness/reinforcement score combining TTL decay,
/// `hit_count` reinforcement, and optional preferred scope alignment.
#[inline]
#[must_use]
pub const fn effective_memory_freshness_q16(
    decay_q16: ScoreQ16,
    hit_count: u16,
    scope_matches_preferred: bool,
) -> ScoreQ16 {
    if scope_matches_preferred {
        return ScoreQ16::ONE;
    }
    let extra_hits = hit_count.saturating_sub(1) as u32;
    let boost = if extra_hits >= 8 {
        16_384
    } else {
        extra_hits * 2_048
    };
    ScoreQ16::new_clamped(decay_q16.raw().saturating_add(boost))
}

/// Parsed `.smem` v1 64-byte header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmemHeader {
    pub version: u16,
    pub dense_dim: u16,
    pub entry_count: u32,
    pub workspace_id_hash: u64,
    pub logical_clock: u64,
    pub payload_byte_len: u64,
    pub file_byte_len: u64,
}

/// Verification and serialization errors for `.smem` working-memory files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SmemError {
    TooShort {
        actual: u64,
    },
    BadMagic,
    UnsupportedVersion(u16),
    InvalidDenseDim(u16),
    TooManyEntries(u32),
    NonZeroReserved,
    LengthMismatch {
        header_len: u64,
        actual_len: u64,
    },
    PayloadLayoutMismatch {
        payload_byte_len: u64,
        file_byte_len: u64,
    },
    FooterBlake3Mismatch,
    EntryCrcMismatch {
        slot_id: u32,
        expected: u32,
        actual: u32,
    },
    UnknownEntryFlags {
        slot_id: u32,
        flags: u8,
    },
    InvalidUtf8 {
        slot_id: u32,
        field: &'static str,
    },
    InvalidSq4Length {
        slot_id: u32,
        expected: usize,
        actual: usize,
    },
    TrailingPayloadBytes {
        consumed: u64,
        expected: u64,
    },
    Bounds(SliceBoundsError),
    SrkBuild(SrkVerifyError),
    NothingToPromote,
}

impl From<SliceBoundsError> for SmemError {
    fn from(value: SliceBoundsError) -> Self {
        Self::Bounds(value)
    }
}

impl From<SrkVerifyError> for SmemError {
    fn from(value: SrkVerifyError) -> Self {
        Self::SrkBuild(value)
    }
}

impl fmt::Display for SmemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { actual } => {
                write!(
                    f,
                    ".smem buffer too short ({actual} bytes, min {SMEM_MIN_FILE_LEN})"
                )
            }
            Self::BadMagic => write!(f, "invalid .smem magic (expected SRKMEM\\0\\0)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .smem version {v}"),
            Self::InvalidDenseDim(d) => write!(f, "invalid .smem dense_dim {d}"),
            Self::TooManyEntries(n) => {
                write!(f, ".smem entry_count {n} exceeds {SMEM_MAX_ENTRIES}")
            }
            Self::NonZeroReserved => write!(f, ".smem reserved header bytes must be zero"),
            Self::LengthMismatch {
                header_len,
                actual_len,
            } => write!(
                f,
                ".smem file_byte_len mismatch (header={header_len}, actual={actual_len})"
            ),
            Self::PayloadLayoutMismatch {
                payload_byte_len,
                file_byte_len,
            } => write!(
                f,
                ".smem payload_byte_len {payload_byte_len} incompatible with file_byte_len {file_byte_len}"
            ),
            Self::FooterBlake3Mismatch => write!(f, ".smem trailing BLAKE3 digest mismatch"),
            Self::EntryCrcMismatch {
                slot_id,
                expected,
                actual,
            } => write!(
                f,
                ".smem slot {slot_id} CRC32C mismatch (expected {expected:#010x}, got {actual:#010x})"
            ),
            Self::UnknownEntryFlags { slot_id, flags } => {
                write!(f, ".smem slot {slot_id} has unknown flags {flags:#04x}")
            }
            Self::InvalidUtf8 { slot_id, field } => {
                write!(f, ".smem slot {slot_id} field '{field}' is not valid UTF-8")
            }
            Self::InvalidSq4Length {
                slot_id,
                expected,
                actual,
            } => write!(
                f,
                ".smem slot {slot_id} SQ4 vector byte length mismatch (expected {expected}, got {actual})"
            ),
            Self::TrailingPayloadBytes { consumed, expected } => write!(
                f,
                ".smem payload consumed {consumed} bytes, expected {expected}"
            ),
            Self::Bounds(e) => write!(f, ".smem bounds error: {e}"),
            Self::SrkBuild(e) => write!(f, "failed to build promoted .srk pack: {e}"),
            Self::NothingToPromote => {
                write!(f, "no live L0 memory entries meet the promotion criteria")
            }
        }
    }
}

impl std::error::Error for SmemError {}

/// Pure stack/bitmask validator for the 64-byte `.smem` header (**Proof Obligation P8b**).
pub const fn validate_smem_header_raw(
    hdr: &[u8; 64],
    actual_file_len: u64,
) -> Result<SmemHeader, SmemError> {
    if actual_file_len < SMEM_MIN_FILE_LEN {
        return Err(SmemError::TooShort {
            actual: actual_file_len,
        });
    }
    if hdr[0] != b'S'
        || hdr[1] != b'R'
        || hdr[2] != b'K'
        || hdr[3] != b'M'
        || hdr[4] != b'E'
        || hdr[5] != b'M'
        || hdr[6] != 0
        || hdr[7] != 0
    {
        return Err(SmemError::BadMagic);
    }

    let version = u16::from_le_bytes([hdr[8], hdr[9]]);
    if version != SMEM_VERSION {
        return Err(SmemError::UnsupportedVersion(version));
    }

    let dense_dim = u16::from_le_bytes([hdr[10], hdr[11]]);
    if dense_dim < 64 || dense_dim > 4096 || (dense_dim & 63) != 0 {
        return Err(SmemError::InvalidDenseDim(dense_dim));
    }

    let entry_count = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    if entry_count > SMEM_MAX_ENTRIES {
        return Err(SmemError::TooManyEntries(entry_count));
    }

    let workspace_id_hash = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let logical_clock = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    let payload_byte_len = u64::from_le_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    let file_byte_len = u64::from_le_bytes([
        hdr[40], hdr[41], hdr[42], hdr[43], hdr[44], hdr[45], hdr[46], hdr[47],
    ]);
    let res0 = u64::from_le_bytes([
        hdr[48], hdr[49], hdr[50], hdr[51], hdr[52], hdr[53], hdr[54], hdr[55],
    ]);
    let res1 = u64::from_le_bytes([
        hdr[56], hdr[57], hdr[58], hdr[59], hdr[60], hdr[61], hdr[62], hdr[63],
    ]);
    if res0 != 0 || res1 != 0 {
        return Err(SmemError::NonZeroReserved);
    }

    if file_byte_len != actual_file_len {
        return Err(SmemError::LengthMismatch {
            header_len: file_byte_len,
            actual_len: actual_file_len,
        });
    }

    let expected_total = match SMEM_HEADER_LEN.checked_add(payload_byte_len) {
        Some(v) => match v.checked_add(SMEM_FOOTER_LEN) {
            Some(total) => total,
            None => {
                return Err(SmemError::PayloadLayoutMismatch {
                    payload_byte_len,
                    file_byte_len,
                });
            }
        },
        None => {
            return Err(SmemError::PayloadLayoutMismatch {
                payload_byte_len,
                file_byte_len,
            });
        }
    };
    if expected_total != file_byte_len {
        return Err(SmemError::PayloadLayoutMismatch {
            payload_byte_len,
            file_byte_len,
        });
    }

    Ok(SmemHeader {
        version,
        dense_dim,
        entry_count,
        workspace_id_hash,
        logical_clock,
        payload_byte_len,
        file_byte_len,
    })
}

/// User/agent input when saving or upserting an L0 working-memory finding.
#[derive(Clone, Debug)]
pub struct MemoryEntryInput {
    /// Optional URL (`https://...`) or code symbol (`seark_core::budget::pack_search_hits`).
    /// If empty, a deterministic `seark://memory/<hash>` URI is synthesized from `title`.
    pub key: String,
    /// Optional anchor/fragment identifier (without leading `#`).
    pub anchor: String,
    /// Concise human-readable title or symbol summary.
    pub title: String,
    /// Detailed finding, root cause, invariant, or API usage note.
    pub body: String,
    /// Optional facet/scope tag (e.g. `"seark"`, `"rust-std"`).
    pub scope_tag: String,
    /// Optional document classification (defaults to `"memory"`).
    pub doc_type: String,
    /// TTL in seconds (`None` uses [`DEFAULT_MEMORY_TTL_SECS`]).
    pub ttl_secs: Option<u32>,
    /// If `true`, exempts this finding from TTL expiry and marks it immediately promotable.
    pub pinned: bool,
}

/// Stored L0 working-memory slot with precomputed 3-channel features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRecord {
    pub mem_key_hash: u64,
    pub created_epoch_secs: u64,
    pub last_reinforced_secs: u64,
    pub ttl_secs: u32,
    pub hit_count: u16,
    pub pinned: bool,
    pub deleted: bool,
    pub url: String,
    pub raw_symbol: String,
    pub anchor: String,
    pub title: String,
    pub scope_tag: String,
    pub doc_type: String,
    pub body: String,
    pub ident_hashes: Vec<(u64, bool)>,
    pub sparse_terms: Vec<(u64, u8)>,
    pub sq4_vec: Vec<u8>,
}

impl MemoryRecord {
    /// Evaluates whether this slot is live at `now_secs`, returning its [`LiveMemoryRef`] witness.
    #[inline]
    #[must_use]
    pub const fn admit(&self, slot_id: u32, now_secs: u64) -> Option<LiveMemoryRef> {
        admit_live_memory_slot(
            slot_id,
            self.deleted,
            self.pinned,
            now_secs,
            self.last_reinforced_secs,
            self.ttl_secs,
        )
    }

    /// Returns `true` if this live entry qualifies for `.srk` promotion.
    #[inline]
    #[must_use]
    pub const fn is_promotable(
        &self,
        now_secs: u64,
        min_hits: u16,
        include_unpinned: bool,
    ) -> bool {
        if self.admit(0, now_secs).is_none() {
            return false;
        }
        self.pinned || (include_unpinned && self.hit_count >= min_hits)
    }
}

/// Outcome returned by [`L0MemoryStore::upsert`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryUpsertOutcome {
    pub slot_id: u32,
    pub mem_key_hash: u64,
    pub url: String,
    pub anchor: String,
    pub was_updated: bool,
    pub hit_count: u16,
    pub pinned: bool,
    pub logical_clock: u64,
}

/// Summary statistics for [`L0MemoryStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L0MemoryStats {
    pub workspace_id_hash: u64,
    pub pack_id_hash: u64,
    pub logical_clock: u64,
    pub total_slots: usize,
    pub live_entries: usize,
    pub pinned_entries: usize,
    pub expired_entries: usize,
    pub deleted_entries: usize,
    pub promotable_entries: usize,
}

/// Options controlling [`L0MemoryStore::build_promoted_srk`].
#[derive(Clone, Debug)]
pub struct MemoryPromoteOptions {
    pub pack_id_hash: u64,
    pub model_id_hash: u64,
    pub generation_id: u16,
    pub dense_dim: u16,
    pub dense_quant: DenseQuant,
    pub has_fine_dense: bool,
    pub min_hits: u16,
    pub include_unpinned: bool,
    pub default_scope_tag: String,
}

impl Default for MemoryPromoteOptions {
    fn default() -> Self {
        Self {
            pack_id_hash: xxh3_64(b"seark-memory"),
            model_id_hash: xxh3_64(b"seark-m1-featurehash-v1"),
            generation_id: 0,
            dense_dim: SMEM_DEFAULT_DENSE_DIM,
            dense_quant: DenseQuant::RaBitQ,
            has_fine_dense: true,
            min_hits: DEFAULT_PROMOTE_MIN_HITS,
            include_unpinned: true,
            default_scope_tag: "memory".to_owned(),
        }
    }
}

/// Result of promoting eligible L0 working-memory entries into a `.srk` v1 binary pack.
#[derive(Clone, Debug)]
pub struct PromotedSrkArtifact {
    pub srk_bytes: Vec<u8>,
    pub promoted_slot_ids: Vec<u32>,
    pub promoted_keys: Vec<u64>,
    pub num_docs: u32,
    pub generation_id: u16,
    pub pack_id_hash: u64,
}

/// Canonicalizes a user/agent `(key, anchor, title)` triple into `(canonical_url, raw_symbol, clean_anchor, mem_key_hash)`.
#[must_use]
pub fn canonicalize_memory_identity(
    key: &str,
    anchor: &str,
    title: &str,
) -> (String, String, String, u64) {
    let trimmed_key = key.trim();
    let (base_key, inline_anchor) = if let Some((b, frag)) = trimmed_key.split_once('#') {
        (b.trim(), frag.trim())
    } else {
        (trimmed_key, "")
    };
    let clean_anchor = if !anchor.trim().is_empty() {
        anchor.trim().trim_start_matches('#').to_owned()
    } else {
        inline_anchor.to_owned()
    };

    let (url, raw_symbol) = if base_key.starts_with("http://")
        || base_key.starts_with("https://")
        || base_key.starts_with("seark://")
    {
        (base_key.to_owned(), String::new())
    } else if !base_key.is_empty() {
        let slug: String = base_key
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ':') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        (format!("seark://memory/{slug}"), base_key.to_owned())
    } else {
        let th = xxh3_64(title.trim().as_bytes());
        (format!("seark://memory/note-{th:016x}"), String::new())
    };

    let composite = format!("{}\0{}", url.to_ascii_lowercase(), clean_anchor);
    let mem_key_hash = xxh3_64(composite.as_bytes());
    (url, raw_symbol, clean_anchor, mem_key_hash)
}

fn compute_entry_ident_hashes(raw_symbol: &str, title: &str, body: &str) -> Vec<(u64, bool)> {
    fn trim_punct(w: &str) -> &str {
        w.trim_matches(|c: char| {
            matches!(
                c,
                ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '?' | '!'
            )
        })
        .trim_end_matches('.')
    }

    let mut map: HashMap<u64, bool> = HashMap::new();

    if !raw_symbol.trim().is_empty() {
        let s = raw_symbol.trim();
        for (term, exact) in expand_symbol_index_terms(s) {
            let h = xxh3_64(term.as_bytes());
            map.entry(h).and_modify(|e| *e |= exact).or_insert(exact);
        }
        for (ph_term, is_leaf) in expand_symbol_phonetic_terms(s) {
            let h = xxh3_64(ph_term.as_bytes());
            map.entry(h)
                .and_modify(|e| *e |= is_leaf)
                .or_insert(is_leaf);
        }
    }

    for word in title.split_whitespace() {
        let clean = trim_punct(word);
        if clean.len() < 2 {
            continue;
        }
        for (term, exact) in expand_symbol_index_terms(clean) {
            let h = xxh3_64(term.as_bytes());
            map.entry(h).and_modify(|e| *e |= exact).or_insert(exact);
        }
        for (ph_term, _) in expand_symbol_phonetic_terms(clean) {
            let h = xxh3_64(ph_term.as_bytes());
            map.entry(h).and_modify(|e| *e = true).or_insert(true);
        }
    }

    for word in body.split_whitespace() {
        let clean = trim_punct(word);
        if clean.len() < 3 {
            continue;
        }
        for (ph_term, _) in expand_symbol_phonetic_terms(clean) {
            let h = xxh3_64(ph_term.as_bytes());
            map.entry(h).or_insert(false);
        }
    }

    let combined = format!("{raw_symbol} {title} {body}");
    for tok in extract_query_identifiers(&combined) {
        for (term, exact) in expand_symbol_index_terms(&tok) {
            let h = xxh3_64(term.as_bytes());
            map.entry(h).and_modify(|e| *e |= exact).or_insert(exact);
        }
        if !tok.starts_with("ph:") {
            for (ph_term, is_leaf) in expand_symbol_phonetic_terms(&tok) {
                let h = xxh3_64(ph_term.as_bytes());
                map.entry(h)
                    .and_modify(|e| *e |= is_leaf)
                    .or_insert(is_leaf);
            }
        }
    }
    let mut list: Vec<(u64, bool)> = map.into_iter().collect();
    list.sort_unstable_by_key(|&(h, _)| h);
    list.truncate(256);
    list
}

/// Verified in-memory L0 working-memory container backed by `.smem` v1 persistence.
#[derive(Clone, Debug)]
pub struct L0MemoryStore {
    dense_dim: u16,
    workspace_id_hash: u64,
    logical_clock: u64,
    entries: Vec<MemoryRecord>,
}

impl Default for L0MemoryStore {
    fn default() -> Self {
        Self::new("default")
    }
}

impl L0MemoryStore {
    /// Creates an empty L0 working-memory store scoped to `workspace_label`.
    #[must_use]
    pub fn new(workspace_label: &str) -> Self {
        Self::with_workspace_hash(xxh3_64(workspace_label.as_bytes()), SMEM_DEFAULT_DENSE_DIM)
    }

    /// Creates an empty L0 working-memory store with an explicit `workspace_id_hash` and `dense_dim`.
    #[must_use]
    pub fn with_workspace_hash(workspace_id_hash: u64, dense_dim: u16) -> Self {
        let dim = if (64..=4096).contains(&dense_dim) && (dense_dim & 63) == 0 {
            dense_dim
        } else {
            SMEM_DEFAULT_DENSE_DIM
        };
        Self {
            dense_dim: dim,
            workspace_id_hash,
            logical_clock: 0,
            entries: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn dense_dim(&self) -> u16 {
        self.dense_dim
    }

    #[inline]
    #[must_use]
    pub const fn workspace_id_hash(&self) -> u64 {
        self.workspace_id_hash
    }

    #[inline]
    #[must_use]
    pub const fn pack_id_hash(&self) -> u64 {
        self.workspace_id_hash ^ L0_MEMORY_PACK_SALT
    }

    #[inline]
    #[must_use]
    pub const fn logical_clock(&self) -> u64 {
        self.logical_clock
    }

    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[MemoryRecord] {
        &self.entries
    }

    /// Looks up a live L0 memory record by `slot_id` at `now_secs` via [`LiveMemoryRef`].
    #[must_use]
    pub fn get_live(&self, slot_id: u32, now_secs: u64) -> Option<(LiveMemoryRef, &MemoryRecord)> {
        let rec = self.entries.get(slot_id as usize)?;
        let live = rec.admit(slot_id, now_secs)?;
        Some((live, rec))
    }

    /// Inserts a new L0 finding or reinforces/updates an existing finding sharing `(url, anchor)`.
    pub fn upsert(&mut self, input: MemoryEntryInput, now_secs: u64) -> MemoryUpsertOutcome {
        let title = if input.title.trim().is_empty() {
            "Untitled memory note".to_owned()
        } else {
            truncate_str_bytes(input.title.trim(), 1024).to_owned()
        };
        let body = truncate_str_bytes(input.body.trim(), MAX_MEMORY_BODY_BYTES).to_owned();
        let scope_tag = truncate_str_bytes(input.scope_tag.trim(), 256).to_owned();
        let doc_type = if input.doc_type.trim().is_empty() {
            "memory".to_owned()
        } else {
            truncate_str_bytes(input.doc_type.trim(), 128).to_owned()
        };
        let ttl_secs = input.ttl_secs.unwrap_or(DEFAULT_MEMORY_TTL_SECS).max(1);
        let (url, raw_symbol, anchor, mem_key_hash) =
            canonicalize_memory_identity(&input.key, &input.anchor, &title);

        let feature_text = format!("{title}\n{raw_symbol}\n{url}\n{body}");
        let ident_hashes = compute_entry_ident_hashes(&raw_symbol, &title, &body);
        let sparse_terms = tokenize_sparse_terms(&feature_text);
        let dense_f32 = encode_text_dense_f32(&feature_text, usize::from(self.dense_dim));
        let sq4_vec = encode_sq4_doc(&dense_f32);

        self.logical_clock = self.logical_clock.saturating_add(1);

        if let Some((idx, existing)) = self
            .entries
            .iter_mut()
            .enumerate()
            .find(|(_, e)| e.mem_key_hash == mem_key_hash)
        {
            let was_live = !existing.deleted;
            let next_hits = if was_live {
                existing.hit_count.saturating_add(1)
            } else {
                1
            };
            existing.last_reinforced_secs = now_secs;
            if !was_live {
                existing.created_epoch_secs = now_secs;
            }
            existing.ttl_secs = ttl_secs;
            existing.hit_count = next_hits;
            existing.pinned = input.pinned;
            existing.deleted = false;
            existing.url = url.clone();
            existing.raw_symbol = raw_symbol;
            existing.anchor = anchor.clone();
            existing.title = title;
            existing.scope_tag = scope_tag;
            existing.doc_type = doc_type;
            existing.body = body;
            existing.ident_hashes = ident_hashes;
            existing.sparse_terms = sparse_terms;
            existing.sq4_vec = sq4_vec;

            return MemoryUpsertOutcome {
                slot_id: idx as u32,
                mem_key_hash,
                url,
                anchor,
                was_updated: was_live,
                hit_count: next_hits,
                pinned: input.pinned,
                logical_clock: self.logical_clock,
            };
        }

        let rec = MemoryRecord {
            mem_key_hash,
            created_epoch_secs: now_secs,
            last_reinforced_secs: now_secs,
            ttl_secs,
            hit_count: 1,
            pinned: input.pinned,
            deleted: false,
            url: url.clone(),
            raw_symbol,
            anchor: anchor.clone(),
            title,
            scope_tag,
            doc_type,
            body,
            ident_hashes,
            sparse_terms,
            sq4_vec,
        };

        let slot_id = if (self.entries.len() as u32) >= SMEM_MAX_ENTRIES {
            if let Some((idx, slot)) = self.entries.iter_mut().enumerate().find(|(_, e)| e.deleted)
            {
                *slot = rec;
                idx as u32
            } else {
                let victim = self
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| !e.pinned)
                    .min_by_key(|(_, e)| e.last_reinforced_secs)
                    .map_or(0, |(i, _)| i);
                self.entries[victim] = rec;
                victim as u32
            }
        } else {
            let id = self.entries.len() as u32;
            self.entries.push(rec);
            id
        };

        MemoryUpsertOutcome {
            slot_id,
            mem_key_hash,
            url,
            anchor,
            was_updated: false,
            hit_count: 1,
            pinned: input.pinned,
            logical_clock: self.logical_clock,
        }
    }

    /// Marks an entry deleted by its `(key, anchor)` (or exact `url`). Returns `true` if a live slot was deleted.
    pub fn delete_by_key(&mut self, key: &str, anchor: &str) -> bool {
        let (url, _, clean_anchor, mem_key_hash) = canonicalize_memory_identity(key, anchor, key);
        let mut changed = false;
        for e in &mut self.entries {
            if !e.deleted
                && (e.mem_key_hash == mem_key_hash
                    || (e.url.eq_ignore_ascii_case(&url) && e.anchor == clean_anchor)
                    || (!key.trim().is_empty() && e.raw_symbol.eq_ignore_ascii_case(key.trim())))
            {
                e.deleted = true;
                changed = true;
            }
        }
        if changed {
            self.logical_clock = self.logical_clock.saturating_add(1);
        }
        changed
    }

    /// Marks an entry deleted by its 64-bit `mem_key_hash`.
    pub fn delete_by_hash(&mut self, mem_key_hash: u64) -> bool {
        let mut changed = false;
        for e in &mut self.entries {
            if !e.deleted && e.mem_key_hash == mem_key_hash {
                e.deleted = true;
                changed = true;
            }
        }
        if changed {
            self.logical_clock = self.logical_clock.saturating_add(1);
        }
        changed
    }

    /// Reinforces a live slot on retrieval, incrementing `hit_count` and refreshing `last_reinforced_secs`.
    pub fn reinforce_slot(&mut self, slot_id: u32, now_secs: u64) -> bool {
        let Some(rec) = self.entries.get_mut(slot_id as usize) else {
            return false;
        };
        if rec.admit(slot_id, now_secs).is_none() {
            return false;
        }
        rec.hit_count = rec.hit_count.saturating_add(1);
        rec.last_reinforced_secs = now_secs;
        self.logical_clock = self.logical_clock.saturating_add(1);
        true
    }

    /// Physically compacts out deleted and TTL-expired non-pinned slots, returning purged count.
    pub fn gc_compact(&mut self, now_secs: u64) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| {
            admit_live_memory_slot(
                0,
                e.deleted,
                e.pinned,
                now_secs,
                e.last_reinforced_secs,
                e.ttl_secs,
            )
            .is_some()
        });
        let purged = before.saturating_sub(self.entries.len());
        if purged > 0 {
            self.logical_clock = self.logical_clock.saturating_add(1);
        }
        purged
    }

    /// Computes live/expired/pinned/promotable summary counts at `now_secs`.
    #[must_use]
    pub fn stats(&self, now_secs: u64) -> L0MemoryStats {
        let mut live_entries = 0usize;
        let mut pinned_entries = 0usize;
        let mut expired_entries = 0usize;
        let mut deleted_entries = 0usize;
        let mut promotable_entries = 0usize;

        for (i, e) in self.entries.iter().enumerate() {
            if e.deleted {
                deleted_entries += 1;
            } else if e.admit(i as u32, now_secs).is_some() {
                live_entries += 1;
                if e.pinned {
                    pinned_entries += 1;
                }
                if e.is_promotable(now_secs, DEFAULT_PROMOTE_MIN_HITS, true) {
                    promotable_entries += 1;
                }
            } else {
                expired_entries += 1;
            }
        }

        L0MemoryStats {
            workspace_id_hash: self.workspace_id_hash,
            pack_id_hash: self.pack_id_hash(),
            logical_clock: self.logical_clock,
            total_slots: self.entries.len(),
            live_entries,
            pinned_entries,
            expired_entries,
            deleted_entries,
            promotable_entries,
        }
    }

    /// Serializes this store into a verified `.smem` v1 binary image (`64B` header + CRC32C records + `32B` BLAKE3).
    #[must_use]
    pub fn to_smem_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        for rec in &self.entries {
            let mut body = Vec::with_capacity(512 + rec.body.len());
            body.extend_from_slice(&rec.mem_key_hash.to_le_bytes());
            body.extend_from_slice(&rec.created_epoch_secs.to_le_bytes());
            body.extend_from_slice(&rec.last_reinforced_secs.to_le_bytes());
            body.extend_from_slice(&rec.ttl_secs.to_le_bytes());
            body.extend_from_slice(&rec.hit_count.to_le_bytes());
            let mut flags = 0u8;
            if rec.pinned {
                flags |= ENTRY_FLAG_PINNED;
            }
            if rec.deleted {
                flags |= ENTRY_FLAG_DELETED;
            }
            body.push(flags);
            body.push(0u8); // reserved_u8

            write_u16_str(&mut body, &rec.url);
            write_u16_str(&mut body, &rec.raw_symbol);
            write_u16_str(&mut body, &rec.anchor);
            write_u16_str(&mut body, &rec.title);
            write_u16_str(&mut body, &rec.scope_tag);
            write_u16_str(&mut body, &rec.doc_type);
            write_u32_str(&mut body, &rec.body);

            let id_count = rec.ident_hashes.len().min(u16::MAX as usize) as u16;
            body.extend_from_slice(&id_count.to_le_bytes());
            for &(h, exact) in rec.ident_hashes.iter().take(usize::from(id_count)) {
                body.extend_from_slice(&h.to_le_bytes());
                body.push(u8::from(exact));
            }

            let sp_count = rec.sparse_terms.len().min(u16::MAX as usize) as u16;
            body.extend_from_slice(&sp_count.to_le_bytes());
            for &(h, w) in rec.sparse_terms.iter().take(usize::from(sp_count)) {
                body.extend_from_slice(&h.to_le_bytes());
                body.push(w);
            }

            body.extend_from_slice(&rec.sq4_vec);

            let rec_len = body.len() as u32;
            let rec_crc = crc32c(&body);
            payload.extend_from_slice(&rec_len.to_le_bytes());
            payload.extend_from_slice(&rec_crc.to_le_bytes());
            payload.extend_from_slice(&body);
        }

        let payload_byte_len = payload.len() as u64;
        let file_byte_len = SMEM_HEADER_LEN + payload_byte_len + SMEM_FOOTER_LEN;
        let entry_count = self.entries.len() as u32;

        let mut out = Vec::with_capacity(file_byte_len as usize);
        out.extend_from_slice(&SMEM_MAGIC);
        out.extend_from_slice(&SMEM_VERSION.to_le_bytes());
        out.extend_from_slice(&self.dense_dim.to_le_bytes());
        out.extend_from_slice(&entry_count.to_le_bytes());
        out.extend_from_slice(&self.workspace_id_hash.to_le_bytes());
        out.extend_from_slice(&self.logical_clock.to_le_bytes());
        out.extend_from_slice(&payload_byte_len.to_le_bytes());
        out.extend_from_slice(&file_byte_len.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]); // reserved
        out.extend_from_slice(&payload);

        let digest = blake3_hash(&out);
        out.extend_from_slice(&digest);
        out
    }

    /// Parses and cryptographically verifies a `.smem` v1 binary image with strict bounds checks.
    pub fn from_smem_bytes(raw: &[u8]) -> Result<Self, SmemError> {
        let actual_len = raw.len() as u64;
        if actual_len < SMEM_MIN_FILE_LEN {
            return Err(SmemError::TooShort { actual: actual_len });
        }
        let cs = CheckedSlice::new(raw);
        let hdr_arr = cs.read_array::<64>(0)?;
        let hdr = validate_smem_header_raw(&hdr_arr, actual_len)?;

        let body_and_hdr_len = actual_len - SMEM_FOOTER_LEN;
        let prefix = cs.subslice(0, body_and_hdr_len)?;
        let expected_footer = cs.read_array::<32>(body_and_hdr_len)?;
        let computed_footer = blake3_hash(prefix.as_bytes());
        if computed_footer != expected_footer {
            return Err(SmemError::FooterBlake3Mismatch);
        }

        let payload = cs.subslice(SMEM_HEADER_LEN, hdr.payload_byte_len)?;
        let expected_sq4_len = sq4_record_size(usize::from(hdr.dense_dim));
        let mut cursor = 0u64;
        let mut entries = Vec::with_capacity(hdr.entry_count as usize);

        for slot_id in 0..hdr.entry_count {
            let rec_len = u64::from(payload.read_u32_le(cursor)?);
            let rec_crc = payload.read_u32_le(cursor + 4)?;
            cursor += 8;
            let rec_cs = payload.subslice(cursor, rec_len)?;
            cursor += rec_len;

            let actual_crc = crc32c(rec_cs.as_bytes());
            if actual_crc != rec_crc {
                return Err(SmemError::EntryCrcMismatch {
                    slot_id,
                    expected: rec_crc,
                    actual: actual_crc,
                });
            }

            let mut rc = 0u64;
            let mem_key_hash = rec_cs.read_u64_le(rc)?;
            rc += 8;
            let created_epoch_secs = rec_cs.read_u64_le(rc)?;
            rc += 8;
            let last_reinforced_secs = rec_cs.read_u64_le(rc)?;
            rc += 8;
            let ttl_secs = rec_cs.read_u32_le(rc)?;
            rc += 4;
            let hit_count = rec_cs.read_u16_le(rc)?;
            rc += 2;
            let flags = rec_cs.read_u8(rc)?;
            let res_u8 = rec_cs.read_u8(rc + 1)?;
            rc += 2;

            if (flags & !ENTRY_KNOWN_FLAGS) != 0 || res_u8 != 0 {
                return Err(SmemError::UnknownEntryFlags { slot_id, flags });
            }
            let pinned = (flags & ENTRY_FLAG_PINNED) != 0;
            let deleted = (flags & ENTRY_FLAG_DELETED) != 0;

            let url = read_u16_str(rec_cs, &mut rc, slot_id, "url")?;
            let raw_symbol = read_u16_str(rec_cs, &mut rc, slot_id, "raw_symbol")?;
            let anchor = read_u16_str(rec_cs, &mut rc, slot_id, "anchor")?;
            let title = read_u16_str(rec_cs, &mut rc, slot_id, "title")?;
            let scope_tag = read_u16_str(rec_cs, &mut rc, slot_id, "scope_tag")?;
            let doc_type = read_u16_str(rec_cs, &mut rc, slot_id, "doc_type")?;
            let body = read_u32_str(rec_cs, &mut rc, slot_id, "body")?;

            let id_count = usize::from(rec_cs.read_u16_le(rc)?);
            rc += 2;
            let mut ident_hashes = Vec::with_capacity(id_count);
            for _ in 0..id_count {
                let h = rec_cs.read_u64_le(rc)?;
                let ex = rec_cs.read_u8(rc + 8)?;
                rc += 9;
                ident_hashes.push((h, ex != 0));
            }

            let sp_count = usize::from(rec_cs.read_u16_le(rc)?);
            rc += 2;
            let mut sparse_terms = Vec::with_capacity(sp_count);
            for _ in 0..sp_count {
                let h = rec_cs.read_u64_le(rc)?;
                let w = rec_cs.read_u8(rc + 8)?;
                rc += 9;
                sparse_terms.push((h, w));
            }

            let sq4_cs = rec_cs.subslice(rc, expected_sq4_len as u64)?;
            rc += expected_sq4_len as u64;
            if rc != rec_len {
                return Err(SmemError::InvalidSq4Length {
                    slot_id,
                    expected: expected_sq4_len,
                    actual: (rec_len.saturating_sub(rc - expected_sq4_len as u64)) as usize,
                });
            }

            entries.push(MemoryRecord {
                mem_key_hash,
                created_epoch_secs,
                last_reinforced_secs,
                ttl_secs,
                hit_count,
                pinned,
                deleted,
                url,
                raw_symbol,
                anchor,
                title,
                scope_tag,
                doc_type,
                body,
                ident_hashes,
                sparse_terms,
                sq4_vec: sq4_cs.as_bytes().to_vec(),
            });
        }

        if cursor != hdr.payload_byte_len {
            return Err(SmemError::TrailingPayloadBytes {
                consumed: cursor,
                expected: hdr.payload_byte_len,
            });
        }

        Ok(Self {
            dense_dim: hdr.dense_dim,
            workspace_id_hash: hdr.workspace_id_hash,
            logical_clock: hdr.logical_clock,
            entries,
        })
    }

    /// Runs 3-channel hybrid search (Identifier + Sparse IDF + SQ4 Dense, including Phase 1
    /// Katakana ↔ ASCII `ph:<skeleton>` cross-script retrieval) over **P8**-verified live L0 slots,
    /// returning P2-admitted [`SearchHit`]s (`gen_id = L0_MEMORY_GEN_ID`).
    pub fn search(
        &self,
        params: &SearchParams,
        now_secs: u64,
    ) -> Result<SearchResponse, L1SearchError> {
        let t0 = Instant::now();
        let top_k = params.top_k.max(1);
        let q_idents = extract_query_identifiers(&params.query);
        let has_identifiers = !q_idents.is_empty();

        if self.entries.is_empty() || params.query.trim().is_empty() {
            return Ok(SearchResponse {
                hits: Vec::new(),
                live_candidate_count: 0,
                has_identifiers,
                should_fallback_to_l2: true,
                timings: SearchTimings::default(),
            });
        }

        let num_slots = self.entries.len() as u32;
        let mut non_live_ids = Vec::new();
        let mut live_slots: Vec<LiveMemoryRef> = Vec::new();
        let mut df_map: HashMap<u64, u32> = HashMap::new();
        let mut max_w_map: HashMap<u64, u8> = HashMap::new();

        for (idx, rec) in self.entries.iter().enumerate() {
            let slot_id = idx as u32;
            match rec.admit(slot_id, now_secs) {
                Some(live_ref) => {
                    if let Some(ref hard_scope) = params.hard_scope_tag
                        && !rec.scope_tag.eq_ignore_ascii_case(hard_scope)
                    {
                        non_live_ids.push(slot_id);
                        continue;
                    }
                    live_slots.push(live_ref);
                    for &(th, w) in &rec.sparse_terms {
                        *df_map.entry(th).or_insert(0) += 1;
                        max_w_map
                            .entry(th)
                            .and_modify(|m| *m = (*m).max(w))
                            .or_insert(w);
                    }
                }
                None => non_live_ids.push(slot_id),
            }
        }

        if live_slots.is_empty() {
            return Ok(SearchResponse {
                hits: Vec::new(),
                live_candidate_count: 0,
                has_identifiers,
                should_fallback_to_l2: true,
                timings: SearchTimings {
                    stage1_us: t0.elapsed().as_micros() as u64,
                    stage2_us: 0,
                    stage3_us: 0,
                    total_us: t0.elapsed().as_micros() as u64,
                },
            });
        }

        let base_dummy_tb = [0xFFu8; 1];
        let bitset_bytes = encode_tombstone_bitset(num_slots, &non_live_ids)?;
        let pack_id_hash = self.pack_id_hash();
        let overlay = OverlayTombstones::new(
            pack_id_hash,
            vec![
                PackGenLayer {
                    gen_id: 0,
                    num_docs: 1,
                    pack_tombstones: Some(CheckedSlice::new(&base_dummy_tb)),
                },
                PackGenLayer {
                    gen_id: L0_MEMORY_GEN_ID,
                    num_docs: num_slots,
                    pack_tombstones: Some(CheckedSlice::new(&bitset_bytes)),
                },
            ],
            None,
        )?;

        let total_live = live_slots.len() as u32;
        let q_ident_hashes: Vec<u64> = q_idents.iter().map(|s| xxh3_64(s.as_bytes())).collect();
        let q_sparse = tokenize_sparse_query(&params.query, |h| {
            df_map
                .get(&h)
                .map_or(64, |&df| compute_idf_weight_u16(total_live.max(64), df))
        });
        let theoretical_max_sp: u64 = q_sparse
            .iter()
            .map(|&(h, qw)| u64::from(qw) * u64::from(max_w_map.get(&h).copied().unwrap_or(128)))
            .sum();
        let q_dense_f32 = encode_text_dense_f32(&params.query, usize::from(self.dense_dim));
        let weights = FusionWeightsQ16::select(has_identifiers);
        let stage1_us = t0.elapsed().as_micros() as u64;
        let t1 = Instant::now();

        let mut scored: Vec<SearchHit> = Vec::with_capacity(live_slots.len());
        for live_mem in &live_slots {
            let slot_id = live_mem.slot_id();
            let Some(live_doc) = overlay.admit(DocRef {
                gen_id: L0_MEMORY_GEN_ID,
                local_doc_id: slot_id,
            }) else {
                continue;
            };
            let rec = &self.entries[slot_id as usize];

            let s_id = if q_ident_hashes.is_empty() {
                ScoreQ16::ZERO
            } else {
                let mut acc = 0u64;
                for &qh in &q_ident_hashes {
                    if let Ok(pos) = rec.ident_hashes.binary_search_by_key(&qh, |&(h, _)| h) {
                        acc += if rec.ident_hashes[pos].1 {
                            u64::from(ScoreQ16::MAX_RAW)
                        } else {
                            SUFFIX_MATCH_WEIGHT_Q16
                        };
                    }
                }
                ScoreQ16::new_clamped((acc / (q_ident_hashes.len() as u64)) as u32)
            };

            let mut raw_sp = 0u64;
            for &(qh, qw) in &q_sparse {
                if let Ok(pos) = rec.sparse_terms.binary_search_by_key(&qh, |&(h, _)| h) {
                    raw_sp += u64::from(qw) * u64::from(rec.sparse_terms[pos].1);
                }
            }
            let s_sp = normalize_sparse_q16(raw_sp, theoretical_max_sp);
            let s_dense = score_sq4_doc_q16(&q_dense_f32, &rec.sq4_vec);

            if s_id.raw() == 0 && s_sp.raw() == 0 && s_dense.raw() < 8_192 {
                continue;
            }

            let scope_matches_pref = params
                .preferred_scope_tag
                .as_ref()
                .is_some_and(|p| !p.is_empty() && rec.scope_tag.eq_ignore_ascii_case(p));
            let s_fresh = effective_memory_freshness_q16(
                live_mem.decay_q16(),
                rec.hit_count,
                scope_matches_pref,
            );

            let fused = fuse_scores_q16(weights, s_dense, s_sp, s_id, s_fresh);
            let envelope_q16 = 32_768u64 + (u64::from(live_mem.decay_q16().raw()) >> 1);
            let decayed_raw = ((u64::from(fused.raw()) * envelope_q16) >> 16) as u32;
            let priority_bonus = if s_id.raw() >= 32_768 || s_sp.raw() >= 32_768 {
                4_096
            } else {
                0
            };
            let score_q16 = ScoreQ16::new_clamped(decayed_raw.saturating_add(priority_bonus));

            let updated_epoch_days =
                ((rec.last_reinforced_secs / 86_400).min(u64::from(u16::MAX))) as u16;
            let doc_key_hash = canonicalize_url_key_hash(&rec.url);
            let breadcrumb = if rec.pinned {
                format!("L0-Memory[pinned,hits={}]", rec.hit_count)
            } else {
                format!("L0-Memory[hits={}]", rec.hit_count)
            };

            scored.push(SearchHit {
                pack_id_hash,
                doc: live_doc,
                doc_key_hash,
                score_q16,
                dense_q16: s_dense,
                sparse_q16: s_sp,
                ident_q16: s_id,
                fresh_q16: s_fresh,
                meta: DecodedDocMeta {
                    url: rec.url.clone(),
                    anchor: rec.anchor.clone(),
                    title: rec.title.clone(),
                    breadcrumb,
                    doc_type: rec.doc_type.clone(),
                    scope_tag: rec.scope_tag.clone(),
                    scope_tag_id: u16::from(!rec.scope_tag.is_empty()),
                    updated_epoch_days,
                    doc_key_hash,
                },
                body: Some(rec.body.clone()),
            });
        }

        let stage2_us = t1.elapsed().as_micros() as u64;
        let t2 = Instant::now();

        scored.sort_by(|a, b| {
            b.score_q16
                .raw()
                .cmp(&a.score_q16.raw())
                .then_with(|| a.doc.get().local_doc_id.cmp(&b.doc.get().local_doc_id))
        });
        let candidate_count = scored.len();
        scored.truncate(top_k);

        let fallback = if let Some(first) = scored.first() {
            should_fallback_to_l2(
                candidate_count,
                first.dense_q16,
                first.sparse_q16,
                first.ident_q16,
            )
        } else {
            true
        };

        let stage3_us = t2.elapsed().as_micros() as u64;
        Ok(SearchResponse {
            hits: scored,
            live_candidate_count: candidate_count,
            has_identifiers,
            should_fallback_to_l2: fallback,
            timings: SearchTimings {
                stage1_us,
                stage2_us,
                stage3_us,
                total_us: t0.elapsed().as_micros() as u64,
            },
        })
    }

    /// Promotes all live L0 memory entries matching `opts` (`pinned` or `hit_count >= min_hits`)
    /// into a verified, 64-byte-aligned `.srk` v1 binary (`base.srk` when `generation_id == 0`,
    /// or `delta-NNNN.srk` when `generation_id >= 1`).
    pub fn build_promoted_srk(
        &self,
        opts: &MemoryPromoteOptions,
        now_secs: u64,
    ) -> Result<PromotedSrkArtifact, SmemError> {
        let mut eligible: Vec<(u32, &MemoryRecord)> = Vec::new();
        for (idx, rec) in self.entries.iter().enumerate() {
            let slot_id = idx as u32;
            if rec.is_promotable(now_secs, opts.min_hits, opts.include_unpinned) {
                eligible.push((slot_id, rec));
            }
        }
        if eligible.is_empty() {
            return Err(SmemError::NothingToPromote);
        }

        let num_docs = eligible.len() as u32;
        let dense_dim = usize::from(opts.dense_dim);

        let tb_payload = encode_tombstone_bitset(num_docs, &[])?;
        let mut coarse_payload = Vec::new();
        let mut fine_payload = Vec::new();
        let mut ident_texts_owned = Vec::with_capacity(eligible.len());
        let mut meta_inputs = Vec::with_capacity(eligible.len());
        let mut body_owned = Vec::with_capacity(eligible.len());
        let mut promoted_slot_ids = Vec::with_capacity(eligible.len());
        let mut promoted_keys = Vec::with_capacity(eligible.len());

        for (slot_id, rec) in &eligible {
            promoted_slot_ids.push(*slot_id);
            promoted_keys.push(rec.mem_key_hash);

            let feature_text = format!(
                "{}\n{}\n{}\n{}",
                rec.title, rec.raw_symbol, rec.url, rec.body
            );
            let unit_vec = encode_text_dense_f32(&feature_text, dense_dim);
            match opts.dense_quant {
                DenseQuant::Binary1b => {
                    coarse_payload.extend_from_slice(&pack_binary1b_from_f32(&unit_vec));
                }
                DenseQuant::RaBitQ => {
                    coarse_payload.extend_from_slice(&encode_rabitq_doc(&unit_vec));
                }
                DenseQuant::Sq4 => {
                    coarse_payload.extend_from_slice(&encode_sq4_doc(&unit_vec));
                }
                DenseQuant::Sq8 => {
                    for q in quantize_query_i8(&unit_vec) {
                        coarse_payload.push(q as u8);
                    }
                }
            }
            if opts.has_fine_dense {
                fine_payload.extend_from_slice(&encode_sq4_doc(&unit_vec));
            }

            ident_texts_owned.push(format!("{} {} {}", rec.raw_symbol, rec.title, rec.body));

            let scope = if rec.scope_tag.is_empty() {
                opts.default_scope_tag.clone()
            } else {
                rec.scope_tag.clone()
            };
            let updated_epoch_days =
                ((rec.last_reinforced_secs / 86_400).min(u64::from(u16::MAX))) as u16;
            meta_inputs.push(DocMetaInput {
                url: rec.url.clone(),
                anchor: rec.anchor.clone(),
                title: rec.title.clone(),
                breadcrumb: format!("Promoted-L0[hits={}]", rec.hit_count),
                doc_type: rec.doc_type.clone(),
                updated_epoch_days,
                scope_tag: scope,
            });
            body_owned.push(rec.body.clone());
        }

        let bm25f_fields: Vec<DocSparseFields<'_>> = eligible
            .iter()
            .zip(meta_inputs.iter())
            .map(|((_, rec), meta)| DocSparseFields {
                title: &rec.title,
                anchor: &rec.raw_symbol,
                breadcrumb: &meta.breadcrumb,
                body: &rec.body,
            })
            .collect();
        let sparse_docs = tokenize_bm25f_corpus(&bm25f_fields);

        let sparse_payload = build_sparse_section(&sparse_docs);
        let sparse_vocab = if sparse_payload.len() >= 8 {
            u64::from(u32::from_le_bytes([
                sparse_payload[4],
                sparse_payload[5],
                sparse_payload[6],
                sparse_payload[7],
            ]))
        } else {
            0
        };
        let ident_refs: Vec<&str> = ident_texts_owned.iter().map(String::as_str).collect();
        let (ident_elem_count, ident_payload) = build_ident_section(&ident_refs);
        let meta_payload = build_metadata_section(&meta_inputs);
        let body_refs: Vec<&str> = body_owned.iter().map(String::as_str).collect();
        let body_payload = build_body_section(&body_refs);

        let mut flag_bits = SrkFlags::UNIT_NORM_DENSE | SrkFlags::HAS_BODY_CHUNKS;
        if opts.has_fine_dense {
            flag_bits |= SrkFlags::HAS_FINE_DENSE;
        }
        if opts.generation_id > 0 {
            flag_bits |= SrkFlags::IS_DELTA;
        }
        let flags = SrkFlags::from_bits(flag_bits).unwrap_or(SrkFlags::EMPTY);

        let mut sections = vec![
            SrkSectionInput {
                kind: SectionKind::TombstoneBitset,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: tb_payload,
            },
            SrkSectionInput {
                kind: SectionKind::DenseCoarse,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: coarse_payload,
            },
            SrkSectionInput {
                kind: SectionKind::SparseInverted,
                flags: 0,
                elem_count: sparse_vocab,
                payload: sparse_payload,
            },
            SrkSectionInput {
                kind: SectionKind::IdentifierInverted,
                flags: 0,
                elem_count: ident_elem_count,
                payload: ident_payload,
            },
            SrkSectionInput {
                kind: SectionKind::CompactMetadata,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: meta_payload,
            },
            SrkSectionInput {
                kind: SectionKind::BodyChunks,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: body_payload,
            },
        ];
        if opts.has_fine_dense {
            sections.push(SrkSectionInput {
                kind: SectionKind::DenseFine,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: fine_payload,
            });
        }

        let pack_meta = SrkPackMeta {
            flags,
            num_docs,
            dense_dim: opts.dense_dim,
            dense_quant: opts.dense_quant,
            model_id_hash: opts.model_id_hash,
            generation_id: opts.generation_id,
            pack_id_hash: opts.pack_id_hash,
        };
        let srk_bytes = SrkBuilder::build_pack(&pack_meta, sections)?;

        Ok(PromotedSrkArtifact {
            srk_bytes,
            promoted_slot_ids,
            promoted_keys,
            num_docs,
            generation_id: opts.generation_id,
            pack_id_hash: opts.pack_id_hash,
        })
    }
}

/// Merges an L0 working-memory [`SearchResponse`] with an L1 `.srk` [`SearchResponse`].
///
/// - When an L0 working-memory hit and an L1 `.srk` hit share the exact same `(url, anchor)`,
///   the L0 working-memory entry supersedes the static L1 chunk so live findings/errata win.
/// - Enforces `max_per_url` and `top_k` deterministically in Q0.16 descending order.
#[must_use]
pub fn merge_l0_and_l1_responses(
    l0: SearchResponse,
    l1: SearchResponse,
    top_k: usize,
    max_per_url: usize,
) -> SearchResponse {
    if l0.hits.is_empty() {
        return l1;
    }
    if l1.hits.is_empty() {
        let mut out = l0;
        out.hits.truncate(top_k.max(1));
        return out;
    }

    let cap_k = top_k.max(1);
    let cap_url = max_per_url.max(1);

    let l0_exact_keys: Vec<(String, String)> = l0
        .hits
        .iter()
        .map(|h| (h.meta.url.to_ascii_lowercase(), h.meta.anchor.clone()))
        .collect();

    let mut combined: Vec<SearchHit> = Vec::with_capacity(l0.hits.len() + l1.hits.len());
    combined.extend(l0.hits);
    for h in l1.hits {
        let k = (h.meta.url.to_ascii_lowercase(), h.meta.anchor.clone());
        if !l0_exact_keys.contains(&k) {
            combined.push(h);
        }
    }

    combined.sort_by(|a, b| {
        b.score_q16
            .raw()
            .cmp(&a.score_q16.raw())
            .then_with(|| b.doc.get().gen_id.cmp(&a.doc.get().gen_id))
            .then_with(|| a.pack_id_hash.cmp(&b.pack_id_hash))
            .then_with(|| a.doc.get().local_doc_id.cmp(&b.doc.get().local_doc_id))
    });

    let mut url_counts: HashMap<u64, usize> = HashMap::new();
    let mut final_hits = Vec::with_capacity(cap_k);
    for h in combined {
        let cnt = url_counts.entry(h.doc_key_hash).or_insert(0);
        if *cnt >= cap_url {
            continue;
        }
        *cnt += 1;
        final_hits.push(h);
        if final_hits.len() >= cap_k {
            break;
        }
    }

    let live_candidate_count = l0
        .live_candidate_count
        .saturating_add(l1.live_candidate_count);
    let should_fallback = l0.should_fallback_to_l2 && l1.should_fallback_to_l2;

    SearchResponse {
        hits: final_hits,
        live_candidate_count,
        has_identifiers: l0.has_identifiers || l1.has_identifiers,
        should_fallback_to_l2: should_fallback,
        timings: SearchTimings {
            stage1_us: l0.timings.stage1_us.saturating_add(l1.timings.stage1_us),
            stage2_us: l0.timings.stage2_us.saturating_add(l1.timings.stage2_us),
            stage3_us: l0.timings.stage3_us.saturating_add(l1.timings.stage3_us),
            total_us: l0.timings.total_us.saturating_add(l1.timings.total_us),
        },
    }
}

fn truncate_str_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn write_u16_str(buf: &mut Vec<u8>, s: &str) {
    let trimmed = truncate_str_bytes(s, u16::MAX as usize);
    let bytes = trimmed.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn write_u32_str(buf: &mut Vec<u8>, s: &str) {
    let trimmed = truncate_str_bytes(s, MAX_MEMORY_BODY_BYTES);
    let bytes = trimmed.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn read_u16_str(
    cs: CheckedSlice<'_>,
    cursor: &mut u64,
    slot_id: u32,
    field: &'static str,
) -> Result<String, SmemError> {
    let len = u64::from(cs.read_u16_le(*cursor)?);
    *cursor += 2;
    let sub = cs.subslice(*cursor, len)?;
    *cursor += len;
    core::str::from_utf8(sub.as_bytes())
        .map(ToOwned::to_owned)
        .map_err(|_| SmemError::InvalidUtf8 { slot_id, field })
}

fn read_u32_str(
    cs: CheckedSlice<'_>,
    cursor: &mut u64,
    slot_id: u32,
    field: &'static str,
) -> Result<String, SmemError> {
    let len = u64::from(cs.read_u32_le(*cursor)?);
    *cursor += 4;
    let sub = cs.subslice(*cursor, len)?;
    *cursor += len;
    core::str::from_utf8(sub.as_bytes())
        .map(ToOwned::to_owned)
        .map_err(|_| SmemError::InvalidUtf8 { slot_id, field })
}

// ============================================================================
// Unit & Property Tests
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use crate::compaction::build_upsert_tombstones;
    use crate::l1_engine::{PackMount, SearchKernels, search_packs_with_kernels};
    use crate::srk_format::SrkView;
    use crate::tombstone::TombstoneFileView;

    #[test]
    fn smem_roundtrip_tamper_detection_ttl_expiry_and_katakana_search() {
        let mut store = L0MemoryStore::new("seark-workspace");
        let t0 = 1_700_000_000u64;

        let u1 = store.upsert(
            MemoryEntryInput {
                key: "seark_core::l0_memory::L0MemoryStore::upsert".to_owned(),
                anchor: String::new(),
                title: "L0MemoryStore::upsert reinforces hit_count".to_owned(),
                body: "Upserting the same memory key increments hit_count and refreshes TTL decay."
                    .to_owned(),
                scope_tag: "seark".to_owned(),
                doc_type: "finding".to_owned(),
                ttl_secs: Some(3600),
                pinned: false,
            },
            t0,
        );
        assert!(!u1.was_updated);
        assert_eq!(u1.hit_count, 1);

        let u1b = store.upsert(
            MemoryEntryInput {
                key: "seark_core::l0_memory::L0MemoryStore::upsert".to_owned(),
                anchor: String::new(),
                title: "L0MemoryStore::upsert reinforces hit_count".to_owned(),
                body: "Upserting the same memory key increments hit_count and refreshes TTL decay."
                    .to_owned(),
                scope_tag: "seark".to_owned(),
                doc_type: "finding".to_owned(),
                ttl_secs: Some(3600),
                pinned: false,
            },
            t0 + 120,
        );
        assert!(u1b.was_updated);
        assert_eq!(u1b.hit_count, 2);

        store.upsert(
            MemoryEntryInput {
                key: "https://doc.rust-lang.org/std/vec/struct.Vec.html".to_owned(),
                anchor: "method.retain".to_owned(),
                title: "Vec::retain capacity invariant".to_owned(),
                body: "Vec::retain filters elements in place without shrinking allocated capacity."
                    .to_owned(),
                scope_tag: "rust-std".to_owned(),
                doc_type: "invariant".to_owned(),
                ttl_secs: Some(60),
                pinned: true,
            },
            t0,
        );

        let bytes = store.to_smem_bytes();
        let mut tampered = bytes.clone();
        tampered[72] ^= 0xFF;
        assert!(L0MemoryStore::from_smem_bytes(&tampered).is_err());

        let loaded = L0MemoryStore::from_smem_bytes(&bytes).unwrap();
        assert_eq!(loaded.entries().len(), 2);

        let resp_ja = loaded
            .search(
                &SearchParams {
                    query: "メモリストアのヒットカウント".to_owned(),
                    top_k: 5,
                    max_per_url: 2,
                    now_epoch_days: 20_000,
                    hard_scope_tag: None,
                    preferred_scope_tag: None,
                },
                t0 + 200,
            )
            .unwrap();
        assert!(!resp_ja.hits.is_empty());
        assert!(is_l0_memory_hit(&resp_ja.hits[0]));
        assert!(resp_ja.hits[0].meta.title.contains("L0MemoryStore::upsert"));

        let stats_after = loaded.stats(t0 + 5_000);
        assert_eq!(stats_after.live_entries, 1);
        assert_eq!(stats_after.pinned_entries, 1);
        assert_eq!(stats_after.expired_entries, 1);

        let resp_expired = loaded
            .search(
                &SearchParams {
                    query: "L0MemoryStore::upsert".to_owned(),
                    top_k: 5,
                    max_per_url: 2,
                    now_epoch_days: 20_000,
                    hard_scope_tag: None,
                    preferred_scope_tag: None,
                },
                t0 + 5_000,
            )
            .unwrap();
        assert!(
            resp_expired
                .hits
                .iter()
                .all(|h| !h.meta.title.contains("L0MemoryStore::upsert"))
        );
    }

    #[test]
    fn promote_l0_memories_to_srk_delta_and_upsert_tombstones() {
        let pack_id_hash = xxh3_64(b"rust-std");
        let model_id_hash = xxh3_64(b"seark-m1-featurehash-v1");
        let t0 = 1_700_000_000u64;

        let mut base_mem = L0MemoryStore::new("base-seed");
        base_mem.upsert(
            MemoryEntryInput {
                key: "https://doc.rust-lang.org/std/vec/struct.Vec.html".to_owned(),
                anchor: "method.retain".to_owned(),
                title: "std::vec::Vec::retain (old note)".to_owned(),
                body: "Old unverified note about Vec::retain.".to_owned(),
                scope_tag: "rust-std".to_owned(),
                doc_type: "method".to_owned(),
                ttl_secs: Some(3600),
                pinned: true,
            },
            t0,
        );
        let base_art = base_mem
            .build_promoted_srk(
                &MemoryPromoteOptions {
                    pack_id_hash,
                    model_id_hash,
                    generation_id: 0,
                    ..MemoryPromoteOptions::default()
                },
                t0,
            )
            .unwrap();

        let mut delta_mem = L0MemoryStore::new("session-findings");
        delta_mem.upsert(
            MemoryEntryInput {
                key: "https://doc.rust-lang.org/std/vec/struct.Vec.html".to_owned(),
                anchor: "method.retain".to_owned(),
                title: "std::vec::Vec::retain (verified invariant)".to_owned(),
                body:
                    "Verified: Vec::retain preserves capacity and drops non-matching items in O(n)."
                        .to_owned(),
                scope_tag: "rust-std".to_owned(),
                doc_type: "method".to_owned(),
                ttl_secs: Some(3600),
                pinned: true,
            },
            t0 + 100,
        );
        delta_mem.upsert(
            MemoryEntryInput {
                key: "https://doc.rust-lang.org/std/collections/struct.HashMap.html".to_owned(),
                anchor: "method.entry".to_owned(),
                title: "std::collections::HashMap::entry".to_owned(),
                body:
                    "Gets the given key's corresponding entry in the map for in-place manipulation."
                        .to_owned(),
                scope_tag: "rust-std".to_owned(),
                doc_type: "method".to_owned(),
                ttl_secs: Some(3600),
                pinned: true,
            },
            t0 + 100,
        );
        let delta_art = delta_mem
            .build_promoted_srk(
                &MemoryPromoteOptions {
                    pack_id_hash,
                    model_id_hash,
                    generation_id: 1,
                    ..MemoryPromoteOptions::default()
                },
                t0 + 100,
            )
            .unwrap();
        assert_eq!(delta_art.num_docs, 2);

        let uncompacted_mount = PackMount::new(
            SrkView::parse(&base_art.srk_bytes).unwrap(),
            vec![SrkView::parse(&delta_art.srk_bytes).unwrap()],
            None,
        )
        .unwrap();
        let tb_bytes = build_upsert_tombstones(&uncompacted_mount, 1).unwrap();
        let final_mount = PackMount::new(
            SrkView::parse(&base_art.srk_bytes).unwrap(),
            vec![SrkView::parse(&delta_art.srk_bytes).unwrap()],
            Some(TombstoneFileView::parse(&tb_bytes).unwrap()),
        )
        .unwrap();
        assert_eq!(final_mount.tombstones.stats().live_docs, 2);
        assert_eq!(final_mount.tombstones.stats().deleted_docs, 1);

        let hits = search_packs_with_kernels(
            &[final_mount],
            &SearchParams {
                query: "ベクタのリテイン".to_owned(),
                top_k: 5,
                max_per_url: 2,
                now_epoch_days: 20_000,
                hard_scope_tag: None,
                preferred_scope_tag: None,
            },
            SearchKernels::default(),
        )
        .unwrap();
        assert!(!hits.hits.is_empty());
        assert_eq!(
            hits.hits[0].meta.title,
            "std::vec::Vec::retain (verified invariant)"
        );
    }
}

// ============================================================================
// Kani Formal Verification Harnesses — Proof Obligation P8 (L0 Memory Decay & Bounds)
// ============================================================================
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn prove_p8a_ttl_decay_bounds_and_expired_never_admitted() {
        let slot_id: u32 = kani::any();
        let deleted: bool = kani::any();
        let pinned: bool = kani::any();
        let now_secs: u64 = kani::any();
        let last_secs: u64 = kani::any();
        let ttl_secs: u32 = kani::any();

        if deleted {
            assert!(
                admit_live_memory_slot(slot_id, true, pinned, now_secs, last_secs, ttl_secs)
                    .is_none()
            );
        } else if pinned {
            let w = admit_live_memory_slot(slot_id, false, true, now_secs, last_secs, ttl_secs)
                .unwrap();
            assert_eq!(w.slot_id(), slot_id);
            assert_eq!(w.decay_q16(), ScoreQ16::ONE);
        } else if ttl_secs == 0 || now_secs.saturating_sub(last_secs) >= u64::from(ttl_secs) {
            assert!(
                admit_live_memory_slot(slot_id, false, false, now_secs, last_secs, ttl_secs)
                    .is_none()
            );
        }

        let t0: u8 = kani::any();
        let t1: u8 = kani::any();
        let t2: u8 = kani::any();
        let ttl6: u8 = kani::any();
        kani::assume(t0 <= 63 && t1 <= t2 && t2 <= 63 && ttl6 <= 63);

        let d1 = compute_ttl_decay_q16(u64::from(t1), u64::from(t0), u32::from(ttl6), false);
        let d2 = compute_ttl_decay_q16(u64::from(t2), u64::from(t0), u32::from(ttl6), false);
        assert!(d1.raw() <= ScoreQ16::MAX_RAW);
        assert!(d2.raw() <= ScoreQ16::MAX_RAW);
        assert!(d2.raw() <= d1.raw());

        let adm1 = admit_live_memory_slot(
            7,
            false,
            false,
            u64::from(t1),
            u64::from(t0),
            u32::from(ttl6),
        );
        if ttl6 == 0 || u64::from(t1).saturating_sub(u64::from(t0)) >= u64::from(ttl6) {
            assert!(adm1.is_none());
            assert_eq!(d1.raw(), 0);
        } else {
            let w = adm1.unwrap();
            assert!(w.decay_q16().raw() >= 1 && w.decay_q16().raw() <= ScoreQ16::MAX_RAW);
        }
    }

    #[kani::proof]
    fn prove_p8b_smem_header_validation_never_panics_and_enforces_bounds() {
        let hdr: [u8; 64] = kani::any();
        let actual_len: u64 = kani::any();

        if let Ok(parsed) = validate_smem_header_raw(&hdr, actual_len) {
            assert_eq!(parsed.version, SMEM_VERSION);
            assert!(parsed.dense_dim >= 64 && parsed.dense_dim <= 4096);
            assert_eq!(parsed.dense_dim & 63, 0);
            assert!(parsed.entry_count <= SMEM_MAX_ENTRIES);
            assert!(parsed.file_byte_len >= SMEM_MIN_FILE_LEN);
            assert_eq!(parsed.file_byte_len, actual_len);
            assert_eq!(
                SMEM_HEADER_LEN + parsed.payload_byte_len + SMEM_FOOTER_LEN,
                parsed.file_byte_len
            );
        }
    }
}
