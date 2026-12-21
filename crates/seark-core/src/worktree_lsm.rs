// SPDX-License-Identifier: MIT OR Apache-2.0
//! Verified 3-Tier Live Worktree LSM Indexer Core (`.swst` v1 / `SRKWST\0\0`),
//! Multi-Language Symbol/Heading Source Chunker, Complement Tombstone Synthesis,
//! Lossless Post-Compaction Gap-Free Remapping, and Kani Proof Obligation **P9**
//! (`#![forbid(unsafe_code)]`, `std`-only).

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use crate::checked_slice::{CheckedSlice, SliceBoundsError};
use crate::hash::{blake3_hash, crc32c, xxh3_64};
use crate::rabitq::{encode_rabitq_doc, encode_sq4_doc};
use crate::section_codec::{
    DocMetaInput, DocSparseFields, build_body_section, build_ident_section, build_metadata_section,
    build_sparse_section, encode_text_dense_f32, pack_binary1b_from_f32, tokenize_bm25f_corpus,
};
use crate::srk_format::{DenseQuant, SRK_MAX_DOCS, SectionKind, SrkFlags, SrkVerifyError};
use crate::srk_writer::{SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset};
use crate::tombstone::{TombstoneError, TombstoneFileBuilder};

/// `.swst` v1 fixed 8-byte header magic (`Seark Worktree State`).
pub const SWST_MAGIC: [u8; 8] = *b"SRKWST\0\0";
/// `.swst` binary format version (`1`).
pub const SWST_VERSION: u16 = 1;
/// `.swst` fixed header byte length (`64` bytes).
pub const SWST_HEADER_LEN: u64 = 64;
/// `.swst` trailing BLAKE3 digest byte length (`32` bytes).
pub const SWST_FOOTER_LEN: u64 = 32;
/// Minimum valid `.swst` byte length (`96` bytes: header + BLAKE3 footer).
pub const SWST_MIN_FILE_LEN: u64 = SWST_HEADER_LEN + SWST_FOOTER_LEN;
/// Byte length of each fixed generation-capacity record (`gen_id: u16`, `reserved: u16`, `num_docs: u32`).
pub const SWST_GEN_RECORD_LEN: u64 = 8;
/// Fixed header prefix byte length of each variable-length `WorktreeFileEntry` record (`64` bytes + UTF-8 path).
pub const SWST_FILE_ENTRY_FIXED_LEN: u64 = 64;
/// Maximum tracked files permitted in a single `.swst` worktree manifest.
pub const SWST_MAX_FILES: u32 = 262_144;
/// Maximum active `.srk` generations tracked in a single `.swst` manifest prior to compaction.
pub const SWST_MAX_GENS: u16 = 4_096;
/// Maximum relative UTF-8 path byte length in `.swst`.
pub const SWST_MAX_PATH_BYTES: usize = 4_096;
/// Canonical URL scheme prefix distinguishing live worktree Tier-1 code chunks from remote docs and L0 `.smem`.
pub const WORKSPACE_URL_PREFIX: &str = "seark://workspace/";
/// Default dense embedding dimension for live worktree `.srk` generations (`512`, matching `rust-std` & `seark`).
pub const WORKTREE_DEFAULT_DENSE_DIM: u16 = 512;
/// Default soft character cap per symbol/heading code chunk (`1,600` chars).
pub const WORKTREE_MAX_CHUNK_CHARS: usize = 1_600;
/// Minimum character floor below which file preambles (`use` / license headers) or adjacent constants coalesce (`240` chars).
pub const WORKTREE_MIN_COALESCE_CHARS: usize = 240;

/// Returns `true` if `url` identifies a live Tier-1 workspace code chunk (`seark://workspace/...`).
#[inline]
#[must_use]
pub fn is_workspace_code_url(url: &str) -> bool {
    url.starts_with(WORKSPACE_URL_PREFIX)
}

/// Parsed 64-byte `.swst` v1 header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwstHeader {
    pub version: u16,
    pub gen_count: u16,
    pub file_count: u32,
    pub pack_id_hash: u64,
    pub sync_seq: u64,
    pub payload_byte_len: u64,
    pub file_byte_len: u64,
    pub tombstone_seq: u64,
}

/// Verification and structural invariant errors for `.swst` worktree state manifests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwstError {
    TooShort {
        actual: u64,
    },
    BadMagic,
    UnsupportedVersion(u16),
    TooManyGenerations(u16),
    TooManyFiles(u32),
    NonZeroReserved,
    LengthMismatch {
        header_len: u64,
        actual_len: u64,
    },
    PayloadLayoutMismatch {
        payload_byte_len: u64,
        file_byte_len: u64,
        min_gen_bytes: u64,
    },
    FooterBlake3Mismatch,
    Bounds(SliceBoundsError),
    NonAscendingGeneration {
        prev: Option<u16>,
        current: u16,
    },
    InvalidGenerationDocCount {
        gen_id: u16,
        num_docs: u32,
    },
    EntryCrcMismatch {
        index: u32,
        expected: u32,
        actual: u32,
    },
    InvalidRelativePath {
        index: u32,
    },
    DuplicateFilePath {
        rel_path: String,
    },
    UnknownGenerationRef {
        rel_path: String,
        gen_id: u16,
    },
    InvalidDocSpan {
        rel_path: String,
        gen_id: u16,
        doc_start: u32,
        doc_count: u32,
        gen_num_docs: u32,
    },
    OverlappingDocSpan {
        rel_path: String,
        gen_id: u16,
        doc_id: u32,
    },
    TrailingPayloadBytes {
        consumed: u64,
        payload_byte_len: u64,
    },
    Tombstone(TombstoneError),
}

impl fmt::Display for SwstError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { actual } => {
                write!(f, ".swst file too short: {actual} bytes (min 96)")
            }
            Self::BadMagic => write!(f, "invalid .swst magic (expected SRKWST\\0\\0)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .swst version {v} (expected 1)"),
            Self::TooManyGenerations(g) => {
                write!(
                    f,
                    ".swst gen_count {g} exceeds SWST_MAX_GENS ({SWST_MAX_GENS})"
                )
            }
            Self::TooManyFiles(n) => {
                write!(
                    f,
                    ".swst file_count {n} exceeds SWST_MAX_FILES ({SWST_MAX_FILES})"
                )
            }
            Self::NonZeroReserved => write!(f, ".swst header/record reserved bytes must be zero"),
            Self::LengthMismatch {
                header_len,
                actual_len,
            } => write!(
                f,
                ".swst length mismatch: header declares {header_len}, actual {actual_len}"
            ),
            Self::PayloadLayoutMismatch {
                payload_byte_len,
                file_byte_len,
                min_gen_bytes,
            } => write!(
                f,
                ".swst payload layout mismatch: payload={payload_byte_len}, file={file_byte_len}, min_gen_bytes={min_gen_bytes}"
            ),
            Self::FooterBlake3Mismatch => write!(f, ".swst trailing BLAKE3 digest mismatch"),
            Self::Bounds(e) => write!(f, ".swst slice bounds error: {e}"),
            Self::NonAscendingGeneration { prev, current } => write!(
                f,
                ".swst generation IDs must be strictly ascending: prev={prev:?}, current={current}"
            ),
            Self::InvalidGenerationDocCount { gen_id, num_docs } => write!(
                f,
                ".swst generation {gen_id} has invalid num_docs={num_docs}"
            ),
            Self::EntryCrcMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                ".swst file entry {index} CRC32C mismatch: expected {expected:#010x}, got {actual:#010x}"
            ),
            Self::InvalidRelativePath { index } => {
                write!(
                    f,
                    ".swst file entry {index} contains an unsafe or non-UTF8 path"
                )
            }
            Self::DuplicateFilePath { rel_path } => {
                write!(f, ".swst duplicate file entry for '{rel_path}'")
            }
            Self::UnknownGenerationRef { rel_path, gen_id } => write!(
                f,
                ".swst file '{rel_path}' references undeclared generation {gen_id}"
            ),
            Self::InvalidDocSpan {
                rel_path,
                gen_id,
                doc_start,
                doc_count,
                gen_num_docs,
            } => write!(
                f,
                ".swst file '{rel_path}' span [{doc_start}, +{doc_count}) exceeds gen {gen_id} capacity {gen_num_docs}"
            ),
            Self::OverlappingDocSpan {
                rel_path,
                gen_id,
                doc_id,
            } => write!(
                f,
                ".swst file '{rel_path}' overlaps already-claimed doc ({gen_id}, {doc_id})"
            ),
            Self::TrailingPayloadBytes {
                consumed,
                payload_byte_len,
            } => write!(
                f,
                ".swst unconsumed trailing payload bytes: consumed {consumed} of {payload_byte_len}"
            ),
            Self::Tombstone(e) => write!(f, ".swst tombstone synthesis error: {e}"),
        }
    }
}

impl std::error::Error for SwstError {}

impl From<SliceBoundsError> for SwstError {
    fn from(value: SliceBoundsError) -> Self {
        Self::Bounds(value)
    }
}

impl From<TombstoneError> for SwstError {
    fn from(value: TombstoneError) -> Self {
        Self::Tombstone(value)
    }
}

/// Pure stack/bitmask validator for a raw 64-byte `.swst` v1 header against `actual_file_len`
/// with checked arithmetic and zero `memcmp`/multiplication loops (**Proof Obligation P9b**).
pub const fn validate_swst_header_raw(
    hdr_bytes: &[u8; 64],
    actual_file_len: u64,
) -> Result<SwstHeader, SwstError> {
    if actual_file_len < SWST_MIN_FILE_LEN {
        return Err(SwstError::TooShort {
            actual: actual_file_len,
        });
    }
    if hdr_bytes[0] != b'S'
        || hdr_bytes[1] != b'R'
        || hdr_bytes[2] != b'K'
        || hdr_bytes[3] != b'W'
        || hdr_bytes[4] != b'S'
        || hdr_bytes[5] != b'T'
        || hdr_bytes[6] != 0
        || hdr_bytes[7] != 0
    {
        return Err(SwstError::BadMagic);
    }
    let version = u16::from_le_bytes([hdr_bytes[0x08], hdr_bytes[0x09]]);
    if version != SWST_VERSION {
        return Err(SwstError::UnsupportedVersion(version));
    }
    let gen_count = u16::from_le_bytes([hdr_bytes[0x0A], hdr_bytes[0x0B]]);
    if gen_count > SWST_MAX_GENS {
        return Err(SwstError::TooManyGenerations(gen_count));
    }
    let file_count = u32::from_le_bytes([
        hdr_bytes[0x0C],
        hdr_bytes[0x0D],
        hdr_bytes[0x0E],
        hdr_bytes[0x0F],
    ]);
    if file_count > SWST_MAX_FILES {
        return Err(SwstError::TooManyFiles(file_count));
    }
    let reserved_or = hdr_bytes[0x38]
        | hdr_bytes[0x39]
        | hdr_bytes[0x3A]
        | hdr_bytes[0x3B]
        | hdr_bytes[0x3C]
        | hdr_bytes[0x3D]
        | hdr_bytes[0x3E]
        | hdr_bytes[0x3F];
    if reserved_or != 0 {
        return Err(SwstError::NonZeroReserved);
    }

    let pack_id_hash = u64::from_le_bytes([
        hdr_bytes[0x10],
        hdr_bytes[0x11],
        hdr_bytes[0x12],
        hdr_bytes[0x13],
        hdr_bytes[0x14],
        hdr_bytes[0x15],
        hdr_bytes[0x16],
        hdr_bytes[0x17],
    ]);
    let sync_seq = u64::from_le_bytes([
        hdr_bytes[0x18],
        hdr_bytes[0x19],
        hdr_bytes[0x1A],
        hdr_bytes[0x1B],
        hdr_bytes[0x1C],
        hdr_bytes[0x1D],
        hdr_bytes[0x1E],
        hdr_bytes[0x1F],
    ]);
    let payload_byte_len = u64::from_le_bytes([
        hdr_bytes[0x20],
        hdr_bytes[0x21],
        hdr_bytes[0x22],
        hdr_bytes[0x23],
        hdr_bytes[0x24],
        hdr_bytes[0x25],
        hdr_bytes[0x26],
        hdr_bytes[0x27],
    ]);
    let file_byte_len = u64::from_le_bytes([
        hdr_bytes[0x28],
        hdr_bytes[0x29],
        hdr_bytes[0x2A],
        hdr_bytes[0x2B],
        hdr_bytes[0x2C],
        hdr_bytes[0x2D],
        hdr_bytes[0x2E],
        hdr_bytes[0x2F],
    ]);
    let tombstone_seq = u64::from_le_bytes([
        hdr_bytes[0x30],
        hdr_bytes[0x31],
        hdr_bytes[0x32],
        hdr_bytes[0x33],
        hdr_bytes[0x34],
        hdr_bytes[0x35],
        hdr_bytes[0x36],
        hdr_bytes[0x37],
    ]);

    if file_byte_len != actual_file_len {
        return Err(SwstError::LengthMismatch {
            header_len: file_byte_len,
            actual_len: actual_file_len,
        });
    }

    // `SWST_GEN_RECORD_LEN == 8` -> exact shift avoids 64-bit multiplier SAT gates in CBMC.
    let min_gen_bytes = (gen_count as u64) << 3;
    let expected_file_len = match SWST_HEADER_LEN.checked_add(payload_byte_len) {
        Some(v) => v.checked_add(SWST_FOOTER_LEN),
        None => None,
    };
    let layout_ok = match expected_file_len {
        Some(exp) => payload_byte_len >= min_gen_bytes && exp == file_byte_len,
        None => false,
    };
    if !layout_ok {
        return Err(SwstError::PayloadLayoutMismatch {
            payload_byte_len,
            file_byte_len,
            min_gen_bytes,
        });
    }

    Ok(SwstHeader {
        version,
        gen_count,
        file_count,
        pack_id_hash,
        sync_seq,
        payload_byte_len,
        file_byte_len,
        tombstone_seq,
    })
}

/// Validates that `rel_path` is a normalized, traversal-free relative POSIX workspace path.
pub fn is_safe_worktree_rel_path(rel_path: &str) -> bool {
    if rel_path.is_empty()
        || rel_path.len() > SWST_MAX_PATH_BYTES
        || rel_path.starts_with('/')
        || rel_path.ends_with('/')
        || rel_path.contains('\\')
        || rel_path.contains('\0')
    {
        return false;
    }
    for seg in rel_path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
    }
    true
}

/// Tracked live worktree file record mapping a normalized relative file path to its contiguous
/// chunk span `[doc_start, doc_start + doc_count)` inside `.srk` generation `gen_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorktreeFileEntry {
    pub rel_path: String,
    pub mtime_secs: u64,
    pub byte_len: u64,
    pub blake3: [u8; 32],
    pub gen_id: u16,
    pub doc_start: u32,
    pub doc_count: u32,
}

/// Contiguous live chunk span `(gen_id, doc_start, doc_count)` used by the verified P9a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveDocSpan {
    pub file_tag: u32,
    pub gen_id: u16,
    pub doc_start: u32,
    pub doc_count: u32,
}

/// Post-compaction remapped contiguous chunk span in `generation_id = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemappedDocSpan {
    pub file_tag: u32,
    pub new_doc_start: u32,
    pub doc_count: u32,
}

/// Verified arithmetic summary returned by [`compute_complement_and_remap_kernel`] (**P9a**).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComplementRemapKernelOut {
    pub total_docs: u64,
    pub live_docs: u64,
    pub deleted_docs: u64,
    /// Per-generation sorted deleted local document IDs matching `generations` index-for-index.
    pub per_gen_deleted: Vec<Vec<u32>>,
    /// Gap-free remapped `gen_id = 0` spans ordered identically to `compact_pack_mount` (`dedup_latest_url_anchor: false`).
    pub remapped_spans: Vec<RemappedDocSpan>,
}

/// Stack-only failure reason returned by [`validate_and_remap_sorted_spans_kernel`]
/// before formatting into [`SwstError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanKernelReject {
    NonAscendingGeneration {
        prev: Option<u16>,
        current: u16,
    },
    InvalidGenerationDocCount {
        gen_id: u16,
        num_docs: u32,
    },
    NonSortedSpanOrder,
    UnknownGenerationRef {
        file_tag: u32,
        gen_id: u16,
    },
    InvalidDocSpan {
        file_tag: u32,
        gen_id: u16,
        doc_start: u32,
        doc_count: u32,
        gen_num_docs: u32,
    },
    OverlappingDocSpan {
        file_tag: u32,
        gen_id: u16,
        doc_id: u32,
    },
}

/// Returns `true` iff `(gen_id, doc_id)` falls inside any span of `ordered_spans` (**P9a**).
#[inline]
#[must_use]
pub const fn is_doc_in_sorted_live_spans(
    ordered_spans: &[LiveDocSpan],
    gen_id: u16,
    doc_id: u32,
) -> bool {
    let mut i = 0usize;
    while i < ordered_spans.len() {
        let sp = ordered_spans[i];
        if sp.gen_id == gen_id
            && let Some(end) = sp.doc_start.checked_add(sp.doc_count)
            && doc_id >= sp.doc_start
            && doc_id < end
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Zero-allocation stack kernel validating generation capacities, pairwise disjointness of
/// `(gen_id ASC, doc_start ASC)`-sorted live spans, document count conservation
/// `(total_docs, live_docs, deleted_docs)`, and gap-free post-compaction `gen_id = 0`
/// remapping (**Proof Obligation P9a**).
pub fn validate_and_remap_sorted_spans_kernel(
    generations: &[(u16, u32)],
    ordered_spans: &[LiveDocSpan],
    remapped_out: &mut [RemappedDocSpan],
) -> Result<(u64, u64, u64), SpanKernelReject> {
    let mut prev_gen: Option<u16> = None;
    let mut total_docs = 0u64;
    let mut g_idx = 0usize;
    while g_idx < generations.len() {
        let (gen_id, num_docs) = generations[g_idx];
        if let Some(p) = prev_gen
            && gen_id <= p
        {
            return Err(SpanKernelReject::NonAscendingGeneration {
                prev: prev_gen,
                current: gen_id,
            });
        }
        if num_docs == 0 || num_docs > SRK_MAX_DOCS {
            return Err(SpanKernelReject::InvalidGenerationDocCount { gen_id, num_docs });
        }
        prev_gen = Some(gen_id);
        total_docs = total_docs.saturating_add(num_docs as u64);
        g_idx += 1;
    }

    let mut running_live = 0u32;
    let mut idx = 0usize;
    while idx < ordered_spans.len() {
        let sp = ordered_spans[idx];
        if idx > 0 {
            let prev = ordered_spans[idx - 1];
            if prev.gen_id > sp.gen_id
                || (prev.gen_id == sp.gen_id && prev.doc_start > sp.doc_start)
            {
                return Err(SpanKernelReject::NonSortedSpanOrder);
            }
        }

        let mut found_cap: Option<u32> = None;
        let mut scan_g = 0usize;
        while scan_g < generations.len() {
            if generations[scan_g].0 == sp.gen_id {
                found_cap = Some(generations[scan_g].1);
                break;
            }
            scan_g += 1;
        }
        let Some(gen_cap) = found_cap else {
            return Err(SpanKernelReject::UnknownGenerationRef {
                file_tag: sp.file_tag,
                gen_id: sp.gen_id,
            });
        };

        let end_opt = sp.doc_start.checked_add(sp.doc_count);
        let span_valid = match end_opt {
            Some(end) => sp.doc_count > 0 && end <= gen_cap,
            None => false,
        };
        if !span_valid {
            return Err(SpanKernelReject::InvalidDocSpan {
                file_tag: sp.file_tag,
                gen_id: sp.gen_id,
                doc_start: sp.doc_start,
                doc_count: sp.doc_count,
                gen_num_docs: gen_cap,
            });
        }

        if idx > 0 {
            let prev = ordered_spans[idx - 1];
            if prev.gen_id == sp.gen_id && prev.doc_start + prev.doc_count > sp.doc_start {
                return Err(SpanKernelReject::OverlappingDocSpan {
                    file_tag: sp.file_tag,
                    gen_id: sp.gen_id,
                    doc_id: sp.doc_start,
                });
            }
        }

        if idx < remapped_out.len() {
            remapped_out[idx] = RemappedDocSpan {
                file_tag: sp.file_tag,
                new_doc_start: running_live,
                doc_count: sp.doc_count,
            };
        }
        running_live = running_live.saturating_add(sp.doc_count);
        idx += 1;
    }

    let live_docs = running_live as u64;
    let deleted_docs = total_docs.saturating_sub(live_docs);
    Ok((total_docs, live_docs, deleted_docs))
}

/// Pure arithmetic kernel computing complement tombstones across active generations and
/// the exact post-compaction `(gen_id = 0, new_doc_start)` layout (**Proof Obligation P9a**).
///
/// Preconditions validated:
/// - `generations` `(gen_id, num_docs)` has strictly ascending `gen_id` and `0 < num_docs <= SRK_MAX_DOCS`.
/// - Every `LiveDocSpan` references an existing `gen_id`, has `doc_count > 0`,
///   `doc_start + doc_count <= num_docs`, and is pairwise disjoint from all other live spans.
pub fn compute_complement_and_remap_kernel(
    generations: &[(u16, u32)],
    live_spans: &[LiveDocSpan],
) -> Result<ComplementRemapKernelOut, SwstError> {
    // Sort live spans by `(gen_id ASC, doc_start ASC)` — identical to `compact_pack_mount` scan order!
    let mut ordered: Vec<LiveDocSpan> = live_spans.to_vec();
    ordered.sort_by(|a, b| {
        a.gen_id
            .cmp(&b.gen_id)
            .then_with(|| a.doc_start.cmp(&b.doc_start))
    });

    let mut remapped_spans = vec![
        RemappedDocSpan {
            file_tag: 0,
            new_doc_start: 0,
            doc_count: 0,
        };
        ordered.len()
    ];

    let (total_docs, live_docs, deleted_docs) =
        validate_and_remap_sorted_spans_kernel(generations, &ordered, &mut remapped_spans)
            .map_err(|rej| match rej {
                SpanKernelReject::NonAscendingGeneration { prev, current } => {
                    SwstError::NonAscendingGeneration { prev, current }
                }
                SpanKernelReject::InvalidGenerationDocCount { gen_id, num_docs } => {
                    SwstError::InvalidGenerationDocCount { gen_id, num_docs }
                }
                SpanKernelReject::NonSortedSpanOrder => SwstError::NonAscendingGeneration {
                    prev: None,
                    current: 0,
                },
                SpanKernelReject::UnknownGenerationRef { file_tag, gen_id } => {
                    SwstError::UnknownGenerationRef {
                        rel_path: format!("tag:{file_tag}"),
                        gen_id,
                    }
                }
                SpanKernelReject::InvalidDocSpan {
                    file_tag,
                    gen_id,
                    doc_start,
                    doc_count,
                    gen_num_docs,
                } => SwstError::InvalidDocSpan {
                    rel_path: format!("tag:{file_tag}"),
                    gen_id,
                    doc_start,
                    doc_count,
                    gen_num_docs,
                },
                SpanKernelReject::OverlappingDocSpan {
                    file_tag,
                    gen_id,
                    doc_id,
                } => SwstError::OverlappingDocSpan {
                    rel_path: format!("tag:{file_tag}"),
                    gen_id,
                    doc_id,
                },
            })?;

    // Build complement deleted IDs per generation using gap traversal (O(total_deleted + |ordered|)).
    let mut per_gen_deleted = Vec::with_capacity(generations.len());
    let mut span_cursor = 0usize;

    for &(gen_id, num_docs) in generations {
        let mut del_for_gen = Vec::new();
        let mut pos = 0u32;
        while span_cursor < ordered.len() && ordered[span_cursor].gen_id == gen_id {
            let sp = ordered[span_cursor];
            while pos < sp.doc_start {
                del_for_gen.push(pos);
                pos += 1;
            }
            pos = sp.doc_start + sp.doc_count;
            span_cursor += 1;
        }
        while pos < num_docs {
            del_for_gen.push(pos);
            pos += 1;
        }
        per_gen_deleted.push(del_for_gen);
    }

    Ok(ComplementRemapKernelOut {
        total_docs,
        live_docs,
        deleted_docs,
        per_gen_deleted,
        remapped_spans,
    })
}

/// Authoritative in-memory state of a Tier-1 Live Git Worktree LSM pack (`.swst` v1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorktreeManifest {
    pub pack_id_hash: u64,
    pub sync_seq: u64,
    pub tombstone_seq: u64,
    /// Active `.srk` generations (`gen_id -> num_docs`), always containing `0` when non-empty.
    pub generations: BTreeMap<u16, u32>,
    /// Live indexed files keyed by normalized relative path (`crates/seark-core/src/lib.rs`).
    pub files: BTreeMap<String, WorktreeFileEntry>,
}

impl WorktreeManifest {
    /// Creates an empty manifest for `pack_id_hash`.
    #[must_use]
    pub fn new(pack_id_hash: u64) -> Self {
        Self {
            pack_id_hash,
            sync_seq: 0,
            tombstone_seq: 0,
            generations: BTreeMap::new(),
            files: BTreeMap::new(),
        }
    }

    /// Total physical chunks across all mounted active `.srk` generations (`live + deleted`).
    #[must_use]
    pub fn total_physical_docs(&self) -> u64 {
        self.generations
            .values()
            .fold(0u64, |acc, &n| acc.saturating_add(u64::from(n)))
    }

    /// Total live chunks mapped by currently existing worktree files.
    #[must_use]
    pub fn total_live_docs(&self) -> u64 {
        self.files
            .values()
            .fold(0u64, |acc, f| acc.saturating_add(u64::from(f.doc_count)))
    }

    /// Total superseded/deleted physical chunks awaiting 15% compaction.
    #[must_use]
    pub fn total_deleted_docs(&self) -> u64 {
        self.total_physical_docs()
            .saturating_sub(self.total_live_docs())
    }

    /// Highest currently active `.srk` `generation_id` (`0` if only `base.srk` exists).
    #[must_use]
    pub fn max_generation_id(&self) -> u16 {
        self.generations.keys().next_back().copied().unwrap_or(0)
    }

    /// Synthesizes a verified `tombstones.bin` payload covering the exact complement of
    /// `self.files` across `self.generations` (**P9a**).
    pub fn build_complement_tombstones_bytes(&self, seq: u64) -> Result<Vec<u8>, SwstError> {
        let gens: Vec<(u16, u32)> = self.generations.iter().map(|(&g, &n)| (g, n)).collect();
        let spans: Vec<LiveDocSpan> = self
            .files
            .values()
            .enumerate()
            .map(|(i, f)| LiveDocSpan {
                file_tag: i as u32,
                gen_id: f.gen_id,
                doc_start: f.doc_start,
                doc_count: f.doc_count,
            })
            .collect();

        let kernel = compute_complement_and_remap_kernel(&gens, &spans)?;
        let mut builder = TombstoneFileBuilder::new(self.pack_id_hash, seq);
        for ((gen_id, num_docs), del_ids) in gens.iter().zip(kernel.per_gen_deleted.iter()) {
            builder.add_generation(*gen_id, *num_docs, del_ids)?;
        }
        Ok(builder.build()?)
    }

    /// Remaps all live `WorktreeFileEntry` records in place after `compact_pack_mount`
    /// (`CompactionOptions { dedup_latest_url_anchor: false }`) collapses active generations
    /// into a fresh `generation_id = 0` `base.srk` (**P9a**).
    ///
    /// Returns the exact `new_base_num_docs` so callers can assert 1-to-1 equality with
    /// `CompactionStats::new_base_docs`.
    pub fn remap_after_compaction(&mut self) -> Result<u32, SwstError> {
        let gens: Vec<(u16, u32)> = self.generations.iter().map(|(&g, &n)| (g, n)).collect();
        let keys: Vec<String> = self.files.keys().cloned().collect();
        let spans: Vec<LiveDocSpan> = keys
            .iter()
            .enumerate()
            .map(|(idx, k)| {
                let f = &self.files[k];
                LiveDocSpan {
                    file_tag: idx as u32,
                    gen_id: f.gen_id,
                    doc_start: f.doc_start,
                    doc_count: f.doc_count,
                }
            })
            .collect();

        let kernel = compute_complement_and_remap_kernel(&gens, &spans)?;
        for rem in &kernel.remapped_spans {
            let key = &keys[rem.file_tag as usize];
            if let Some(entry) = self.files.get_mut(key) {
                entry.gen_id = 0;
                entry.doc_start = rem.new_doc_start;
                entry.doc_count = rem.doc_count;
            }
        }

        let new_base_docs =
            u32::try_from(kernel.live_docs).map_err(|_| SwstError::TooManyFiles(u32::MAX))?;
        self.generations.clear();
        if new_base_docs > 0 {
            self.generations.insert(0, new_base_docs);
        }
        self.tombstone_seq = 0;
        Ok(new_base_docs)
    }

    /// Serializes this manifest into a cryptographically integrity-checked `.swst` v1 binary
    /// (`64B SRKWST\0\0 header + gen records + CRC32C file records + 32B BLAKE3 footer`).
    pub fn to_swst_bytes(&self) -> Result<Vec<u8>, SwstError> {
        if self.generations.len() > usize::from(SWST_MAX_GENS) {
            return Err(SwstError::TooManyGenerations(u16::MAX));
        }
        if self.files.len() > (SWST_MAX_FILES as usize) {
            return Err(SwstError::TooManyFiles(u32::MAX));
        }

        let mut payload = Vec::with_capacity(
            self.generations.len() * (SWST_GEN_RECORD_LEN as usize) + self.files.len() * 96,
        );

        for (&gen_id, &num_docs) in &self.generations {
            if num_docs == 0 || num_docs > SRK_MAX_DOCS {
                return Err(SwstError::InvalidGenerationDocCount { gen_id, num_docs });
            }
            payload.extend_from_slice(&gen_id.to_le_bytes());
            payload.extend_from_slice(&0u16.to_le_bytes());
            payload.extend_from_slice(&num_docs.to_le_bytes());
        }

        for (idx, entry) in self.files.values().enumerate() {
            if !is_safe_worktree_rel_path(&entry.rel_path) {
                return Err(SwstError::InvalidRelativePath { index: idx as u32 });
            }
            let path_bytes = entry.rel_path.as_bytes();
            let path_len_u16 = u16::try_from(path_bytes.len())
                .map_err(|_| SwstError::InvalidRelativePath { index: idx as u32 })?;

            let mut rec_body = Vec::with_capacity(60 + path_bytes.len());
            rec_body.extend_from_slice(&entry.mtime_secs.to_le_bytes());
            rec_body.extend_from_slice(&entry.byte_len.to_le_bytes());
            rec_body.extend_from_slice(&entry.blake3);
            rec_body.extend_from_slice(&entry.gen_id.to_le_bytes());
            rec_body.extend_from_slice(&path_len_u16.to_le_bytes());
            rec_body.extend_from_slice(&entry.doc_start.to_le_bytes());
            rec_body.extend_from_slice(&entry.doc_count.to_le_bytes());
            rec_body.extend_from_slice(path_bytes);

            let crc = crc32c(&rec_body);
            payload.extend_from_slice(&crc.to_le_bytes());
            payload.extend_from_slice(&rec_body);
        }

        let payload_byte_len = payload.len() as u64;
        let file_byte_len = SWST_HEADER_LEN + payload_byte_len + SWST_FOOTER_LEN;
        let gen_count = self.generations.len() as u16;
        let file_count = self.files.len() as u32;

        let mut out = Vec::with_capacity(file_byte_len as usize);
        out.extend_from_slice(&SWST_MAGIC);
        out.extend_from_slice(&SWST_VERSION.to_le_bytes());
        out.extend_from_slice(&gen_count.to_le_bytes());
        out.extend_from_slice(&file_count.to_le_bytes());
        out.extend_from_slice(&self.pack_id_hash.to_le_bytes());
        out.extend_from_slice(&self.sync_seq.to_le_bytes());
        out.extend_from_slice(&payload_byte_len.to_le_bytes());
        out.extend_from_slice(&file_byte_len.to_le_bytes());
        out.extend_from_slice(&self.tombstone_seq.to_le_bytes());
        out.extend_from_slice(&[0u8; 8]);
        out.extend_from_slice(&payload);

        let digest = blake3_hash(&out);
        out.extend_from_slice(&digest);
        Ok(out)
    }

    /// Parses and cryptographically verifies (`BLAKE3` footer + per-entry `CRC32C` + P9a/P9b bounds)
    /// a `.swst` v1 manifest from raw bytes.
    pub fn from_swst_bytes(raw: &[u8]) -> Result<Self, SwstError> {
        let actual_len = raw.len() as u64;
        if actual_len < SWST_MIN_FILE_LEN {
            return Err(SwstError::TooShort { actual: actual_len });
        }
        let slice = CheckedSlice::new(raw);
        let hdr_arr = slice.read_array::<64>(0)?;
        let hdr = validate_swst_header_raw(&hdr_arr, actual_len)?;

        let body_len = actual_len - SWST_FOOTER_LEN;
        let body_slice = slice.subslice(0, body_len)?;
        let expected_b3 = slice.read_array::<32>(body_len)?;
        if blake3_hash(body_slice.as_bytes()) != expected_b3 {
            return Err(SwstError::FooterBlake3Mismatch);
        }

        let payload = slice.subslice(SWST_HEADER_LEN, hdr.payload_byte_len)?;
        let mut cursor = 0u64;
        let mut generations = BTreeMap::new();
        let mut prev_gen: Option<u16> = None;

        for _ in 0..hdr.gen_count {
            let gen_id = payload.read_u16_le(cursor)?;
            let reserved = payload.read_u16_le(cursor + 2)?;
            let num_docs = payload.read_u32_le(cursor + 4)?;
            cursor += SWST_GEN_RECORD_LEN;

            if reserved != 0 {
                return Err(SwstError::NonZeroReserved);
            }
            if let Some(p) = prev_gen
                && gen_id <= p
            {
                return Err(SwstError::NonAscendingGeneration {
                    prev: prev_gen,
                    current: gen_id,
                });
            }
            if num_docs == 0 || num_docs > SRK_MAX_DOCS {
                return Err(SwstError::InvalidGenerationDocCount { gen_id, num_docs });
            }
            prev_gen = Some(gen_id);
            generations.insert(gen_id, num_docs);
        }

        let mut files = BTreeMap::new();
        let mut spans = Vec::with_capacity(hdr.file_count as usize);

        for idx in 0..hdr.file_count {
            let expected_crc = payload.read_u32_le(cursor)?;
            let mtime_secs = payload.read_u64_le(cursor + 4)?;
            let byte_len = payload.read_u64_le(cursor + 12)?;
            let b3 = payload.read_array::<32>(cursor + 20)?;
            let gen_id = payload.read_u16_le(cursor + 52)?;
            let path_len = payload.read_u16_le(cursor + 54)?;
            let doc_start = payload.read_u32_le(cursor + 56)?;
            let doc_count = payload.read_u32_le(cursor + 60)?;

            let total_rec_len = SWST_FILE_ENTRY_FIXED_LEN + u64::from(path_len);
            let crc_target = payload.subslice(cursor + 4, total_rec_len - 4)?;
            let actual_crc = crc32c(crc_target.as_bytes());
            if actual_crc != expected_crc {
                return Err(SwstError::EntryCrcMismatch {
                    index: idx,
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }

            let path_slice =
                payload.subslice(cursor + SWST_FILE_ENTRY_FIXED_LEN, u64::from(path_len))?;
            cursor += total_rec_len;

            let Ok(rel_path_str) = core::str::from_utf8(path_slice.as_bytes()) else {
                return Err(SwstError::InvalidRelativePath { index: idx });
            };
            if !is_safe_worktree_rel_path(rel_path_str) {
                return Err(SwstError::InvalidRelativePath { index: idx });
            }
            if files.contains_key(rel_path_str) {
                return Err(SwstError::DuplicateFilePath {
                    rel_path: rel_path_str.to_owned(),
                });
            }

            spans.push(LiveDocSpan {
                file_tag: idx,
                gen_id,
                doc_start,
                doc_count,
            });
            files.insert(
                rel_path_str.to_owned(),
                WorktreeFileEntry {
                    rel_path: rel_path_str.to_owned(),
                    mtime_secs,
                    byte_len,
                    blake3: b3,
                    gen_id,
                    doc_start,
                    doc_count,
                },
            );
        }

        if cursor != hdr.payload_byte_len {
            return Err(SwstError::TrailingPayloadBytes {
                consumed: cursor,
                payload_byte_len: hdr.payload_byte_len,
            });
        }

        // Verify P9a span bounds and non-overlap invariant across all loaded file records!
        let gen_vec: Vec<(u16, u32)> = generations.iter().map(|(&g, &n)| (g, n)).collect();
        let _ = compute_complement_and_remap_kernel(&gen_vec, &spans)?;

        Ok(Self {
            pack_id_hash: hdr.pack_id_hash,
            sync_seq: hdr.sync_seq,
            tombstone_seq: hdr.tombstone_seq,
            generations,
            files,
        })
    }
}

/// Stat probe observed on disk for incremental worktree diffing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskFileStat {
    pub rel_path: String,
    pub mtime_secs: u64,
    pub byte_len: u64,
}

/// Action required for a file discovered during incremental worktree scanning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileSyncDisposition {
    /// `(mtime_secs, byte_len)` matched `.swst` exactly — skip reading file bytes!
    FastSkipStatUnchanged,
    /// `(mtime_secs, byte_len)` changed (or new file) — read bytes and check `BLAKE3`.
    NeedContentCheck,
}

/// Summary of worktree changes prior to reading candidate file contents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorktreeStatDiff {
    pub fast_unchanged: usize,
    pub candidates_to_read: Vec<DiskFileStat>,
    pub deleted_paths: Vec<String>,
}

/// Classifies scanned worktree file stats against `manifest` in O(N log N) without reading
/// unchanged source files on disk.
#[must_use]
pub fn classify_worktree_diff(
    manifest: &WorktreeManifest,
    scanned: &[DiskFileStat],
    force_hash_check: bool,
) -> WorktreeStatDiff {
    let mut seen_paths = BTreeSet::new();
    let mut fast_unchanged = 0usize;
    let mut candidates_to_read = Vec::new();

    for st in scanned {
        seen_paths.insert(st.rel_path.as_str());
        let disposition = match manifest.files.get(&st.rel_path) {
            Some(prev)
                if !force_hash_check
                    && prev.mtime_secs == st.mtime_secs
                    && prev.byte_len == st.byte_len =>
            {
                FileSyncDisposition::FastSkipStatUnchanged
            }
            _ => FileSyncDisposition::NeedContentCheck,
        };
        match disposition {
            FileSyncDisposition::FastSkipStatUnchanged => fast_unchanged += 1,
            FileSyncDisposition::NeedContentCheck => candidates_to_read.push(st.clone()),
        }
    }

    let deleted_paths: Vec<String> = manifest
        .files
        .keys()
        .filter(|k| !seen_paths.contains(k.as_str()))
        .cloned()
        .collect();

    WorktreeStatDiff {
        fast_unchanged,
        candidates_to_read,
        deleted_paths,
    }
}

/// Returns `true` if `rel_path` has a supported text/code extension or canonical build filename.
#[must_use]
pub fn is_indexable_source_path(rel_path: &str) -> bool {
    let file_name = rel_path.rsplit('/').next().unwrap_or(rel_path);
    if matches!(
        file_name,
        "Cargo.lock"
            | "flake.lock"
            | "package-lock.json"
            | "pnpm-lock.yaml"
            | "yarn.lock"
            | "uv.lock"
            | "poetry.lock"
            | "bun.lockb"
            | "bun.lock"
    ) {
        return false;
    }
    if matches!(
        file_name,
        "Makefile" | "Dockerfile" | "Justfile" | "CMakeLists.txt"
    ) {
        return true;
    }
    let Some((_, ext)) = file_name.rsplit_once('.') else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "rs" | "py"
            | "pyi"
            | "ts"
            | "tsx"
            | "js"
            | "jsx"
            | "mjs"
            | "cjs"
            | "go"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "cxx"
            | "hpp"
            | "hh"
            | "cu"
            | "cuh"
            | "zig"
            | "java"
            | "kt"
            | "swift"
            | "rb"
            | "lua"
            | "nix"
            | "sh"
            | "bash"
            | "zsh"
            | "toml"
            | "yaml"
            | "yml"
            | "sql"
            | "proto"
            | "graphql"
            | "css"
            | "html"
            | "md"
            | "mdx"
            | "txt"
            | "rst"
    )
}

/// Single symbol- or heading-aligned source chunk ready for `.srk` quantization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorktreeChunk {
    pub url: String,
    pub anchor: String,
    pub title: String,
    pub breadcrumb: String,
    pub doc_type: String,
    pub scope_tag: String,
    pub updated_epoch_days: u16,
    pub body_text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LangFamily {
    Rust,
    Python,
    TsJs,
    Go,
    CxxCuda,
    Markdown,
    ConfigOrGeneric,
}

fn detect_lang_family(rel_path: &str) -> LangFamily {
    let ext = rel_path
        .rsplit('/')
        .next()
        .unwrap_or(rel_path)
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "rs" => LangFamily::Rust,
        "py" | "pyi" => LangFamily::Python,
        "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => LangFamily::TsJs,
        "go" => LangFamily::Go,
        "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "hh" | "cu" | "cuh" | "zig" => {
            LangFamily::CxxCuda
        }
        "md" | "mdx" | "rst" => LangFamily::Markdown,
        _ => LangFamily::ConfigOrGeneric,
    }
}

/// Detects whether `line` opens a new semantic symbol or Markdown heading boundary,
/// returning `(symbol_name, doc_type)` when matched.
fn detect_symbol_boundary(lang: LangFamily, line: &str) -> Option<(String, &'static str)> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") {
        return None;
    }
    let indent = line.len() - trimmed.len();

    match lang {
        LangFamily::Markdown => {
            if let Some(rest) = trimmed.strip_prefix('#') {
                let title = rest.trim_start_matches('#').trim();
                if !title.is_empty() {
                    return Some((truncate_ident_label(title, 72), "section"));
                }
            }
            None
        }
        LangFamily::Rust => {
            // Allow top-level items (indent == 0) and 4-space `impl` methods (indent <= 4).
            if indent > 4 {
                return None;
            }
            let s = strip_rust_vis_and_qualifiers(trimmed);
            for (kw, kind) in [
                ("fn ", "fn"),
                ("struct ", "struct"),
                ("enum ", "enum"),
                ("trait ", "trait"),
                ("type ", "type"),
                ("mod ", "mod"),
                ("const ", "const"),
                ("static ", "const"),
            ] {
                if let Some(after) = s.strip_prefix(kw)
                    && let Some(name) = extract_leading_ident(after)
                {
                    if indent > 0 && kind == "const" {
                        return None;
                    }
                    return Some((name.to_owned(), kind));
                }
            }
            if indent == 0
                && let Some(after_impl) = s.strip_prefix("impl")
                && (after_impl.starts_with('<') || after_impl.starts_with(' '))
                && let Some(target) = extract_rust_impl_target(after_impl)
            {
                return Some((format!("impl {target}"), "impl"));
            }
            None
        }
        LangFamily::Python => {
            if indent > 4 {
                return None;
            }
            if let Some(after) = trimmed
                .strip_prefix("async def ")
                .or_else(|| trimmed.strip_prefix("def "))
                && let Some(name) = extract_leading_ident(after)
            {
                return Some((name.to_owned(), "fn"));
            }
            if indent == 0
                && let Some(after) = trimmed.strip_prefix("class ")
                && let Some(name) = extract_leading_ident(after)
            {
                return Some((name.to_owned(), "class"));
            }
            None
        }
        LangFamily::TsJs => {
            if indent > 2 {
                return None;
            }
            let s = trimmed
                .strip_prefix("export ")
                .unwrap_or(trimmed)
                .strip_prefix("default ")
                .unwrap_or(trimmed.strip_prefix("export ").unwrap_or(trimmed))
                .strip_prefix("async ")
                .unwrap_or(
                    trimmed
                        .strip_prefix("export ")
                        .map_or(trimmed, |r| r.strip_prefix("default ").unwrap_or(r)),
                );
            for (kw, kind) in [
                ("function ", "fn"),
                ("class ", "class"),
                ("interface ", "trait"),
                ("type ", "type"),
                ("enum ", "enum"),
            ] {
                if let Some(after) = s.strip_prefix(kw)
                    && let Some(name) = extract_leading_ident(after)
                {
                    return Some((name.to_owned(), kind));
                }
            }
            if trimmed.starts_with("export const ")
                && let Some(name) = extract_leading_ident(&trimmed["export const ".len()..])
            {
                return Some((name.to_owned(), "fn"));
            }
            None
        }
        LangFamily::Go => {
            if indent > 0 {
                return None;
            }
            if let Some(after) = trimmed.strip_prefix("func ") {
                let target = if after.starts_with('(') {
                    after.find(')').map_or("", |i| after[i + 1..].trim_start())
                } else {
                    after
                };
                if let Some(name) = extract_leading_ident(target) {
                    return Some((name.to_owned(), "fn"));
                }
            }
            if let Some(after) = trimmed.strip_prefix("type ")
                && let Some(name) = extract_leading_ident(after)
            {
                return Some((name.to_owned(), "struct"));
            }
            None
        }
        LangFamily::CxxCuda => {
            if indent > 0 {
                return None;
            }
            for (kw, kind) in [
                ("struct ", "struct"),
                ("class ", "class"),
                ("enum ", "enum"),
                ("namespace ", "mod"),
            ] {
                if let Some(after) = trimmed.strip_prefix(kw)
                    && let Some(name) = extract_leading_ident(after)
                {
                    return Some((name.to_owned(), kind));
                }
            }
            if (trimmed.contains("__global__")
                || trimmed.contains("__device__")
                || trimmed.contains('('))
                && !trimmed.starts_with('#')
                && !trimmed.ends_with(';')
                && let Some(paren_idx) = trimmed.find('(')
            {
                let before_paren = trimmed[..paren_idx].trim_end();
                if let Some(last_tok) = before_paren.split_whitespace().next_back() {
                    let clean = last_tok.trim_start_matches('*').trim_start_matches('&');
                    if let Some(name) = extract_leading_ident(clean)
                        && !matches!(name, "if" | "for" | "while" | "switch" | "return")
                    {
                        return Some((name.to_owned(), "fn"));
                    }
                }
            }
            None
        }
        LangFamily::ConfigOrGeneric => {
            if indent == 0 && trimmed.starts_with('[') && trimmed.ends_with(']') {
                let sec = trimmed.trim_matches(['[', ']']).trim();
                if !sec.is_empty() {
                    return Some((truncate_ident_label(sec, 64), "section"));
                }
            }
            None
        }
    }
}

fn strip_rust_vis_and_qualifiers(mut s: &str) -> &str {
    if let Some(after_pub) = s.strip_prefix("pub") {
        if let Some(rest) = after_pub.strip_prefix(' ') {
            s = rest.trim_start();
        } else if after_pub.starts_with('(')
            && let Some(close) = after_pub.find(')')
        {
            s = after_pub[close + 1..].trim_start();
        }
    }
    loop {
        if let Some(r) = s.strip_prefix("const ")
            && r.trim_start().starts_with("fn ")
        {
            s = r.trim_start();
            continue;
        }
        if let Some(r) = s.strip_prefix("async ") {
            s = r.trim_start();
            continue;
        }
        if let Some(r) = s.strip_prefix("unsafe ") {
            s = r.trim_start();
            continue;
        }
        if let Some(r) = s.strip_prefix("extern ") {
            let r = r.trim_start();
            if let Some(q) = r.strip_prefix('"')
                && let Some(end_q) = q.find('"')
            {
                s = q[end_q + 1..].trim_start();
                continue;
            }
            s = r;
            continue;
        }
        break;
    }
    s
}

fn extract_leading_ident(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let first = *bytes.first()?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut end = 1usize;
    while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
        end += 1;
    }
    Some(&s[..end])
}

fn extract_rust_impl_target(after_impl: &str) -> Option<String> {
    let mut s = after_impl.trim_start();
    if s.starts_with('<') {
        let mut depth = 0i32;
        let mut close_pos = None;
        for (idx, b) in s.bytes().enumerate() {
            if b == b'<' {
                depth += 1;
            } else if b == b'>' {
                depth -= 1;
                if depth == 0 {
                    close_pos = Some(idx);
                    break;
                }
            }
        }
        s = s.get(close_pos? + 1..)?.trim_start();
    }
    let head = s
        .split('{')
        .next()
        .unwrap_or(s)
        .split(" where ")
        .next()
        .unwrap_or(s)
        .trim();
    if head.is_empty() {
        None
    } else {
        Some(truncate_ident_label(head, 56))
    }
}

fn truncate_ident_label(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].trim_end().to_owned(),
        None => s.to_owned(),
    }
}

/// Chunks a UTF-8 workspace source file into symbol- or heading-aligned [`WorktreeChunk`]s
/// with exact `L<start>-L<end>` anchors and Katakana-searchable symbol titles.
#[must_use]
pub fn chunk_source_file(
    rel_path: &str,
    content: &str,
    scope_tag: &str,
    updated_epoch_days: u16,
    max_chunk_chars: usize,
) -> Vec<WorktreeChunk> {
    let trimmed_all = content.trim();
    if trimmed_all.is_empty() {
        return Vec::new();
    }
    let cap_chars = max_chunk_chars.max(256);
    let lang = detect_lang_family(rel_path);
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    struct RawBlock {
        symbol: String,
        doc_type: &'static str,
        start_line: usize,
        end_line: usize,
        text: String,
    }

    let mut raw_blocks: Vec<RawBlock> = Vec::new();
    let mut cur_symbol = String::from("module_header");
    let mut cur_kind: &'static str = if lang == LangFamily::Markdown {
        "section"
    } else {
        "code"
    };
    let mut cur_start_line = 1usize;
    let mut cur_buf = String::new();

    for (idx, &line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        if let Some((sym_name, sym_kind)) = detect_symbol_boundary(lang, line)
            && !cur_buf.trim().is_empty()
        {
            raw_blocks.push(RawBlock {
                symbol: cur_symbol,
                doc_type: cur_kind,
                start_line: cur_start_line,
                end_line: line_no - 1,
                text: cur_buf,
            });
            cur_symbol = sym_name;
            cur_kind = sym_kind;
            cur_start_line = line_no;
            cur_buf = String::new();
        } else if cur_buf.trim().is_empty()
            && let Some((sym_name, sym_kind)) = detect_symbol_boundary(lang, line)
        {
            cur_symbol = sym_name;
            cur_kind = sym_kind;
        }

        if !cur_buf.is_empty() {
            cur_buf.push('\n');
        }
        cur_buf.push_str(line);
    }
    if !cur_buf.trim().is_empty() {
        raw_blocks.push(RawBlock {
            symbol: cur_symbol,
            doc_type: cur_kind,
            start_line: cur_start_line,
            end_line: lines.len(),
            text: cur_buf,
        });
    }

    // Coalesce tiny `module_header` preambles (`use` / license comments) or adjacent 1-line constants
    // while strictly preserving distinct named `fn` / `struct` / `enum` / `trait` / `class` symbol chunks!
    let mut coalesced: Vec<RawBlock> = Vec::with_capacity(raw_blocks.len());
    for blk in raw_blocks {
        if let Some(prev) = coalesced.last_mut()
            && (prev.symbol == "module_header"
                || (prev.doc_type == "const" && blk.doc_type == "const"))
            && prev.text.len() < WORKTREE_MIN_COALESCE_CHARS
            && prev.text.len() + 1 + blk.text.len() <= cap_chars
        {
            prev.text.push('\n');
            prev.text.push_str(&blk.text);
            prev.end_line = blk.end_line;
            if prev.symbol == "module_header" && blk.symbol != "module_header" {
                prev.symbol = blk.symbol;
                prev.doc_type = blk.doc_type;
            }
            continue;
        }
        coalesced.push(blk);
    }

    // Split any oversized block (> cap_chars) cleanly along line boundaries.
    let url = format!("{WORKSPACE_URL_PREFIX}{rel_path}");
    let dir_prefix = rel_path.rsplit_once('/').map_or("root", |(d, _)| d);
    let mut chunks = Vec::with_capacity(coalesced.len());

    for blk in coalesced {
        if blk.text.chars().count() <= cap_chars {
            let anchor = format!("L{}-L{}", blk.start_line, blk.end_line);
            let title = if blk.symbol == "module_header" {
                rel_path.to_owned()
            } else {
                format!("{rel_path}::{}", blk.symbol)
            };
            chunks.push(WorktreeChunk {
                url: url.clone(),
                anchor: anchor.clone(),
                title,
                breadcrumb: format!("{dir_prefix} ({anchor})"),
                doc_type: blk.doc_type.to_owned(),
                scope_tag: scope_tag.to_owned(),
                updated_epoch_days,
                body_text: blk.text,
            });
        } else {
            let sub_lines: Vec<&str> = blk.text.lines().collect();
            let mut part_idx = 1usize;
            let mut sub_start_offset = 0usize;
            let mut sub_buf = String::new();
            let mut sub_chars = 0usize;

            for (off, &sl) in sub_lines.iter().enumerate() {
                let sl_chars = sl.chars().count() + 1;
                if !sub_buf.is_empty() && sub_chars + sl_chars > cap_chars {
                    let s_line = blk.start_line + sub_start_offset;
                    let e_line = blk.start_line + off.saturating_sub(1);
                    let anchor = format!("L{s_line}-L{e_line}");
                    let title = if blk.symbol == "module_header" {
                        format!("{rel_path} [part {part_idx}]")
                    } else if part_idx == 1 {
                        format!("{rel_path}::{}", blk.symbol)
                    } else {
                        format!("{rel_path}::{} [part {part_idx}]", blk.symbol)
                    };
                    chunks.push(WorktreeChunk {
                        url: url.clone(),
                        anchor: anchor.clone(),
                        title,
                        breadcrumb: format!("{dir_prefix} ({anchor})"),
                        doc_type: blk.doc_type.to_owned(),
                        scope_tag: scope_tag.to_owned(),
                        updated_epoch_days,
                        body_text: sub_buf,
                    });
                    part_idx += 1;
                    sub_start_offset = off;
                    sub_buf = String::new();
                    sub_chars = 0;
                }
                if !sub_buf.is_empty() {
                    sub_buf.push('\n');
                }
                sub_buf.push_str(sl);
                sub_chars += sl_chars;
            }
            if !sub_buf.trim().is_empty() {
                let s_line = blk.start_line + sub_start_offset;
                let e_line = blk.end_line;
                let anchor = format!("L{s_line}-L{e_line}");
                let title = if blk.symbol == "module_header" {
                    if part_idx == 1 {
                        rel_path.to_owned()
                    } else {
                        format!("{rel_path} [part {part_idx}]")
                    }
                } else if part_idx == 1 {
                    format!("{rel_path}::{}", blk.symbol)
                } else {
                    format!("{rel_path}::{} [part {part_idx}]", blk.symbol)
                };
                chunks.push(WorktreeChunk {
                    url: url.clone(),
                    anchor: anchor.clone(),
                    title,
                    breadcrumb: format!("{dir_prefix} ({anchor})"),
                    doc_type: blk.doc_type.to_owned(),
                    scope_tag: scope_tag.to_owned(),
                    updated_epoch_days,
                    body_text: sub_buf,
                });
            }
        }
    }

    chunks
}

/// Options controlling `.srk` v1 generation construction for a live worktree pack.
#[derive(Clone, Debug)]
pub struct WorktreeSrkBuildOptions {
    pub pack_id_hash: u64,
    pub model_id_hash: u64,
    pub generation_id: u16,
    pub dense_dim: u16,
    pub dense_quant: DenseQuant,
    pub has_fine_dense: bool,
}

impl Default for WorktreeSrkBuildOptions {
    fn default() -> Self {
        Self {
            pack_id_hash: xxh3_64(b"ws-default"),
            model_id_hash: xxh3_64(b"seark-m1-featurehash-v1"),
            generation_id: 0,
            dense_dim: WORKTREE_DEFAULT_DENSE_DIM,
            dense_quant: DenseQuant::RaBitQ,
            has_fine_dense: true,
        }
    }
}

/// Builds a verified `full_text` `.srk` v1 generation (`base.srk` when `generation_id == 0`,
/// `delta-NNNN.srk` with `IS_DELTA` when `generation_id >= 1`) from `chunks`.
pub fn build_worktree_srk_generation(
    chunks: &[WorktreeChunk],
    opts: &WorktreeSrkBuildOptions,
) -> Result<Vec<u8>, SrkVerifyError> {
    let num_docs = u32::try_from(chunks.len()).unwrap_or(u32::MAX);
    if num_docs == 0 || num_docs > SRK_MAX_DOCS {
        return Err(SrkVerifyError::InvalidNumDocs(num_docs));
    }
    let dim_usize = usize::from(opts.dense_dim);
    let coarse_stride = match opts.dense_quant {
        DenseQuant::RaBitQ => 4 + dim_usize / 8,
        DenseQuant::Binary1b => dim_usize / 8,
        _ => return Err(SrkVerifyError::InvalidDenseDim(opts.dense_dim)),
    };

    let mut coarse = Vec::with_capacity(chunks.len() * coarse_stride);
    let mut fine = if opts.has_fine_dense {
        Vec::with_capacity(chunks.len() * (4 + dim_usize / 2))
    } else {
        Vec::new()
    };
    let mut bm25f_fields = Vec::with_capacity(chunks.len());
    let mut ident_texts = Vec::with_capacity(chunks.len());
    let mut metas = Vec::with_capacity(chunks.len());

    for c in chunks {
        let indexable = format!("{} {} {}", c.title, c.breadcrumb, c.body_text);
        let emb = encode_text_dense_f32(&indexable, dim_usize);
        match opts.dense_quant {
            DenseQuant::RaBitQ => coarse.extend_from_slice(&encode_rabitq_doc(&emb)),
            DenseQuant::Binary1b => coarse.extend_from_slice(&pack_binary1b_from_f32(&emb)),
            _ => unreachable!(),
        }
        if opts.has_fine_dense {
            fine.extend_from_slice(&encode_sq4_doc(&emb));
        }
        bm25f_fields.push(DocSparseFields {
            title: &c.title,
            anchor: &c.anchor,
            breadcrumb: &c.breadcrumb,
            body: &c.body_text,
        });
        ident_texts.push(indexable);
        metas.push(DocMetaInput {
            url: c.url.clone(),
            anchor: c.anchor.clone(),
            title: c.title.clone(),
            breadcrumb: c.breadcrumb.clone(),
            doc_type: c.doc_type.clone(),
            updated_epoch_days: c.updated_epoch_days,
            scope_tag: c.scope_tag.clone(),
        });
    }
    let sparse_docs = tokenize_bm25f_corpus(&bm25f_fields);

    let ident_refs: Vec<&str> = ident_texts.iter().map(String::as_str).collect();
    let (ident_elem_count, ident_payload) = build_ident_section(&ident_refs);
    let body_refs: Vec<&str> = chunks.iter().map(|c| c.body_text.as_str()).collect();

    let mut flag_bits = SrkFlags::UNIT_NORM_DENSE | SrkFlags::HAS_BODY_CHUNKS;
    if opts.generation_id > 0 {
        flag_bits |= SrkFlags::IS_DELTA;
    }
    if opts.has_fine_dense {
        flag_bits |= SrkFlags::HAS_FINE_DENSE;
    }
    let flags = SrkFlags::from_bits(flag_bits).unwrap_or(SrkFlags::EMPTY);

    let mut sections = vec![
        SrkSectionInput {
            kind: SectionKind::TombstoneBitset,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: encode_tombstone_bitset(num_docs, &[])?,
        },
        SrkSectionInput {
            kind: SectionKind::DenseCoarse,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: coarse,
        },
    ];
    if opts.has_fine_dense {
        sections.push(SrkSectionInput {
            kind: SectionKind::DenseFine,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: fine,
        });
    }
    sections.push(SrkSectionInput {
        kind: SectionKind::SparseInverted,
        flags: 0,
        elem_count: u64::from(num_docs),
        payload: build_sparse_section(&sparse_docs),
    });
    sections.push(SrkSectionInput {
        kind: SectionKind::IdentifierInverted,
        flags: 0,
        elem_count: ident_elem_count,
        payload: ident_payload,
    });
    sections.push(SrkSectionInput {
        kind: SectionKind::CompactMetadata,
        flags: 0,
        elem_count: u64::from(num_docs),
        payload: build_metadata_section(&metas),
    });
    sections.push(SrkSectionInput {
        kind: SectionKind::BodyChunks,
        flags: 0,
        elem_count: u64::from(num_docs),
        payload: build_body_section(&body_refs),
    });

    SrkBuilder::build_pack(
        &SrkPackMeta {
            flags,
            num_docs,
            dense_dim: opts.dense_dim,
            dense_quant: opts.dense_quant,
            model_id_hash: opts.model_id_hash,
            generation_id: opts.generation_id,
            pack_id_hash: opts.pack_id_hash,
        },
        sections,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compaction::{CompactionOptions, compact_pack_mount};
    use crate::l1_engine::{PackMount, SearchKernels, SearchParams, search_packs_with_kernels};
    use crate::srk_format::SrkView;
    use crate::tombstone::TombstoneFileView;

    #[test]
    fn symbol_chunker_swst_roundtrip_incremental_delta_and_compaction_remap() {
        let pack_id_hash = xxh3_64(b"ws-seark-demo");
        let opts_gen0 = WorktreeSrkBuildOptions {
            pack_id_hash,
            dense_dim: 64,
            generation_id: 0,
            ..WorktreeSrkBuildOptions::default()
        };

        let rust_v1 = "\
// Engine module
pub struct HybridSearchEngine {
    pub top_k: usize,
}

pub fn execute_hybrid_query(q: &str) -> usize {
    q.len()
}

pub fn obsolete_legacy_helper() -> u32 {
    42
}
";
        let py_v1 = "\
class PhoneticBridge:
    def __init__(self) -> None:
        self.ready = True

def run_phonetic_bridge(query: str) -> str:
    return query.strip()
";

        let c_rs = chunk_source_file("src/engine.rs", rust_v1, "ws-demo", 20_500, 512);
        let c_py = chunk_source_file("python/bridge.py", py_v1, "ws-demo", 20_500, 512);
        assert_eq!(c_rs.len(), 3);
        assert_eq!(c_py.len(), 3);

        let mut gen0_chunks = Vec::new();
        let rs_start = 0u32;
        let rs_count = c_rs.len() as u32;
        gen0_chunks.extend(c_rs);
        let py_start = gen0_chunks.len() as u32;
        let py_count = c_py.len() as u32;
        gen0_chunks.extend(c_py);

        let base_bytes = build_worktree_srk_generation(&gen0_chunks, &opts_gen0).unwrap();

        let mut manifest = WorktreeManifest::new(pack_id_hash);
        manifest.sync_seq = 1;
        manifest.generations.insert(0, gen0_chunks.len() as u32);
        manifest.files.insert(
            "src/engine.rs".to_owned(),
            WorktreeFileEntry {
                rel_path: "src/engine.rs".to_owned(),
                mtime_secs: 100,
                byte_len: rust_v1.len() as u64,
                blake3: blake3_hash(rust_v1.as_bytes()),
                gen_id: 0,
                doc_start: rs_start,
                doc_count: rs_count,
            },
        );
        manifest.files.insert(
            "python/bridge.py".to_owned(),
            WorktreeFileEntry {
                rel_path: "python/bridge.py".to_owned(),
                mtime_secs: 100,
                byte_len: py_v1.len() as u64,
                blake3: blake3_hash(py_v1.as_bytes()),
                gen_id: 0,
                doc_start: py_start,
                doc_count: py_count,
            },
        );

        // 1. Roundtrip `.swst` v1 binary + verify corruption detection!
        let swst_bytes = manifest.to_swst_bytes().unwrap();
        let mut decoded = WorktreeManifest::from_swst_bytes(&swst_bytes).unwrap();
        assert_eq!(decoded, manifest);
        let mut corrupted = swst_bytes.clone();
        corrupted[72] ^= 0x55;
        assert!(WorktreeManifest::from_swst_bytes(&corrupted).is_err());

        // 2. Stat diff fast-skips unchanged files without reading content!
        let diff_noop = classify_worktree_diff(
            &decoded,
            &[
                DiskFileStat {
                    rel_path: "src/engine.rs".to_owned(),
                    mtime_secs: 100,
                    byte_len: rust_v1.len() as u64,
                },
                DiskFileStat {
                    rel_path: "python/bridge.py".to_owned(),
                    mtime_secs: 100,
                    byte_len: py_v1.len() as u64,
                },
            ],
            false,
        );
        assert_eq!(diff_noop.fast_unchanged, 2);
        assert!(diff_noop.candidates_to_read.is_empty());
        assert!(diff_noop.deleted_paths.is_empty());

        // 3. Edit `src/engine.rs` (remove `obsolete_legacy_helper`, add `compact_worktree_delta`)
        //    and delete `python/bridge.py`!
        let rust_v2 = "\
pub struct HybridSearchEngine {
    pub top_k: usize,
}

pub fn compact_worktree_delta(limit: usize) -> usize {
    limit * 2
}
";
        let c_rs_v2 = chunk_source_file("src/engine.rs", rust_v2, "ws-demo", 20_501, 512);
        let delta1_bytes = build_worktree_srk_generation(
            &c_rs_v2,
            &WorktreeSrkBuildOptions {
                generation_id: 1,
                ..opts_gen0.clone()
            },
        )
        .unwrap();

        decoded.sync_seq = 2;
        decoded.tombstone_seq = 1;
        decoded.generations.insert(1, c_rs_v2.len() as u32);
        decoded.files.remove("python/bridge.py");
        decoded.files.insert(
            "src/engine.rs".to_owned(),
            WorktreeFileEntry {
                rel_path: "src/engine.rs".to_owned(),
                mtime_secs: 200,
                byte_len: rust_v2.len() as u64,
                blake3: blake3_hash(rust_v2.as_bytes()),
                gen_id: 1,
                doc_start: 0,
                doc_count: c_rs_v2.len() as u32,
            },
        );

        let tb_bytes = decoded.build_complement_tombstones_bytes(1).unwrap();
        let base_view = SrkView::parse(&base_bytes).unwrap();
        let delta1_view = SrkView::parse(&delta1_bytes).unwrap();
        let tb_view = TombstoneFileView::parse(&tb_bytes).unwrap();
        let mount = PackMount::new(base_view, vec![delta1_view], Some(tb_view)).unwrap();

        // Deleted symbols from gen=0 MUST never appear in search hits and trigger L2 fallback!
        let old_res = search_packs_with_kernels(
            std::slice::from_ref(&mount),
            &SearchParams {
                query: "obsolete_legacy_helper".to_owned(),
                top_k: 5,
                max_per_url: 5,
                now_epoch_days: 20_501,
                hard_scope_tag: None,
                preferred_scope_tag: None,
            },
            SearchKernels::default(),
        )
        .unwrap();
        assert!(
            old_res
                .hits
                .iter()
                .all(|h| !h.meta.title.contains("obsolete_legacy_helper"))
        );
        assert!(old_res.should_fallback_to_l2);

        let py_res = search_packs_with_kernels(
            std::slice::from_ref(&mount),
            &SearchParams {
                query: "run_phonetic_bridge".to_owned(),
                top_k: 5,
                max_per_url: 5,
                now_epoch_days: 20_501,
                hard_scope_tag: None,
                preferred_scope_tag: None,
            },
            SearchKernels::default(),
        )
        .unwrap();
        assert!(
            py_res
                .hits
                .iter()
                .all(|h| !h.meta.url.contains("bridge.py"))
        );
        assert!(py_res.should_fallback_to_l2);

        // Japanese Katakana query ("コンパクトワークツリーデルタ") hits new delta function `compact_worktree_delta`!
        let ja_res = search_packs_with_kernels(
            std::slice::from_ref(&mount),
            &SearchParams {
                query: "コンパクトワークツリーデルタ".to_owned(),
                top_k: 5,
                max_per_url: 5,
                now_epoch_days: 20_501,
                hard_scope_tag: None,
                preferred_scope_tag: None,
            },
            SearchKernels::default(),
        )
        .unwrap();
        assert!(!ja_res.hits.is_empty());
        assert!(ja_res.hits[0].meta.title.contains("compact_worktree_delta"));

        // 4. Lossless compaction (`dedup_latest_url_anchor: false`) + `remap_after_compaction`!
        let comp = compact_pack_mount(
            &mount,
            &CompactionOptions {
                dedup_latest_url_anchor: false,
            },
        )
        .unwrap();
        let remapped_docs = decoded.remap_after_compaction().unwrap();
        assert_eq!(remapped_docs, comp.stats.new_base_docs);
        assert_eq!(decoded.files["src/engine.rs"].gen_id, 0);
        assert_eq!(decoded.files["src/engine.rs"].doc_start, 0);

        // Post-compaction `.swst` roundtrips cleanly and compacted `base.srk` still serves Katakana search!
        let post_swst = decoded.to_swst_bytes().unwrap();
        let post_decoded = WorktreeManifest::from_swst_bytes(&post_swst).unwrap();
        assert_eq!(post_decoded, decoded);

        let comp_view = SrkView::parse(&comp.srk_bytes).unwrap();
        let comp_mount = PackMount::new(comp_view, Vec::new(), None).unwrap();
        let ja_post = search_packs_with_kernels(
            &[comp_mount],
            &SearchParams {
                query: "コンパクトワークツリー".to_owned(),
                top_k: 5,
                max_per_url: 5,
                now_epoch_days: 20_501,
                hard_scope_tag: None,
                preferred_scope_tag: None,
            },
            SearchKernels::default(),
        )
        .unwrap();
        assert!(!ja_post.hits.is_empty());
        assert!(
            ja_post.hits[0]
                .meta
                .title
                .contains("compact_worktree_delta")
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// **Proof Obligation P9a**: Stack-only exhaustive proof across arbitrary 2-generation
    /// capacities (`1..=4`) and 1..=2 arbitrary live file spans that complement tombstone
    /// accounting strictly conserves document counts (`live_docs + deleted_docs == total_docs`),
    /// admits every live doc while tombstoning every complement doc, and produces contiguous,
    /// overlap-free `gen_id = 0` remapped spans covering `[0, live_docs)`.
    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_p9a_complement_tombstone_conservation_and_compaction_remap() {
        let cap0: u32 = kani::any();
        let cap1: u32 = kani::any();
        kani::assume(cap0 >= 1 && cap0 <= 4);
        kani::assume(cap1 >= 1 && cap1 <= 4);
        let generations = [(0u16, cap0), (1u16, cap1)];

        let g_a: u16 = if kani::any() { 0 } else { 1 };
        let s_a: u32 = kani::any();
        let c_a: u32 = kani::any();
        kani::assume(s_a < 4 && c_a <= 4);

        let use_b: bool = kani::any();
        let g_b: u16 = if kani::any() { 0 } else { 1 };
        let s_b: u32 = kani::any();
        let c_b: u32 = kani::any();
        kani::assume(s_b < 4 && c_b <= 4);

        let span_a = LiveDocSpan {
            file_tag: 0,
            gen_id: g_a,
            doc_start: s_a,
            doc_count: c_a,
        };
        let span_b = LiveDocSpan {
            file_tag: 1,
            gen_id: g_b,
            doc_start: s_b,
            doc_count: c_b,
        };

        // Stack-only 2-element network sort matching `(gen_id ASC, doc_start ASC)` (zero heap):
        let swap = span_a.gen_id > span_b.gen_id
            || (span_a.gen_id == span_b.gen_id && span_a.doc_start > span_b.doc_start);
        let two_sorted = if swap {
            [span_b, span_a]
        } else {
            [span_a, span_b]
        };
        let one_sorted = [span_a];
        let ordered_slice: &[LiveDocSpan] = if use_b { &two_sorted } else { &one_sorted };

        let mut remapped_buf = [RemappedDocSpan {
            file_tag: 0,
            new_doc_start: 0,
            doc_count: 0,
        }; 2];
        let remapped_len = if use_b { 2usize } else { 1usize };

        if let Ok((total_docs, live_docs, deleted_docs)) = validate_and_remap_sorted_spans_kernel(
            &generations,
            ordered_slice,
            &mut remapped_buf[..remapped_len],
        ) {
            // 1. Exact document conservation: zero leaked zombies, zero lost live chunks!
            assert_eq!(total_docs, (cap0 as u64) + (cap1 as u64));
            assert_eq!(live_docs + deleted_docs, total_docs);

            // 2. Exact complement partition across every `(gen_id, local_doc_id)`:
            let mut counted_live = 0u64;
            let mut counted_deleted = 0u64;
            let mut d0 = 0u32;
            while d0 < cap0 {
                if is_doc_in_sorted_live_spans(ordered_slice, 0, d0) {
                    counted_live += 1;
                } else {
                    counted_deleted += 1;
                }
                d0 += 1;
            }
            let mut d1 = 0u32;
            while d1 < cap1 {
                if is_doc_in_sorted_live_spans(ordered_slice, 1, d1) {
                    counted_live += 1;
                } else {
                    counted_deleted += 1;
                }
                d1 += 1;
            }
            assert_eq!(counted_live, live_docs);
            assert_eq!(counted_deleted, deleted_docs);

            // 3. Gap-free, overlap-free `gen_id = 0` compaction remapping covering `0..live_docs`:
            let mut cursor = 0u32;
            let mut r_idx = 0usize;
            while r_idx < remapped_len {
                let rem = remapped_buf[r_idx];
                assert_eq!(rem.new_doc_start, cursor);
                assert!(rem.doc_count >= 1);
                cursor += rem.doc_count;
                r_idx += 1;
            }
            assert_eq!(cursor as u64, live_docs);
        }
    }

    /// **Proof Obligation P9b**: Raw 64-byte `.swst` v1 header validation never panics or
    /// overflows on arbitrary adversarial 64-byte inputs and arbitrary file lengths, and only
    /// admits headers satisfying exact layout arithmetic (`64 + payload_byte_len + 32 == file_byte_len`).
    #[kani::proof]
    fn prove_p9b_swst_header_validation_panic_and_overflow_free() {
        let hdr_bytes: [u8; 64] = kani::any();
        let actual_len: u64 = kani::any();

        if let Ok(hdr) = validate_swst_header_raw(&hdr_bytes, actual_len) {
            assert_eq!(hdr.version, SWST_VERSION);
            assert!(hdr.gen_count <= SWST_MAX_GENS);
            assert!(hdr.file_count <= SWST_MAX_FILES);
            assert_eq!(hdr.file_byte_len, actual_len);
            assert!(hdr.file_byte_len >= SWST_MIN_FILE_LEN);
            assert!(hdr.payload_byte_len >= ((hdr.gen_count as u64) << 3));
            assert_eq!(
                SWST_HEADER_LEN + hdr.payload_byte_len + SWST_FOOTER_LEN,
                hdr.file_byte_len
            );
        }
    }
}
