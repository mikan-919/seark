// SPDX-License-Identifier: MIT OR Apache-2.0
//! Self-contained lossless `.srk` Base + Delta + `tombstones.bin` compaction
//! and Upsert tombstone generation (`#![forbid(unsafe_code)]`, `std`-only).
//!
//! Compacts `base.srk` (`gen_id = 0`), zero or more `delta-NNNN.srk` overlays,
//! and `OverlayTombstones` into a fresh `generation_id = 0` `base.srk` without
//! requiring the original source corpus—working identically on both
//! `embed_url_only` and `full_text` packs.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::checked_slice::{CheckedSlice, SliceBoundsError};
use crate::ident_index::{IdentEntry, IdentIndex};
use crate::l1_engine::{PackMount, dense_coarse_bytes_per_doc};
use crate::rabitq::sq4_record_size;
use crate::section_codec::{
    DocMetaInput, MetaSectionView, SPARSE_MAGIC, build_body_section, build_metadata_section,
    build_sparse_section, decode_body_chunk,
};
use crate::srk_format::{SRK_MAX_DOCS, SectionKind, SrkFlags, SrkVerifyError, SrkView};
use crate::srk_writer::{SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset};
use crate::tombstone::{DocRef, TombstoneError, TombstoneFileBuilder};

const SPARSE_HEADER_LEN: u64 = 12;
const SPARSE_VOCAB_ENTRY_LEN: u64 = 20;
const SPARSE_BLOCK_HEADER_LEN: u64 = 8;

const IDENT_PREFIX_BUCKETS: usize = 65_536;
const IDENT_HEADER_LEN: u64 = 8 + ((IDENT_PREFIX_BUCKETS + 1) as u64) * 4;
const IDENT_ENTRY_LEN: u64 = 20;

/// Options controlling `.srk` multi-generation compaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactionOptions {
    /// When `true` (default), if multiple live documents across generations share
    /// the exact normalized `(url, anchor)` key, only the latest generation's
    /// live version is kept (Base + Delta Upsert semantics).
    pub dedup_latest_url_anchor: bool,
}

impl Default for CompactionOptions {
    fn default() -> Self {
        Self {
            dedup_latest_url_anchor: true,
        }
    }
}

/// Telemetry reported after compacting a mounted `.srk` pack bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactionStats {
    pub old_base_docs: u32,
    pub old_delta_docs: u64,
    pub old_deleted_docs: u64,
    pub superseded_upserts: u64,
    pub new_base_docs: u32,
    pub bytes_written: usize,
}

/// Output produced by [`compact_pack_mount`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionOutput {
    pub srk_bytes: Vec<u8>,
    pub stats: CompactionStats,
}

/// Errors returned during `.srk` compaction or upsert-tombstone synthesis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompactionError {
    Srk(SrkVerifyError),
    Tombstone(TombstoneError),
    IncompatibleGenerationHeader(&'static str),
    MissingRequiredSection(SectionKind),
    NoLiveDocuments,
    TooManyLiveDocuments(u64),
}

impl fmt::Display for CompactionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Srk(e) => write!(f, "SRK verification error during compaction: {e}"),
            Self::Tombstone(e) => write!(f, "tombstone error during compaction: {e}"),
            Self::IncompatibleGenerationHeader(msg) => {
                write!(f, "incompatible generation header: {msg}")
            }
            Self::MissingRequiredSection(kind) => {
                write!(f, "missing required SRK section: {kind:?}")
            }
            Self::NoLiveDocuments => {
                write!(f, "cannot compact pack with zero surviving live documents")
            }
            Self::TooManyLiveDocuments(n) => {
                write!(f, "surviving live document count {n} exceeds SRK_MAX_DOCS")
            }
        }
    }
}

impl std::error::Error for CompactionError {}

impl From<SrkVerifyError> for CompactionError {
    fn from(value: SrkVerifyError) -> Self {
        Self::Srk(value)
    }
}

impl From<SliceBoundsError> for CompactionError {
    fn from(value: SliceBoundsError) -> Self {
        Self::Srk(SrkVerifyError::Bounds(value))
    }
}

impl From<TombstoneError> for CompactionError {
    fn from(value: TombstoneError) -> Self {
        Self::Tombstone(value)
    }
}

#[inline]
fn normalize_upsert_key(url: &str, anchor: &str) -> (String, String) {
    (url.trim().to_ascii_lowercase(), anchor.trim().to_owned())
}

#[inline]
fn oob(offset: u64, len: u64, total: usize) -> SrkVerifyError {
    SrkVerifyError::Bounds(SliceBoundsError::OutOfBounds { offset, len, total })
}

/// Extracts per-document sparse `(term_hash, weight)` postings directly from a generation's
/// Section 4 (`SparseInverted`) payload.
fn decode_all_sparse_postings_per_doc(
    slice: CheckedSlice<'_>,
    num_docs: u32,
) -> Result<Vec<Vec<(u64, u8)>>, SrkVerifyError> {
    let total = slice.len();
    let magic = slice.read_array::<4>(0)?;
    if magic != SPARSE_MAGIC {
        return Err(oob(0, 4, total));
    }
    let vocab_count = slice.read_u32_le(4)?;
    let mut per_doc = vec![Vec::new(); num_docs as usize];

    for v in 0..u64::from(vocab_count) {
        let off = SPARSE_HEADER_LEN + v * SPARSE_VOCAB_ENTRY_LEN;
        let term_hash = slice.read_u64_le(off)?;
        let postings_off = slice.read_u32_le(off + 8)?;
        let block_count = slice.read_u16_le(off + 16)?;

        let mut cursor = u64::from(postings_off);
        for _ in 0..block_count {
            let count = usize::from(slice.read_u8(cursor + 5)?);
            cursor += SPARSE_BLOCK_HEADER_LEN;
            let docs_slice = slice.subslice(cursor, (count as u64) * 4)?;
            cursor += (count as u64) * 4;
            let weights_slice = slice.subslice(cursor, count as u64)?;
            cursor += count as u64;

            for idx in 0..count {
                let doc_id = docs_slice.read_u32_le((idx as u64) * 4)?;
                let w = weights_slice.read_u8(idx as u64)?;
                if let Some(slot) = per_doc.get_mut(doc_id as usize) {
                    slot.push((term_hash, w));
                }
            }
        }
    }
    Ok(per_doc)
}

/// Extracts per-document identifier `(hash_u64, is_exact)` postings directly from a generation's
/// Section 5 (`IdentifierInverted`) payload.
fn decode_all_ident_postings_per_doc(
    slice: CheckedSlice<'_>,
    num_docs: u32,
) -> Result<Vec<Vec<(u64, bool)>>, SrkVerifyError> {
    let total = slice.len();
    let index_len = slice.read_u64_le(0)?;
    let index_end = 8u64
        .checked_add(index_len)
        .ok_or_else(|| oob(0, index_len, total))?;
    if index_len < IDENT_HEADER_LEN || index_end > total as u64 {
        return Err(oob(8, index_len, total));
    }
    let magic = slice.read_array::<4>(8)?;
    if &magic != b"SIDX" {
        return Err(oob(8, 4, total));
    }
    let entry_count = slice.read_u32_le(12)?;
    let entries_base = 8u64 + IDENT_HEADER_LEN;

    let mut per_doc = vec![Vec::new(); num_docs as usize];
    for i in 0..u64::from(entry_count) {
        let e_off = entries_base + i * IDENT_ENTRY_LEN;
        let hash_u64 = slice.read_u64_le(e_off)?;
        let postings_off = slice.read_u64_le(e_off + 8)?;
        let df = slice.read_u32_le(e_off + 16)?;

        let p_start = index_end
            .checked_add(postings_off)
            .ok_or_else(|| oob(index_end, postings_off, total))?;
        let p_bytes = u64::from(df)
            .checked_mul(4)
            .ok_or_else(|| oob(p_start, u64::MAX, total))?;
        let p_slice = slice.subslice(p_start, p_bytes)?;

        for j in 0..u64::from(df) {
            let raw = p_slice.read_u32_le(j * 4)?;
            let doc_id = raw >> 1;
            let is_exact = (raw & 1) != 0;
            if let Some(slot) = per_doc.get_mut(doc_id as usize) {
                slot.push((hash_u64, is_exact));
            }
        }
    }
    Ok(per_doc)
}

/// Rebuilds Section 5 (`IdentifierInverted`) directly from pre-hashed per-doc identifier entries.
fn rebuild_ident_section_from_hashes(per_doc_idents: &[Vec<(u64, bool)>]) -> (u64, Vec<u8>) {
    let mut hash_docs: BTreeMap<u64, BTreeMap<u32, bool>> = BTreeMap::new();
    for (new_doc_idx, idents) in per_doc_idents.iter().enumerate() {
        let new_doc_id = new_doc_idx as u32;
        for &(hash_u64, is_exact) in idents {
            let slot = hash_docs
                .entry(hash_u64)
                .or_default()
                .entry(new_doc_id)
                .or_insert(false);
            *slot |= is_exact;
        }
    }

    let mut postings_buf = Vec::new();
    let mut entries = Vec::with_capacity(hash_docs.len());
    for (hash_u64, docs) in hash_docs {
        let postings_off = postings_buf.len() as u64;
        let df = docs.len() as u32;
        for (doc_id, is_exact) in docs {
            let encoded = (doc_id << 1) | u32::from(is_exact);
            postings_buf.extend_from_slice(&encoded.to_le_bytes());
        }
        entries.push(IdentEntry {
            hash_u64,
            postings_off,
            df,
        });
    }

    let elem_count = entries.len() as u64;
    let index = IdentIndex::from_hashed_entries(&mut entries);
    let index_bytes = index.to_bytes();
    let index_len = index_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + index_bytes.len() + postings_buf.len());
    out.extend_from_slice(&index_len.to_le_bytes());
    out.extend_from_slice(&index_bytes);
    out.extend_from_slice(&postings_buf);
    (elem_count, out)
}

/// Losslessly compacts a mounted Base + Deltas + `OverlayTombstones` bundle into a fresh
/// `generation_id = 0` `.srk` file.
pub fn compact_pack_mount(
    mount: &PackMount<'_>,
    opts: &CompactionOptions,
) -> Result<CompactionOutput, CompactionError> {
    let Some(base_view) = mount.generations.first() else {
        return Err(CompactionError::NoLiveDocuments);
    };
    let base_hdr = base_view.header();
    let dense_dim = base_hdr.dense_dim;
    let dense_quant = base_hdr.dense_quant;
    let has_fine = base_hdr.flags.has_fine_dense();
    let has_body = base_hdr.flags.has_body_chunks();
    let pack_id_hash = base_hdr.pack_id_hash;
    let model_id_hash = base_hdr.model_id_hash;

    for g in &mount.generations {
        let h = g.header();
        if h.pack_id_hash != pack_id_hash {
            return Err(CompactionError::IncompatibleGenerationHeader(
                "pack_id_hash mismatch across generations",
            ));
        }
        if h.model_id_hash != model_id_hash {
            return Err(CompactionError::IncompatibleGenerationHeader(
                "model_id_hash mismatch across generations",
            ));
        }
        if h.dense_dim != dense_dim || h.dense_quant != dense_quant {
            return Err(CompactionError::IncompatibleGenerationHeader(
                "dense_dim or dense_quant mismatch across generations",
            ));
        }
        if h.flags.has_fine_dense() != has_fine || h.flags.has_body_chunks() != has_body {
            return Err(CompactionError::IncompatibleGenerationHeader(
                "HAS_FINE_DENSE or HAS_BODY_CHUNKS mismatch across generations",
            ));
        }
    }

    let overlay_stats = mount.tombstones.stats();

    // First pass: collect all P2-admitted live documents and their decoded metadata.
    struct CandidateLiveDoc {
        gen_idx: usize,
        local_doc_id: u32,
        meta: DocMetaInput,
    }

    let mut live_candidates: Vec<CandidateLiveDoc> = Vec::new();
    let mut latest_pos_by_key: HashMap<(String, String), usize> = HashMap::new();

    for (gen_idx, g_view) in mount.generations.iter().enumerate() {
        let hdr = g_view.header();
        let meta_slice = g_view.section_slice(SectionKind::CompactMetadata)?.ok_or(
            CompactionError::MissingRequiredSection(SectionKind::CompactMetadata),
        )?;
        let meta_view = MetaSectionView::parse(meta_slice)?;

        for local_doc_id in 0..hdr.num_docs {
            let doc_ref = DocRef {
                gen_id: hdr.generation_id,
                local_doc_id,
            };
            if mount.tombstones.admit(doc_ref).is_none() {
                continue;
            }
            let decoded = meta_view.decode_doc_meta(local_doc_id)?;
            let pos = live_candidates.len();
            if opts.dedup_latest_url_anchor {
                let key = normalize_upsert_key(&decoded.url, &decoded.anchor);
                latest_pos_by_key.insert(key, pos);
            }
            live_candidates.push(CandidateLiveDoc {
                gen_idx,
                local_doc_id,
                meta: DocMetaInput {
                    url: decoded.url,
                    anchor: decoded.anchor,
                    title: decoded.title,
                    breadcrumb: decoded.breadcrumb,
                    doc_type: decoded.doc_type,
                    updated_epoch_days: decoded.updated_epoch_days,
                    scope_tag: decoded.scope_tag,
                },
            });
        }
    }

    let mut surviving: Vec<CandidateLiveDoc> = Vec::with_capacity(live_candidates.len());
    let mut superseded_upserts = 0u64;
    for (pos, cand) in live_candidates.into_iter().enumerate() {
        if opts.dedup_latest_url_anchor {
            let key = normalize_upsert_key(&cand.meta.url, &cand.meta.anchor);
            if latest_pos_by_key.get(&key).copied() != Some(pos) {
                superseded_upserts += 1;
                continue;
            }
        }
        surviving.push(cand);
    }

    if surviving.is_empty() {
        return Err(CompactionError::NoLiveDocuments);
    }
    let surviving_len = surviving.len() as u64;
    if surviving_len > u64::from(SRK_MAX_DOCS) {
        return Err(CompactionError::TooManyLiveDocuments(surviving_len));
    }
    let new_num_docs = surviving.len() as u32;

    // Decode per-generation sparse & identifier inverted tables once.
    let mut gen_sparse = Vec::with_capacity(mount.generations.len());
    let mut gen_ident = Vec::with_capacity(mount.generations.len());
    for g_view in &mount.generations {
        let n = g_view.header().num_docs;
        let sp_slice = g_view.section_slice(SectionKind::SparseInverted)?.ok_or(
            CompactionError::MissingRequiredSection(SectionKind::SparseInverted),
        )?;
        let id_slice = g_view
            .section_slice(SectionKind::IdentifierInverted)?
            .ok_or(CompactionError::MissingRequiredSection(
                SectionKind::IdentifierInverted,
            ))?;
        gen_sparse.push(decode_all_sparse_postings_per_doc(sp_slice, n)?);
        gen_ident.push(decode_all_ident_postings_per_doc(id_slice, n)?);
    }

    let dim_usize = usize::from(dense_dim);
    let coarse_stride = dense_coarse_bytes_per_doc(dim_usize, dense_quant);
    let fine_stride = sq4_record_size(dim_usize);

    let mut dense_coarse_payload = Vec::with_capacity(surviving.len() * coarse_stride);
    let mut dense_fine_payload = if has_fine {
        Vec::with_capacity(surviving.len() * fine_stride)
    } else {
        Vec::new()
    };
    let mut new_sparse_docs = Vec::with_capacity(surviving.len());
    let mut new_ident_docs = Vec::with_capacity(surviving.len());
    let mut new_metas = Vec::with_capacity(surviving.len());
    let mut new_bodies = if has_body {
        Vec::with_capacity(surviving.len())
    } else {
        Vec::new()
    };

    for cand in surviving {
        let g_view = &mount.generations[cand.gen_idx];
        let doc_idx = cand.local_doc_id as usize;

        let coarse_slice = g_view.section_slice(SectionKind::DenseCoarse)?.ok_or(
            CompactionError::MissingRequiredSection(SectionKind::DenseCoarse),
        )?;
        let rec = coarse_slice.subslice((doc_idx * coarse_stride) as u64, coarse_stride as u64)?;
        dense_coarse_payload.extend_from_slice(rec.as_bytes());

        if has_fine {
            let fine_slice = g_view.section_slice(SectionKind::DenseFine)?.ok_or(
                CompactionError::MissingRequiredSection(SectionKind::DenseFine),
            )?;
            let frec = fine_slice.subslice((doc_idx * fine_stride) as u64, fine_stride as u64)?;
            dense_fine_payload.extend_from_slice(frec.as_bytes());
        }

        new_sparse_docs.push(gen_sparse[cand.gen_idx][doc_idx].clone());
        new_ident_docs.push(gen_ident[cand.gen_idx][doc_idx].clone());
        new_metas.push(cand.meta);

        if has_body {
            let body_slice = g_view.section_slice(SectionKind::BodyChunks)?.ok_or(
                CompactionError::MissingRequiredSection(SectionKind::BodyChunks),
            )?;
            new_bodies.push(decode_body_chunk(body_slice, cand.local_doc_id)?);
        }
    }

    let mut flag_bits = base_hdr.flags.bits() & !SrkFlags::IS_DELTA;
    flag_bits |= SrkFlags::UNIT_NORM_DENSE & base_hdr.flags.bits();
    let new_flags = SrkFlags::from_bits(flag_bits).unwrap_or(SrkFlags::EMPTY);

    let tombstone_payload = encode_tombstone_bitset(new_num_docs, &[])?;
    let sparse_payload = build_sparse_section(&new_sparse_docs);
    let (ident_elem_count, ident_payload) = rebuild_ident_section_from_hashes(&new_ident_docs);
    let meta_payload = build_metadata_section(&new_metas);

    let mut sections = vec![
        SrkSectionInput {
            kind: SectionKind::TombstoneBitset,
            flags: 0,
            elem_count: u64::from(new_num_docs),
            payload: tombstone_payload,
        },
        SrkSectionInput {
            kind: SectionKind::DenseCoarse,
            flags: 0,
            elem_count: u64::from(new_num_docs),
            payload: dense_coarse_payload,
        },
    ];
    if has_fine {
        sections.push(SrkSectionInput {
            kind: SectionKind::DenseFine,
            flags: 0,
            elem_count: u64::from(new_num_docs),
            payload: dense_fine_payload,
        });
    }
    sections.push(SrkSectionInput {
        kind: SectionKind::SparseInverted,
        flags: 0,
        elem_count: u64::from(new_num_docs),
        payload: sparse_payload,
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
        elem_count: u64::from(new_num_docs),
        payload: meta_payload,
    });
    if has_body {
        let body_refs: Vec<&str> = new_bodies.iter().map(String::as_str).collect();
        sections.push(SrkSectionInput {
            kind: SectionKind::BodyChunks,
            flags: 0,
            elem_count: u64::from(new_num_docs),
            payload: build_body_section(&body_refs),
        });
    }

    let srk_bytes = SrkBuilder::build_pack(
        &SrkPackMeta {
            flags: new_flags,
            num_docs: new_num_docs,
            dense_dim,
            dense_quant,
            model_id_hash,
            generation_id: 0,
            pack_id_hash,
        },
        sections,
    )?;

    // Self-audit compacted pack integrity (`BLAKE3` + all-section `CRC32C` + P1 bounds).
    let _verified = SrkView::parse(&srk_bytes)?;
    let bytes_written = srk_bytes.len();

    Ok(CompactionOutput {
        srk_bytes,
        stats: CompactionStats {
            old_base_docs: base_hdr.num_docs,
            old_delta_docs: overlay_stats.delta_docs,
            old_deleted_docs: overlay_stats.deleted_docs,
            superseded_upserts,
            new_base_docs: new_num_docs,
            bytes_written,
        },
    })
}

/// Synthesizes an updated `tombstones.bin` for `mount` that preserves all existing tombstones
/// AND automatically marks any older-generation document whose `(url, anchor)` was upserted by
/// a newer live generation.
pub fn build_upsert_tombstones(
    mount: &PackMount<'_>,
    next_seq: u64,
) -> Result<Vec<u8>, CompactionError> {
    let mut latest_gen_for_key: HashMap<(String, String), (u16, u32)> = HashMap::new();
    let mut per_gen_deleted: BTreeMap<u16, (u32, BTreeSet<u32>)> = BTreeMap::new();

    for g_view in &mount.generations {
        let hdr = g_view.header();
        let meta_slice = g_view.section_slice(SectionKind::CompactMetadata)?.ok_or(
            CompactionError::MissingRequiredSection(SectionKind::CompactMetadata),
        )?;
        let meta_view = MetaSectionView::parse(meta_slice)?;
        let entry = per_gen_deleted
            .entry(hdr.generation_id)
            .or_insert_with(|| (hdr.num_docs, BTreeSet::new()));

        for local_doc_id in 0..hdr.num_docs {
            let dref = DocRef {
                gen_id: hdr.generation_id,
                local_doc_id,
            };
            if mount.tombstones.admit(dref).is_none() {
                entry.1.insert(local_doc_id);
                continue;
            }
            let decoded = meta_view.decode_doc_meta(local_doc_id)?;
            let key = normalize_upsert_key(&decoded.url, &decoded.anchor);
            latest_gen_for_key.insert(key, (hdr.generation_id, local_doc_id));
        }
    }

    for g_view in &mount.generations {
        let hdr = g_view.header();
        let meta_slice = g_view.section_slice(SectionKind::CompactMetadata)?.ok_or(
            CompactionError::MissingRequiredSection(SectionKind::CompactMetadata),
        )?;
        let meta_view = MetaSectionView::parse(meta_slice)?;
        for local_doc_id in 0..hdr.num_docs {
            let dref = DocRef {
                gen_id: hdr.generation_id,
                local_doc_id,
            };
            if mount.tombstones.admit(dref).is_none() {
                continue;
            }
            let decoded = meta_view.decode_doc_meta(local_doc_id)?;
            let key = normalize_upsert_key(&decoded.url, &decoded.anchor);
            if latest_gen_for_key.get(&key).copied() != Some((hdr.generation_id, local_doc_id))
                && let Some((_, set)) = per_gen_deleted.get_mut(&hdr.generation_id)
            {
                set.insert(local_doc_id);
            }
        }
    }

    let mut builder = TombstoneFileBuilder::new(mount.pack_id_hash, next_seq);
    for (gen_id, (num_docs, del_set)) in per_gen_deleted {
        let del_vec: Vec<u32> = del_set.into_iter().collect();
        builder.add_generation(gen_id, num_docs, &del_vec)?;
    }
    Ok(builder.build()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::xxh3_64;
    use crate::l1_engine::{SearchKernels, SearchParams, search_packs_with_kernels};
    use crate::rabitq::{encode_rabitq_doc, encode_sq4_doc};
    use crate::section_codec::{build_ident_section, encode_text_dense_f32, tokenize_sparse_terms};
    use crate::srk_format::DenseQuant;
    use crate::tombstone::TombstoneFileView;

    fn make_test_srk(gen_id: u16, docs: &[(&str, &str, &str, &str)], with_body: bool) -> Vec<u8> {
        let dim = 64usize;
        let num_docs = docs.len() as u32;
        let mut coarse = Vec::new();
        let mut fine = Vec::new();
        let mut sparse = Vec::new();
        let mut ident_texts = Vec::new();
        let mut metas = Vec::new();
        let mut bodies = Vec::new();

        for &(url, anchor, title, body) in docs {
            let text = format!("{title} {body}");
            let emb = encode_text_dense_f32(&text, dim);
            coarse.extend_from_slice(&encode_rabitq_doc(&emb));
            fine.extend_from_slice(&encode_sq4_doc(&emb));
            sparse.push(tokenize_sparse_terms(&text));
            ident_texts.push(text);
            metas.push(DocMetaInput {
                url: url.to_owned(),
                anchor: anchor.to_owned(),
                title: title.to_owned(),
                breadcrumb: "std".to_owned(),
                doc_type: "fn".to_owned(),
                updated_epoch_days: 20_500 + gen_id,
                scope_tag: "rust-std".to_owned(),
            });
            bodies.push(body);
        }

        let ident_refs: Vec<&str> = ident_texts.iter().map(String::as_str).collect();
        let (id_cnt, id_bytes) = build_ident_section(&ident_refs);

        let mut bits = SrkFlags::UNIT_NORM_DENSE | SrkFlags::HAS_FINE_DENSE;
        if gen_id > 0 {
            bits |= SrkFlags::IS_DELTA;
        }
        if with_body {
            bits |= SrkFlags::HAS_BODY_CHUNKS;
        }

        let mut sections = vec![
            SrkSectionInput {
                kind: SectionKind::TombstoneBitset,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: encode_tombstone_bitset(num_docs, &[]).unwrap(),
            },
            SrkSectionInput {
                kind: SectionKind::DenseCoarse,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: coarse,
            },
            SrkSectionInput {
                kind: SectionKind::DenseFine,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: fine,
            },
            SrkSectionInput {
                kind: SectionKind::SparseInverted,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: build_sparse_section(&sparse),
            },
            SrkSectionInput {
                kind: SectionKind::IdentifierInverted,
                flags: 0,
                elem_count: id_cnt,
                payload: id_bytes,
            },
            SrkSectionInput {
                kind: SectionKind::CompactMetadata,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: build_metadata_section(&metas),
            },
        ];
        if with_body {
            sections.push(SrkSectionInput {
                kind: SectionKind::BodyChunks,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: build_body_section(&bodies),
            });
        }

        SrkBuilder::build_pack(
            &SrkPackMeta {
                flags: SrkFlags::from_bits(bits).unwrap(),
                num_docs,
                dense_dim: dim as u16,
                dense_quant: DenseQuant::RaBitQ,
                model_id_hash: xxh3_64(b"test-model"),
                generation_id: gen_id,
                pack_id_hash: xxh3_64(b"rust-std"),
            },
            sections,
        )
        .unwrap()
    }

    #[test]
    fn lossless_compaction_and_upsert_tombstones_across_modes() {
        for with_body in [false, true] {
            let base_bytes = make_test_srk(
                0,
                &[
                    (
                        "https://doc.rust-lang.org/std/vec/struct.Vec.html",
                        "method.push",
                        "std::vec::Vec::push old",
                        "old vec push body v1",
                    ),
                    (
                        "https://doc.rust-lang.org/std/mem/fn.drop.html",
                        "",
                        "std::mem::drop",
                        "disposes of a value",
                    ),
                    (
                        "https://doc.rust-lang.org/std/obsolete.html",
                        "",
                        "std::obsolete_api",
                        "removed api",
                    ),
                ],
                with_body,
            );
            let delta_bytes = make_test_srk(
                1,
                &[
                    (
                        "https://doc.rust-lang.org/std/vec/struct.Vec.html",
                        "method.push",
                        "std::vec::Vec::push v2",
                        "updated vec push body v2 amortized O(1)",
                    ),
                    (
                        "https://doc.rust-lang.org/std/pin/struct.Pin.html",
                        "",
                        "std::pin::Pin",
                        "pinned pointer wrapper",
                    ),
                ],
                with_body,
            );

            // Explicitly delete doc 2 ("obsolete_api") in gen 0 via sidecar tombstones.
            let mut tb_builder = TombstoneFileBuilder::new(xxh3_64(b"rust-std"), 1);
            tb_builder.add_generation(0, 3, &[2]).unwrap();
            tb_builder.add_generation(1, 2, &[]).unwrap();
            let tb_bytes = tb_builder.build().unwrap();

            let base_view = SrkView::parse(&base_bytes).unwrap();
            let delta_view = SrkView::parse(&delta_bytes).unwrap();
            let tb_view = TombstoneFileView::parse(&tb_bytes).unwrap();
            let mount = PackMount::new(base_view, vec![delta_view], Some(tb_view)).unwrap();
            assert!(mount.tombstones.compaction_needed());

            // Upsert tombstones should automatically tombstone gen 0 doc 0 (Vec::push old) too!
            let auto_tb_bytes = build_upsert_tombstones(&mount, 2).unwrap();
            let auto_tb_view = TombstoneFileView::parse(&auto_tb_bytes).unwrap();
            assert!(auto_tb_view.is_deleted(0, 0));
            assert!(!auto_tb_view.is_deleted(0, 1));
            assert!(auto_tb_view.is_deleted(0, 2));
            assert!(!auto_tb_view.is_deleted(1, 0));

            let out = compact_pack_mount(&mount, &CompactionOptions::default()).unwrap();
            assert_eq!(out.stats.old_base_docs, 3);
            assert_eq!(out.stats.old_delta_docs, 2);
            assert_eq!(out.stats.old_deleted_docs, 1);
            assert_eq!(out.stats.superseded_upserts, 1);
            assert_eq!(out.stats.new_base_docs, 3);

            let compacted_view = SrkView::parse(&out.srk_bytes).unwrap();
            assert_eq!(compacted_view.header().generation_id, 0);
            assert!(!compacted_view.header().flags.is_delta());
            let compacted_mount = PackMount::new(compacted_view, Vec::new(), None).unwrap();
            assert!(!compacted_mount.tombstones.compaction_needed());

            let resp = search_packs_with_kernels(
                &[compacted_mount],
                &SearchParams {
                    query: "std::vec::Vec::push".to_owned(),
                    top_k: 5,
                    max_per_url: 2,
                    now_epoch_days: 20_505,
                    hard_scope_tag: None,
                    preferred_scope_tag: None,
                },
                SearchKernels::default(),
            )
            .unwrap();
            assert!(!resp.hits.is_empty());
            assert_eq!(resp.hits[0].meta.title, "std::vec::Vec::push v2");
            if with_body {
                assert_eq!(
                    resp.hits[0].body.as_deref(),
                    Some("updated vec push body v2 amortized O(1)")
                );
            }
            for h in &resp.hits {
                assert_ne!(h.meta.title, "std::obsolete_api");
                assert_ne!(h.meta.title, "std::vec::Vec::push old");
            }
        }
    }
}
