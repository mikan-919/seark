// SPDX-License-Identifier: MIT OR Apache-2.0
//! 3-Stage L1 hybrid search engine (`std`-only, `#![forbid(unsafe_code)]`)
//! over one or more `.srk` v1 packs (Base + 0..N Deltas + `OverlayTombstones`).
//!
//! Enforces:
//! - P2: every candidate doc is admitted strictly via `OverlayTombstones::admit`.
//! - P3: sparse channel uses `bmw_search_top_k` over zero-copy Section 4 lists.
//! - P4: Q0.16 fixed-point fusion (`NATURAL_QUERY` vs `IDENT_QUERY`).
//! - Stage 2 exact dense rescoring via `SectionKind::DenseFine` (SQ4) or O(1)
//!   lookup into `SectionKind::DenseCoarse` (RaBitQ / Binary1b / SQ8).
//! - Stage 3 zero-decompression `doc_key_hash` deduplication (`max_per_url`),
//!   L2 fallback predicate, and selective Top-K frame decoding.

use core::cmp::Ordering;
use core::fmt;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

use crate::checked_slice::CheckedSlice;
use crate::dense_scalar::{asymmetric_dot_binary1b, dot_i8_scalar};
use crate::fusion::{
    FusionWeightsQ16, ScopeFilter, ScoreQ16, ScoredCandidate, dedup_top_k_by_url,
    freshness_score_q16, fuse_scores_q16, normalize_sparse_q16, should_fallback_to_l2,
};
use crate::hash::xxh3_64;
use crate::ident_index::{extract_query_identifiers, score_identifier_matches};
use crate::rabitq::{
    RaBitQLut, rabitq_lut_sum_u8_scalar, rabitq_record_size, score_sq4_doc_q16, sq4_record_size,
};
use crate::section_codec::{
    DecodedDocMeta, MetaSectionView, SparseSectionView, decode_body_chunk, encode_text_dense_f32,
    lookup_ident_hash_zero_copy, quantize_query_i8, tokenize_sparse_query,
};
use crate::srk_format::{DenseQuant, SectionKind, SrkVerifyError, SrkView};
use crate::tombstone::{
    DocRef, LiveDocRef, OverlayTombstones, PackGenLayer, TombstoneError, TombstoneFileView,
};

/// Pluggable dense asymmetric distance/dot-product callback for `Binary1b`, `Sq4`, and `Sq8`:
/// `(query_i8, doc_packed_bytes, quant, dense_dim) -> raw_dot_i32`.
pub type DenseAdcFn<'a> = &'a dyn Fn(&[i8], &[u8], DenseQuant, usize) -> i32;

/// Pluggable RaBitQ 4-bit nibble LUT sum callback (`(&[[u8; 16]], &[u8]) -> u32`).
pub type RaBitQLutSumFn<'a> = &'a dyn Fn(&[[u8; 16]], &[u8]) -> u32;

/// Default scalar dense ADC kernel supporting `Binary1b`, `Sq4`, and `Sq8`.
#[must_use]
pub fn default_dense_adc(q_i8: &[i8], d_bytes: &[u8], quant: DenseQuant, _dense_dim: usize) -> i32 {
    match quant {
        DenseQuant::Binary1b | DenseQuant::RaBitQ => asymmetric_dot_binary1b(q_i8, d_bytes),
        DenseQuant::Sq8 => {
            let mut acc: i32 = 0;
            for (&q, &db) in q_i8.iter().zip(d_bytes.iter()) {
                acc = acc.saturating_add(i32::from(q) * i32::from(db as i8));
            }
            acc
        }
        DenseQuant::Sq4 => {
            let n = q_i8.len().min(d_bytes.len() * 2);
            let mut acc: i32 = 0;
            for (dim, &q) in q_i8.iter().enumerate().take(n) {
                let byte = d_bytes[dim / 2];
                let nibble = if dim % 2 == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                acc = acc.saturating_add(i32::from(q) * (i32::from(nibble) - 8));
            }
            acc
        }
    }
}

/// Convenience wrapper matching `seark-core::dense_scalar::dot_i8_scalar` for pre-cast slices.
#[inline]
#[must_use]
pub fn dense_adc_i8_slice(q_i8: &[i8], d_i8: &[i8]) -> i32 {
    dot_i8_scalar(q_i8, d_i8)
}

/// Bundle of pluggable hardware-accelerated kernels injected by `seark-cli` / `seark-simd`.
#[derive(Clone, Copy)]
pub struct SearchKernels<'a> {
    pub dense_adc: DenseAdcFn<'a>,
    pub rabitq_lut_sum: RaBitQLutSumFn<'a>,
}

impl Default for SearchKernels<'static> {
    fn default() -> Self {
        Self {
            dense_adc: &default_dense_adc,
            rabitq_lut_sum: &rabitq_lut_sum_u8_scalar,
        }
    }
}

/// Error returned by the L1 search engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum L1SearchError {
    Srk(SrkVerifyError),
    Tombstone(TombstoneError),
}

impl From<SrkVerifyError> for L1SearchError {
    fn from(err: SrkVerifyError) -> Self {
        Self::Srk(err)
    }
}

impl From<TombstoneError> for L1SearchError {
    fn from(err: TombstoneError) -> Self {
        Self::Tombstone(err)
    }
}

impl fmt::Display for L1SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for L1SearchError {}

/// Ranking pipeline mode for L1 search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RankerMode {
    /// Two-stage hybrid cascade: zero-copy Section 4 Impact-BM25F+ BMW + zero-copy Section 5
    /// Identifier recall first, followed by lazy O(1) SQ4/RaBitQ dense rescoring on Stage-1
    /// candidates (falling back to full coarse dense scan only when Stage-1 recall yields `< 4`
    /// live candidates).
    #[default]
    Hybrid,
    /// Pure zero-copy Section 4 Impact-BM25F/BM25+ Block-Max WAND lexical ranker (`BM25_ONLY`,
    /// zero dense query encoding and zero dense section reads).
    Bm25,
}

impl RankerMode {
    /// Parses `"hybrid"` or `"bm25"` (case-insensitive).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        if raw.eq_ignore_ascii_case("hybrid") {
            Some(Self::Hybrid)
        } else if raw.eq_ignore_ascii_case("bm25") || raw.eq_ignore_ascii_case("bm25f") {
            Some(Self::Bm25)
        } else {
            None
        }
    }

    /// Canonical CLI/JSON string representation.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Bm25 => "bm25",
        }
    }
}

#[derive(Clone, Debug)]
struct CachedGenView<'a> {
    dense_coarse: Option<CheckedSlice<'a>>,
    dense_fine: Option<CheckedSlice<'a>>,
    sparse_view: Option<SparseSectionView<'a>>,
    ident_sec: Option<CheckedSlice<'a>>,
    meta_view: Option<MetaSectionView<'a>>,
    body_sec: Option<CheckedSlice<'a>>,
}

/// Mounted pack consisting of a Base generation (`gen_id=0`), 0..N Deltas
/// (`gen_id>=1`), pre-parsed zero-copy section views, and a validated `OverlayTombstones`.
#[derive(Clone, Debug)]
pub struct PackMount<'a> {
    pub pack_id_hash: u64,
    pub generations: Vec<SrkView<'a>>,
    pub tombstones: OverlayTombstones<'a>,
    cached_views: Vec<CachedGenView<'a>>,
}

impl<'a> PackMount<'a> {
    /// Constructs a `PackMount` from a base `.srk` view, optional delta views,
    /// and an optional `tombstones.bin` sidecar view.
    pub fn new(
        base: SrkView<'a>,
        deltas: Vec<SrkView<'a>>,
        sidecar: Option<TombstoneFileView<'a>>,
    ) -> Result<Self, L1SearchError> {
        let pack_id_hash = base.header().pack_id_hash;
        let mut generations = Vec::with_capacity(1 + deltas.len());
        generations.push(base);
        generations.extend(deltas);
        generations.sort_by_key(|g| g.header().generation_id);

        let mut layers = Vec::with_capacity(generations.len());
        let mut cached_views = Vec::with_capacity(generations.len());
        for g in &generations {
            let hdr = g.header();
            let bs = g.section_slice(SectionKind::TombstoneBitset)?;
            layers.push(PackGenLayer {
                gen_id: hdr.generation_id,
                num_docs: hdr.num_docs,
                pack_tombstones: bs,
            });
            let dense_coarse = g.section_slice(SectionKind::DenseCoarse)?;
            let dense_fine = g.section_slice(SectionKind::DenseFine)?;
            let sparse_view = match g.section_slice(SectionKind::SparseInverted)? {
                Some(sec) => SparseSectionView::parse(sec).ok(),
                None => None,
            };
            let ident_sec = g.section_slice(SectionKind::IdentifierInverted)?;
            let meta_view = match g.section_slice(SectionKind::CompactMetadata)? {
                Some(sec) => Some(MetaSectionView::parse(sec)?),
                None => None,
            };
            let body_sec = g.section_slice(SectionKind::BodyChunks)?;
            cached_views.push(CachedGenView {
                dense_coarse,
                dense_fine,
                sparse_view,
                ident_sec,
                meta_view,
                body_sec,
            });
        }

        let tombstones = OverlayTombstones::new(pack_id_hash, layers, sidecar)?;
        Ok(Self {
            pack_id_hash,
            generations,
            tombstones,
            cached_views,
        })
    }
}

/// Parameters controlling an L1 hybrid search request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchParams {
    pub query: String,
    pub top_k: usize,
    pub max_per_url: usize,
    pub now_epoch_days: u16,
    pub hard_scope_tag: Option<String>,
    pub preferred_scope_tag: Option<String>,
}

/// Per-stage wall-clock latency measurements in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchTimings {
    pub stage1_us: u64,
    pub stage2_us: u64,
    pub stage3_us: u64,
    pub total_us: u64,
}

/// Final Stage 3 search result with selectively decoded metadata and optional body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchHit {
    pub pack_id_hash: u64,
    pub doc: LiveDocRef,
    pub doc_key_hash: u64,
    pub score_q16: ScoreQ16,
    pub dense_q16: ScoreQ16,
    pub sparse_q16: ScoreQ16,
    pub ident_q16: ScoreQ16,
    pub fresh_q16: ScoreQ16,
    pub meta: DecodedDocMeta,
    pub body: Option<String>,
}

/// Response returned by [`search_packs`] / [`search_packs_with_kernels`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchResponse {
    pub hits: Vec<SearchHit>,
    pub live_candidate_count: usize,
    pub has_identifiers: bool,
    pub should_fallback_to_l2: bool,
    pub timings: SearchTimings,
}

#[derive(Clone, Copy, Debug, Default)]
struct ChannelAccum {
    dense_q16: Option<u32>,
    sparse_raw: u64,
    exact_ident_hits: usize,
    suffix_ident_hits: usize,
}

/// Min-heap entry keeping the Top-K highest `(score_q16 DESC, doc_id ASC)` dense hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DenseMinEntry {
    score_q16: u32,
    doc_id: u32,
}

impl Ord for DenseMinEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering so `BinaryHeap::peek()` is the WORST kept candidate:
        // lower `score_q16` is worse; on tie, higher `doc_id` is worse.
        other
            .score_q16
            .cmp(&self.score_q16)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for DenseMinEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn push_dense_top_k(heap: &mut BinaryHeap<DenseMinEntry>, cap: usize, doc_id: u32, score_q16: u32) {
    if score_q16 == 0 || cap == 0 {
        return;
    }
    let cand = DenseMinEntry { score_q16, doc_id };
    if heap.len() < cap {
        heap.push(cand);
    } else if let Some(&worst) = heap.peek()
        && (score_q16 > worst.score_q16 || (score_q16 == worst.score_q16 && doc_id < worst.doc_id))
    {
        let _ = heap.pop();
        heap.push(cand);
    }
}

#[inline]
/// Returns the byte stride of a single coarse dense record in Section 2 (`DenseCoarse`).
#[must_use]
pub const fn dense_coarse_bytes_per_doc(dense_dim: usize, quant: DenseQuant) -> usize {
    match quant {
        DenseQuant::Binary1b => dense_dim.div_ceil(8),
        DenseQuant::RaBitQ => rabitq_record_size(dense_dim),
        DenseQuant::Sq4 => sq4_record_size(dense_dim),
        DenseQuant::Sq8 => dense_dim,
    }
}

#[inline]
fn normalize_dense_adc_q16(raw_dot: i32, q_i8: &[i8]) -> ScoreQ16 {
    if raw_dot <= 0 {
        return ScoreQ16::ZERO;
    }
    let q_l1: i64 = q_i8.iter().map(|&v| i64::from(v.unsigned_abs())).sum();
    if q_l1 <= 0 {
        return ScoreQ16::ZERO;
    }
    let scaled = ((raw_dot as i64 as u128) * (ScoreQ16::MAX_RAW as u128)) / (q_l1 as u128);
    ScoreQ16::new_clamped(scaled as u32)
}

struct CachedDenseQuery {
    f32_vec: Vec<f32>,
    i8_vec: Option<Vec<i8>>,
    rabitq_lut: Option<RaBitQLut>,
}

impl CachedDenseQuery {
    fn build_f32_only(query: &str, dense_dim: usize) -> Self {
        let f32_vec = encode_text_dense_f32(query, dense_dim);
        Self {
            f32_vec,
            i8_vec: None,
            rabitq_lut: None,
        }
    }

    #[inline]
    fn ensure_coarse(&mut self, quant: DenseQuant) {
        match quant {
            DenseQuant::RaBitQ => {
                if self.rabitq_lut.is_none() {
                    self.rabitq_lut = Some(RaBitQLut::build(&self.f32_vec));
                }
            }
            DenseQuant::Binary1b | DenseQuant::Sq8 => {
                if self.i8_vec.is_none() {
                    self.i8_vec = Some(quantize_query_i8(&self.f32_vec));
                }
            }
            DenseQuant::Sq4 => {}
        }
    }

    #[inline]
    fn score_coarse_record(
        &mut self,
        record: &[u8],
        quant: DenseQuant,
        dense_dim: usize,
        kernels: SearchKernels<'_>,
    ) -> ScoreQ16 {
        self.ensure_coarse(quant);
        match quant {
            DenseQuant::RaBitQ => self
                .rabitq_lut
                .as_ref()
                .expect("initialized")
                .score_record_q16_with(record, kernels.rabitq_lut_sum),
            DenseQuant::Sq4 => score_sq4_doc_q16(&self.f32_vec, record),
            DenseQuant::Binary1b | DenseQuant::Sq8 => {
                let q_i8 = self.i8_vec.as_deref().expect("initialized");
                let raw = (kernels.dense_adc)(q_i8, record, quant, dense_dim);
                normalize_dense_adc_q16(raw, q_i8)
            }
        }
    }
}

/// Executes the 3-stage L1 hybrid search pipeline using a custom `DenseAdcFn`
/// and the scalar RaBitQ LUT sum kernel (`RankerMode::Hybrid`).
pub fn search_packs(
    packs: &[PackMount<'_>],
    params: &SearchParams,
    dense_adc_fn: DenseAdcFn<'_>,
) -> Result<SearchResponse, L1SearchError> {
    search_packs_with_kernels(
        packs,
        params,
        SearchKernels {
            dense_adc: dense_adc_fn,
            rabitq_lut_sum: &rabitq_lut_sum_u8_scalar,
        },
    )
}

/// Executes the 3-stage L1 hybrid search pipeline with full hardware-dispatched
/// dense ADC and RaBitQ LUT kernels (`RankerMode::Hybrid`).
pub fn search_packs_with_kernels(
    packs: &[PackMount<'_>],
    params: &SearchParams,
    kernels: SearchKernels<'_>,
) -> Result<SearchResponse, L1SearchError> {
    search_packs_with_ranker(packs, params, kernels, RankerMode::Hybrid)
}

/// Executes the L1 search pipeline under the requested [`RankerMode`] (`Hybrid` or pure `Bm25`).
pub fn search_packs_with_ranker(
    packs: &[PackMount<'_>],
    params: &SearchParams,
    kernels: SearchKernels<'_>,
    ranker: RankerMode,
) -> Result<SearchResponse, L1SearchError> {
    let t_total = Instant::now();
    let t_s1 = Instant::now();

    if params.top_k == 0 || params.max_per_url == 0 || packs.is_empty() {
        let elapsed = t_total.elapsed().as_micros() as u64;
        return Ok(SearchResponse {
            hits: Vec::new(),
            live_candidate_count: 0,
            has_identifiers: false,
            should_fallback_to_l2: true,
            timings: SearchTimings {
                stage1_us: t_s1.elapsed().as_micros() as u64,
                stage2_us: 0,
                stage3_us: 0,
                total_us: elapsed,
            },
        });
    }

    let (query_idents, has_identifiers, weights) = match ranker {
        RankerMode::Bm25 => (Vec::new(), false, FusionWeightsQ16::BM25_ONLY),
        RankerMode::Hybrid => {
            let ids = extract_query_identifiers(&params.query);
            let has_id = !ids.is_empty();
            (ids, has_id, FusionWeightsQ16::select(has_id))
        }
    };
    let query_ident_hashes: Vec<u64> = query_idents.iter().map(|s| xxh3_64(s.as_bytes())).collect();

    let mut dense_query_cache: HashMap<usize, CachedDenseQuery> = HashMap::new();

    let dense_cap = params.top_k.saturating_mul(8).max(256);
    let sparse_cap = match ranker {
        RankerMode::Bm25 => params.top_k.saturating_mul(6).max(64),
        RankerMode::Hybrid => params.top_k.saturating_mul(12).clamp(96, 128),
    };
    let dense_rescore_budget = params.top_k.saturating_mul(5).clamp(32, 64);
    let mut stage1_entries: Vec<(usize, usize, LiveDocRef, ChannelAccum, u64)> = Vec::new();

    for (pack_idx, pack) in packs.iter().enumerate() {
        for (gen_idx, srk) in pack.generations.iter().enumerate() {
            let hdr = srk.header();
            let gen_id = hdr.generation_id;
            let num_docs = hdr.num_docs;
            let dense_dim = usize::from(hdr.dense_dim);
            let cview = &pack.cached_views[gen_idx];
            let mut accums: HashMap<u32, ChannelAccum> = HashMap::with_capacity(sparse_cap);

            let mut sparse_max_dot: u64 = 0;
            if let Some(ref sparse_view) = cview.sparse_view {
                let q_terms = tokenize_sparse_query(&params.query, |h| sparse_view.idf_lookup(h));
                let (bmw_hits, max_dot) =
                    sparse_view.bmw_search_top_k_zero_copy(&q_terms, sparse_cap)?;
                sparse_max_dot = max_dot;
                for (doc_id, raw_dot) in bmw_hits {
                    if raw_dot > 0 {
                        accums.entry(doc_id).or_default().sparse_raw = raw_dot;
                    }
                }
            }

            if has_identifiers && let Some(ident_sec) = cview.ident_sec {
                let mut ident_lists: Vec<Vec<(u32, bool)>> =
                    Vec::with_capacity(query_ident_hashes.len());
                for &ih in &query_ident_hashes {
                    let postings = lookup_ident_hash_zero_copy(ident_sec, ih)?;
                    if !postings.is_empty() {
                        ident_lists.push(postings);
                    }
                }
                // Selectivity-first join: process low-df specific identifiers first, and intersect
                // broad high-df tokens (`df > 256`, e.g. 2-consonant `ph:bt` / `ph:srs`) against
                // already-admitted candidates so Stage 2 never explodes to 10k+ random docs.
                ident_lists.sort_unstable_by_key(Vec::len);
                const IDENT_DIRECT_ADMIT_DF_CAP: usize = 256;
                for postings in ident_lists {
                    if postings.len() <= IDENT_DIRECT_ADMIT_DF_CAP {
                        for (doc_id, is_exact) in postings {
                            let entry = accums.entry(doc_id).or_default();
                            if is_exact {
                                entry.exact_ident_hits += 1;
                            } else {
                                entry.suffix_ident_hits += 1;
                            }
                        }
                    } else {
                        let need_seed = accums.len() < 32;
                        let mut seeded = 0usize;
                        for (doc_id, is_exact) in postings {
                            if let Some(entry) = accums.get_mut(&doc_id) {
                                if is_exact {
                                    entry.exact_ident_hits += 1;
                                } else {
                                    entry.suffix_ident_hits += 1;
                                }
                            } else if need_seed && is_exact && seeded < 64 {
                                accums.entry(doc_id).or_default().exact_ident_hits += 1;
                                seeded += 1;
                            }
                        }
                    }
                }
            }

            let live_lexical_count = if ranker == RankerMode::Hybrid {
                accums
                    .keys()
                    .filter(|&&doc_id| {
                        !pack.tombstones.is_deleted(DocRef {
                            gen_id,
                            local_doc_id: doc_id,
                        })
                    })
                    .count()
            } else {
                0
            };

            let need_coarse_scan = ranker == RankerMode::Hybrid
                && weights.alpha() > 0
                && (num_docs <= (dense_cap as u32) || live_lexical_count == 0);

            if need_coarse_scan && let Some(dense_sec) = cview.dense_coarse {
                let stride = dense_coarse_bytes_per_doc(dense_dim, hdr.dense_quant);
                if stride > 0 {
                    let dq = dense_query_cache.entry(dense_dim).or_insert_with(|| {
                        CachedDenseQuery::build_f32_only(&params.query, dense_dim)
                    });
                    let mut heap = BinaryHeap::with_capacity(dense_cap + 1);
                    for doc_id in 0..num_docs {
                        let doc_ref = DocRef {
                            gen_id,
                            local_doc_id: doc_id,
                        };
                        if pack.tombstones.is_deleted(doc_ref) {
                            continue;
                        }
                        let off = u64::from(doc_id) * (stride as u64);
                        if let Ok(vec_slice) = dense_sec.subslice(off, stride as u64) {
                            let q16 = dq
                                .score_coarse_record(
                                    vec_slice.as_bytes(),
                                    hdr.dense_quant,
                                    dense_dim,
                                    kernels,
                                )
                                .raw();
                            push_dense_top_k(&mut heap, dense_cap, doc_id, q16);
                        }
                    }
                    for entry in heap {
                        accums.entry(entry.doc_id).or_default().dense_q16 = Some(entry.score_q16);
                    }
                }
            }

            for (local_doc_id, acc) in accums {
                if let Some(live_doc) = pack.tombstones.admit(DocRef {
                    gen_id,
                    local_doc_id,
                }) {
                    stage1_entries.push((pack_idx, gen_idx, live_doc, acc, sparse_max_dot));
                }
            }
        }
    }

    let stage1_us = t_s1.elapsed().as_micros() as u64;
    let t_s2 = Instant::now();

    let mut resolved_scopes: HashMap<(usize, usize), (Option<u16>, Option<u16>)> = HashMap::new();
    if params.hard_scope_tag.is_some() || params.preferred_scope_tag.is_some() {
        for (pack_idx, pack) in packs.iter().enumerate() {
            for (gen_idx, cview) in pack.cached_views.iter().enumerate() {
                if let Some(ref mv) = cview.meta_view {
                    let h_id = params
                        .hard_scope_tag
                        .as_deref()
                        .and_then(|t| mv.lookup_scope_tag_id(t));
                    let p_id = params
                        .preferred_scope_tag
                        .as_deref()
                        .and_then(|t| mv.lookup_scope_tag_id(t));
                    resolved_scopes.insert((pack_idx, gen_idx), (h_id, p_id));
                }
            }
        }
    }

    // Order Stage-1 candidates by lexical/identifier strength first so expensive Stage-2
    // SQ4/RaBitQ dense dot products only run on the top `dense_rescore_budget` contenders.
    if ranker == RankerMode::Hybrid && stage1_entries.len() > dense_rescore_budget {
        stage1_entries.sort_unstable_by(|a, b| {
            let id_a = a.3.exact_ident_hits * 2 + a.3.suffix_ident_hits;
            let id_b = b.3.exact_ident_hits * 2 + b.3.suffix_ident_hits;
            id_b.cmp(&id_a)
                .then_with(|| b.3.sparse_raw.cmp(&a.3.sparse_raw))
        });
    }

    let mut scored: Vec<ScoredCandidate> = Vec::with_capacity(stage1_entries.len());
    let mut cand_loc_map: HashMap<(u64, u16, u32), (usize, usize)> =
        HashMap::with_capacity(stage1_entries.len());
    let mut top1_dense = ScoreQ16::ZERO;
    let mut top1_sparse = ScoreQ16::ZERO;
    let mut top1_ident = ScoreQ16::ZERO;

    for (cand_rank, (pack_idx, gen_idx, live_doc, acc, sparse_max_dot)) in
        stage1_entries.into_iter().enumerate()
    {
        let pack = &packs[pack_idx];
        let srk = &pack.generations[gen_idx];
        let cview = &pack.cached_views[gen_idx];
        let hdr = srk.header();
        let dense_dim = usize::from(hdr.dense_dim);
        let doc_ref = live_doc.get();

        let (doc_key_hash, updated_epoch_days, scope_tag_id, hard_id, pref_id) =
            if let Some(ref mv) = cview.meta_view {
                let (h_id, p_id) = resolved_scopes
                    .get(&(pack_idx, gen_idx))
                    .copied()
                    .unwrap_or((None, None));
                if params.hard_scope_tag.is_some() && h_id.is_none() {
                    continue;
                }
                let fixed = mv.read_fixed_meta(doc_ref.local_doc_id)?;
                (
                    fixed.doc_key_hash,
                    fixed.updated_epoch_days,
                    fixed.scope_tag_id,
                    h_id,
                    p_id,
                )
            } else if params.hard_scope_tag.is_some() {
                continue;
            } else {
                let fallback_key = pack.pack_id_hash
                    ^ (u64::from(doc_ref.gen_id) << 32)
                    ^ u64::from(doc_ref.local_doc_id);
                (fallback_key, params.now_epoch_days, 0u16, None, None)
            };

        let scope_filter = ScopeFilter {
            hard_scope_tag_id: hard_id,
            preferred_scope_tag_id: pref_id,
        };
        if !scope_filter.matches_hard(scope_tag_id) {
            continue;
        }

        let dense_q16 = if weights.alpha() == 0
            || (cand_rank >= dense_rescore_budget && acc.dense_q16.is_none())
        {
            ScoreQ16::ZERO
        } else if hdr.flags.has_fine_dense()
            && let Some(fine_sec) = cview.dense_fine
        {
            let dq = dense_query_cache
                .entry(dense_dim)
                .or_insert_with(|| CachedDenseQuery::build_f32_only(&params.query, dense_dim));
            let fine_stride = sq4_record_size(dense_dim);
            let off = u64::from(doc_ref.local_doc_id) * (fine_stride as u64);
            if let Ok(rec) = fine_sec.subslice(off, fine_stride as u64) {
                score_sq4_doc_q16(&dq.f32_vec, rec.as_bytes())
            } else {
                ScoreQ16::new_clamped(acc.dense_q16.unwrap_or(0))
            }
        } else if let Some(cached_q16) = acc.dense_q16 {
            ScoreQ16::new_clamped(cached_q16)
        } else if let Some(coarse_sec) = cview.dense_coarse {
            let dq = dense_query_cache
                .entry(dense_dim)
                .or_insert_with(|| CachedDenseQuery::build_f32_only(&params.query, dense_dim));
            let stride = dense_coarse_bytes_per_doc(dense_dim, hdr.dense_quant);
            let off = u64::from(doc_ref.local_doc_id) * (stride as u64);
            if let Ok(rec) = coarse_sec.subslice(off, stride as u64) {
                dq.score_coarse_record(rec.as_bytes(), hdr.dense_quant, dense_dim, kernels)
            } else {
                ScoreQ16::ZERO
            }
        } else {
            ScoreQ16::ZERO
        };

        let sparse_q16 = normalize_sparse_q16(acc.sparse_raw, sparse_max_dot);
        let ident_q16 = if ranker == RankerMode::Bm25 {
            ScoreQ16::ZERO
        } else {
            score_identifier_matches(
                query_idents.len(),
                acc.exact_ident_hits,
                acc.suffix_ident_hits,
            )
        };
        let fresh_q16 = if weights.delta() == 0 {
            ScoreQ16::ZERO
        } else {
            freshness_score_q16(
                updated_epoch_days,
                params.now_epoch_days,
                scope_tag_id,
                pref_id,
            )
        };
        let total_q16 = fuse_scores_q16(weights, dense_q16, sparse_q16, ident_q16, fresh_q16);

        if dense_q16 > top1_dense {
            top1_dense = dense_q16;
        }
        if sparse_q16 > top1_sparse {
            top1_sparse = sparse_q16;
        }
        if ident_q16 > top1_ident {
            top1_ident = ident_q16;
        }

        cand_loc_map.insert(
            (pack.pack_id_hash, doc_ref.gen_id, doc_ref.local_doc_id),
            (pack_idx, gen_idx),
        );
        scored.push(ScoredCandidate {
            pack_id_hash: pack.pack_id_hash,
            doc: live_doc,
            doc_key_hash,
            scope_tag_id,
            score_q16: total_q16,
            dense_q16,
            sparse_q16,
            ident_q16,
            fresh_q16,
            sparse_raw: acc.sparse_raw,
        });
    }

    let live_candidate_count = scored.len();
    let stage2_us = t_s2.elapsed().as_micros() as u64;
    let t_s3 = Instant::now();

    let winners = dedup_top_k_by_url(scored, params.top_k, params.max_per_url);
    let fallback = should_fallback_to_l2(live_candidate_count, top1_dense, top1_sparse, top1_ident);

    let mut hits = Vec::with_capacity(winners.len());
    for w in winners {
        let doc_ref = w.doc.get();
        let (pack_idx, gen_idx) =
            cand_loc_map[&(w.pack_id_hash, doc_ref.gen_id, doc_ref.local_doc_id)];
        let cview = &packs[pack_idx].cached_views[gen_idx];

        let meta = if let Some(ref mv) = cview.meta_view {
            mv.decode_doc_meta(doc_ref.local_doc_id)?
        } else {
            DecodedDocMeta {
                url: String::new(),
                anchor: String::new(),
                title: String::new(),
                breadcrumb: String::new(),
                doc_type: String::new(),
                scope_tag: String::new(),
                scope_tag_id: w.scope_tag_id,
                updated_epoch_days: params.now_epoch_days,
                doc_key_hash: w.doc_key_hash,
            }
        };

        let body = if let Some(body_sec) = cview.body_sec {
            Some(decode_body_chunk(body_sec, doc_ref.local_doc_id)?)
        } else {
            None
        };

        hits.push(SearchHit {
            pack_id_hash: w.pack_id_hash,
            doc: w.doc,
            doc_key_hash: w.doc_key_hash,
            score_q16: w.score_q16,
            dense_q16: w.dense_q16,
            sparse_q16: w.sparse_q16,
            ident_q16: w.ident_q16,
            fresh_q16: w.fresh_q16,
            meta,
            body,
        });
    }

    let stage3_us = t_s3.elapsed().as_micros() as u64;
    let total_us = t_total.elapsed().as_micros() as u64;

    Ok(SearchResponse {
        hits,
        live_candidate_count,
        has_identifiers,
        should_fallback_to_l2: fallback,
        timings: SearchTimings {
            stage1_us,
            stage2_us,
            stage3_us,
            total_us,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rabitq::{encode_rabitq_doc, encode_sq4_doc};
    use crate::section_codec::{
        DocMetaInput, build_body_section, build_ident_section, build_metadata_section,
        build_sparse_section, tokenize_sparse_terms,
    };
    use crate::srk_format::SrkFlags;
    use crate::srk_writer::{SrkBuilder, SrkPackMeta, SrkSectionInput};
    use crate::tombstone::TombstoneFileBuilder;

    fn build_test_pack(
        pack_id_hash: u64,
        gen_id: u16,
        docs: &[(&str, &str, &str, u16)], // (url, title, body, epoch_days)
        scope_tag: &str,
    ) -> Vec<u8> {
        let num_docs = docs.len() as u32;
        let dense_dim = 128u16;
        let flags_bits = SrkFlags::HAS_BODY_CHUNKS
            | SrkFlags::HAS_FINE_DENSE
            | SrkFlags::UNIT_NORM_DENSE
            | if gen_id > 0 { SrkFlags::IS_DELTA } else { 0 };
        let flags = SrkFlags::from_bits(flags_bits).unwrap();

        let meta = SrkPackMeta {
            flags,
            num_docs,
            dense_dim,
            dense_quant: DenseQuant::RaBitQ,
            model_id_hash: 0xCAFE_BABE_1234_5678,
            generation_id: gen_id,
            pack_id_hash,
        };

        let mut builder = SrkBuilder::new();
        let tomb_bytes = vec![0u8; (num_docs as usize).div_ceil(8)];
        builder.add_section(SrkSectionInput {
            kind: SectionKind::TombstoneBitset,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: tomb_bytes,
        });

        let mut dense_coarse_bytes = Vec::new();
        let mut dense_fine_bytes = Vec::new();
        let mut sparse_docs = Vec::new();
        let mut ident_strings = Vec::new();
        let mut meta_inputs = Vec::new();
        let mut bodies = Vec::new();

        for &(url, title, body, epoch_days) in docs {
            let full_text = format!("{title} {body}");
            let emb = encode_text_dense_f32(&full_text, usize::from(dense_dim));
            dense_coarse_bytes.extend_from_slice(&encode_rabitq_doc(&emb));
            dense_fine_bytes.extend_from_slice(&encode_sq4_doc(&emb));
            sparse_docs.push(tokenize_sparse_terms(&full_text));
            ident_strings.push(full_text);
            meta_inputs.push(DocMetaInput {
                url: url.to_string(),
                anchor: String::new(),
                title: title.to_string(),
                breadcrumb: "Docs".to_string(),
                doc_type: "guide".to_string(),
                updated_epoch_days: epoch_days,
                scope_tag: scope_tag.to_string(),
            });
            bodies.push(body);
        }

        builder.add_section(SrkSectionInput {
            kind: SectionKind::DenseCoarse,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: dense_coarse_bytes,
        });
        builder.add_section(SrkSectionInput {
            kind: SectionKind::DenseFine,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: dense_fine_bytes,
        });
        let sparse_sec = build_sparse_section(&sparse_docs);
        builder.add_section(SrkSectionInput {
            kind: SectionKind::SparseInverted,
            flags: 0,
            elem_count: 0,
            payload: sparse_sec,
        });
        let ident_refs: Vec<&str> = ident_strings.iter().map(String::as_str).collect();
        let (ident_count, ident_sec) = build_ident_section(&ident_refs);
        builder.add_section(SrkSectionInput {
            kind: SectionKind::IdentifierInverted,
            flags: 0,
            elem_count: ident_count,
            payload: ident_sec,
        });
        let meta_sec = build_metadata_section(&meta_inputs);
        builder.add_section(SrkSectionInput {
            kind: SectionKind::CompactMetadata,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: meta_sec,
        });
        let body_sec = build_body_section(&bodies);
        builder.add_section(SrkSectionInput {
            kind: SectionKind::BodyChunks,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: body_sec,
        });

        builder.build(&meta).unwrap()
    }

    #[test]
    fn three_stage_l1_search_rabitq_sq4_with_tombstone_and_dedup() {
        let pack_id = 0xDEAD_BEEF_0000_0001u64;
        let base_docs = [
            (
                "https://docs.example.com/net#1",
                "IPv4 networking guide",
                "Using std::net::Ipv4Addr for socket binding",
                20_100,
            ),
            (
                "https://docs.example.com/net#2",
                "IPv4 address parsing",
                "Parse std::net::Ipv4Addr from string",
                20_101,
            ),
            (
                "https://docs.example.com/net#3",
                "IPv4 loopback notes",
                "Loopback std::net::Ipv4Addr example",
                20_102,
            ),
            (
                "https://docs.example.com/deleted",
                "Deleted doc",
                "Using std::net::Ipv4Addr deleted entry",
                20_105,
            ),
        ];
        let delta_docs = [(
            "https://docs.example.com/delta",
            "Delta errno guide",
            "Handling EINVAL error code in delta pack",
            20_200,
        )];

        let base_bytes = build_test_pack(pack_id, 0, &base_docs, "rust");
        let delta_bytes = build_test_pack(pack_id, 1, &delta_docs, "rust");

        let mut tb = TombstoneFileBuilder::new(pack_id, 1);
        tb.add_generation(0, 4, &[3]).unwrap();
        let tombs_bytes = tb.build().unwrap();

        let base_view = SrkView::parse(&base_bytes).unwrap();
        let delta_view = SrkView::parse(&delta_bytes).unwrap();
        let tombs_view = TombstoneFileView::parse(&tombs_bytes).unwrap();

        let mount = PackMount::new(base_view, vec![delta_view], Some(tombs_view)).unwrap();

        let params = SearchParams {
            query: "std::net::Ipv4Addr socket".to_string(),
            top_k: 5,
            max_per_url: 2,
            now_epoch_days: 20_210,
            hard_scope_tag: Some("rust".to_string()),
            preferred_scope_tag: None,
        };

        let resp = search_packs(std::slice::from_ref(&mount), &params, &default_dense_adc).unwrap();
        assert!(resp.has_identifiers);
        assert!(resp.live_candidate_count >= 3);
        assert!(
            resp.hits
                .iter()
                .all(|h| !(h.doc.get().gen_id == 0 && h.doc.get().local_doc_id == 3))
        );
        let net_count = resp
            .hits
            .iter()
            .filter(|h| h.meta.url.starts_with("https://docs.example.com/net"))
            .count();
        assert!(net_count <= 2);
        assert!(resp.hits[0].body.is_some());
        assert!(resp.hits[0].dense_q16.raw() > 0);

        let bm25_resp = search_packs_with_ranker(
            &[mount],
            &params,
            SearchKernels::default(),
            RankerMode::Bm25,
        )
        .unwrap();
        assert!(!bm25_resp.has_identifiers);
        assert!(!bm25_resp.hits.is_empty());
        assert_eq!(bm25_resp.hits[0].dense_q16, ScoreQ16::ZERO);
        assert_eq!(bm25_resp.hits[0].ident_q16, ScoreQ16::ZERO);
        assert_eq!(bm25_resp.hits[0].score_q16, bm25_resp.hits[0].sparse_q16);
        assert!(
            bm25_resp
                .hits
                .iter()
                .all(|h| !(h.doc.get().gen_id == 0 && h.doc.get().local_doc_id == 3))
        );
    }
}
