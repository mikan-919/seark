// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in L2 External JSON Search Meta-Aggregator Core (`#![forbid(unsafe_code)]`, `std`-only):
//! - Strict offline/confidence dispatch gate (`L2Mode`, `L2TimeRange`, `should_dispatch_l2_kernel`)
//! - Zero-float Q0.16 Weighted Reciprocal Rank Fusion (RRF) & permutation-invariant consensus kernel
//! - Canonical HTTP(S) URL deduplication, per-host dispersion, and P2-verified `SearchResponse` synthesis
//! - Local-provenance-preserving L0/L1 + L2 response merger and Kani Proof Obligation **P10** harnesses.

use std::collections::{BTreeMap, HashMap};

use crate::checked_slice::CheckedSlice;
use crate::fusion::{ScoreQ16, freshness_score_q16};
use crate::l1_engine::{SearchHit, SearchResponse, SearchTimings};
use crate::mcp_session::canonicalize_http_url;
use crate::section_codec::{DecodedDocMeta, canonicalize_url_key_hash};
use crate::tombstone::{DocRef, OverlayTombstones, PackGenLayer};

/// Reserved `gen_id` (`65,534`) identifying L2 external JSON meta-search hits
/// (distinct from `.srk` base `0`, `.srk` deltas `1..=65,533`, and L0 working memory `65,535`).
pub const L2_META_GEN_ID: u16 = u16::MAX - 1;

/// Deterministic `pack_id_hash` tag (`"SRKL2WEB"`) identifying L2 external JSON meta-search hits.
pub const L2_META_PACK_ID_HASH: u64 = 0x5352_4B4C_3257_4542;

/// Default RRF rank-smoothing constant `k = 15` (`k + 1 = 16`, exact power-of-two numerator scale).
pub const DEFAULT_L2_RRF_K: u32 = 15;

/// Default Q0.16 local L0/L1 confidence floor (`27,000` ~= `0.412`) below which `L2Mode::Auto`
/// dispatches external JSON search providers.
pub const DEFAULT_L2_AUTO_MIN_SCORE_Q16: u32 = 27_000;

/// Default Q0.16 trust ceiling (`58,982` ~= `0.9000`) applied to external L2 RRF consensus hits
/// so exact (`1.0000`) verified local L0/L1 identifier matches naturally outrank untrusted web hits.
pub const DEFAULT_L2_TRUST_CAP_Q16: u32 = 58_982;

/// Default maximum L2 hits retained from a single external DNS host (`3`).
pub const DEFAULT_L2_MAX_PER_HOST: usize = 3;

/// Maximum external JSON providers fused in a single meta-search query.
pub const MAX_L2_PROVIDERS: usize = 16;

/// Returns `true` iff `hit` originated from the L2 external JSON meta-aggregator.
#[inline]
#[must_use]
pub const fn is_l2_web_hit(hit: &SearchHit) -> bool {
    hit.doc.get().gen_id == L2_META_GEN_ID && hit.pack_id_hash == L2_META_PACK_ID_HASH
}

/// Opt-in execution policy for L2 external JSON search providers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum L2Mode {
    /// Strictly offline: zero external search requests are ever dispatched (default).
    #[default]
    Off,
    /// Dispatches L2 external JSON providers **only** when local L0/L1 confidence is below floor
    /// or fails a requested `L2TimeRange` freshness requirement.
    Auto,
    /// Always dispatches configured L2 external JSON providers and fuses them with local L0/L1 hits.
    Always,
}

impl L2Mode {
    /// Parses a case-insensitive mode token (`"off"`, `"auto"`, `"always"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" | "disabled" => Some(Self::Off),
            "auto" | "fallback" => Some(Self::Auto),
            "always" | "on" | "true" | "1" | "force" => Some(Self::Always),
            _ => None,
        }
    }

    /// Canonical lowercase representation of `self`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Always => "always",
        }
    }
}

/// Optional recency window requested by a caller (`docs/SPEC.md` Section 4.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum L2TimeRange {
    /// No recency constraint.
    #[default]
    Any,
    /// Last 24 hours (`<= 1` epoch day).
    Day,
    /// Last 7 days (`<= 7` epoch days).
    Week,
    /// Last 31 days (`<= 31` epoch days).
    Month,
    /// Last 366 days (`<= 366` epoch days).
    Year,
}

impl L2TimeRange {
    /// Parses a case-insensitive recency token (`"any"`, `"day"`, `"week"`, `"month"`, `"year"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "any" | "all" | "none" => Some(Self::Any),
            "day" | "d" | "24h" | "pd" => Some(Self::Day),
            "week" | "w" | "7d" | "pw" => Some(Self::Week),
            "month" | "m" | "30d" | "31d" | "pm" => Some(Self::Month),
            "year" | "y" | "365d" | "py" => Some(Self::Year),
            _ => None,
        }
    }

    /// Canonical lowercase string representation.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::Day => "day",
            Self::Week => "week",
            Self::Month => "month",
            Self::Year => "year",
        }
    }

    /// Maximum allowed age in epoch days before a local pack hit is treated as stale.
    #[inline]
    #[must_use]
    pub const fn max_age_days(self) -> Option<u16> {
        match self {
            Self::Any => None,
            Self::Day => Some(1),
            Self::Week => Some(7),
            Self::Month => Some(31),
            Self::Year => Some(366),
        }
    }
}

/// Returns `true` iff `time_range` specifies a finite recency bound and the newest local hit
/// is absent or older than `time_range.max_age_days()`.
#[inline]
#[must_use]
pub const fn is_local_top_stale(
    time_range: L2TimeRange,
    now_epoch_days: u16,
    newest_local_hit_epoch_days: Option<u16>,
) -> bool {
    let Some(max_days) = time_range.max_age_days() else {
        return false;
    };
    let Some(hit_days) = newest_local_hit_epoch_days else {
        return true;
    };
    now_epoch_days.saturating_sub(hit_days) > max_days
}

/// Pure, stack-verifiable L2 dispatch decision kernel (Kani Proof Obligation **P10a**).
///
/// Guarantees:
/// 1. `mode == L2Mode::Off` or `configured_provider_count == 0` => **unconditionally `false`**
///    (strict offline / zero-telemetry invariant).
/// 2. `mode == L2Mode::Auto` => `false` whenever local L0/L1 produced at least one candidate,
///    did not trigger Section 4.2 channel-level L2 fallback, achieved `local_top1_score_q16 >= min_local_score_q16`,
///    and satisfied `freshness_stale == false`.
/// 3. `mode == L2Mode::Always` and `configured_provider_count > 0` => `true`.
#[inline]
#[must_use]
pub const fn should_dispatch_l2_kernel(
    mode: L2Mode,
    configured_provider_count: usize,
    local_live_candidates: usize,
    local_should_fallback_to_l2: bool,
    local_top1_score_q16: u32,
    min_local_score_q16: u32,
    freshness_stale: bool,
) -> bool {
    if configured_provider_count == 0 {
        return false;
    }
    match mode {
        L2Mode::Off => false,
        L2Mode::Always => true,
        L2Mode::Auto => {
            local_live_candidates == 0
                || local_should_fallback_to_l2
                || local_top1_score_q16 < min_local_score_q16
                || freshness_stale
        }
    }
}

/// Structured explanation returned by [`evaluate_l2_gate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2GateOutcome {
    pub should_dispatch: bool,
    pub reason: &'static str,
    pub local_top1_q16: u32,
    pub freshness_stale: bool,
}

/// Evaluates whether external L2 JSON providers should be queried given the local L0+L1 [`SearchResponse`].
#[must_use]
pub fn evaluate_l2_gate(
    mode: L2Mode,
    configured_provider_count: usize,
    local_resp: &SearchResponse,
    min_local_score_q16: u32,
    time_range: L2TimeRange,
    now_epoch_days: u16,
) -> L2GateOutcome {
    let local_top1_q16 = local_resp.hits.first().map_or(0, |h| h.score_q16.raw());
    let newest_local_days = local_resp
        .hits
        .iter()
        .map(|h| h.meta.updated_epoch_days)
        .max();
    let freshness_stale = is_local_top_stale(time_range, now_epoch_days, newest_local_days);

    let should_dispatch = should_dispatch_l2_kernel(
        mode,
        configured_provider_count,
        local_resp.live_candidate_count,
        local_resp.should_fallback_to_l2,
        local_top1_q16,
        min_local_score_q16,
        freshness_stale,
    );

    let reason = if mode == L2Mode::Off {
        "l2_disabled"
    } else if configured_provider_count == 0 {
        "no_l2_providers_configured"
    } else if mode == L2Mode::Always {
        "l2_always"
    } else if !should_dispatch {
        "local_l0_l1_sufficient"
    } else if local_resp.live_candidate_count == 0 {
        "no_local_candidates"
    } else if freshness_stale {
        "local_freshness_stale"
    } else if local_resp.should_fallback_to_l2 {
        "local_channel_fallback"
    } else {
        "local_top1_below_floor"
    };

    L2GateOutcome {
        should_dispatch,
        reason,
        local_top1_q16,
        freshness_stale,
    }
}

/// Computes the normalized single-provider Q0.16 reciprocal-rank curve:
///
/// - `rank_1based == 0` => `0`
/// - `rank_1based == 1` => `65,536` (`1.0`)
/// - `rank_1based >= 2` => `floor(((k + 1) * 65,536) / (k + rank_1based))` in `[0, 65,535]`,
///   with `k` clamped to `[1, 1024]`.
#[inline]
#[must_use]
pub const fn rrf_rank_curve_q16(k: u32, rank_1based: u32) -> ScoreQ16 {
    if rank_1based == 0 {
        return ScoreQ16::ZERO;
    }
    if rank_1based == 1 {
        return ScoreQ16::ONE;
    }
    let kk = if k == 0 {
        1
    } else if k > 1024 {
        1024
    } else {
        k
    };
    let num = ((kk as u64) + 1) << 16;
    let den = (kk as u64) + (rank_1based as u64);
    let q = (num / den) as u32;
    ScoreQ16::new_clamped(q)
}

/// Scales a provider's Q0.16 rank score by its Q0.16 provider weight (`0..=65,536`).
#[inline]
#[must_use]
pub const fn apply_provider_weight_q16(weight_q16: u32, rank_q16: ScoreQ16) -> u32 {
    let w = if weight_q16 > ScoreQ16::MAX_RAW {
        ScoreQ16::MAX_RAW
    } else {
        weight_q16
    };
    (((w as u64) * (rank_q16.raw() as u64)) >> 16) as u32
}

/// Order-independent (commutative), consensus-boosting Q0.16 multi-provider fusion kernel
/// (Kani Proof Obligation **P10b**).
///
/// Given per-provider weighted terms `t_j in [0, 65,536]`:
/// - `t_max = max_j clamp(t_j, 0, 65_536)`
/// - `s_rest = (sum_j clamp(t_j, 0, 65_536)) - t_max`
/// - `fused = ((t_max * 3) >> 2) + min(16_384, s_rest >> 2)`
#[inline]
#[must_use]
pub const fn fuse_provider_terms_q16_kernel(terms: &[u32]) -> u32 {
    let mut t_max: u32 = 0;
    let mut total: u64 = 0;
    let mut i = 0usize;
    while i < terms.len() {
        let raw = terms[i];
        let clamped = if raw > ScoreQ16::MAX_RAW {
            ScoreQ16::MAX_RAW
        } else {
            raw
        };
        if clamped > t_max {
            t_max = clamped;
        }
        total += clamped as u64;
        i += 1;
    }
    let s_rest = total - (t_max as u64);
    let base = ((t_max * 3) >> 2) as u64;
    let bonus_raw = s_rest >> 2;
    let bonus = if bonus_raw > 16_384 {
        16_384
    } else {
        bonus_raw
    };
    (base + bonus) as u32
}

/// Applies the Q0.16 external-trust ceiling (`trust_cap_q16 in [0, 65,536]`) to a raw fused RRF score.
#[inline]
#[must_use]
pub const fn apply_l2_trust_cap_q16(raw_fused_q16: u32, trust_cap_q16: u32) -> ScoreQ16 {
    let f = if raw_fused_q16 > ScoreQ16::MAX_RAW {
        ScoreQ16::MAX_RAW
    } else {
        raw_fused_q16
    };
    let cap = if trust_cap_q16 > ScoreQ16::MAX_RAW {
        ScoreQ16::MAX_RAW
    } else {
        trust_cap_q16
    };
    let scaled = (((f as u64) * (cap as u64)) >> 16) as u32;
    ScoreQ16::new_clamped(scaled)
}

/// Single raw search item returned by an external L2 JSON search provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L2RawHit {
    pub provider_id: String,
    pub provider_weight_q16: u32,
    pub rank_1based: u32,
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub published_epoch_days: Option<u16>,
    pub domain_tag: String,
}

/// Configuration for [`fuse_l2_provider_hits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2FusionConfig {
    pub rrf_k: u32,
    pub trust_cap_q16: u32,
    pub top_k: usize,
    pub max_per_host: usize,
    pub now_epoch_days: u16,
}

impl Default for L2FusionConfig {
    fn default() -> Self {
        Self {
            rrf_k: DEFAULT_L2_RRF_K,
            trust_cap_q16: DEFAULT_L2_TRUST_CAP_Q16,
            top_k: 10,
            max_per_host: DEFAULT_L2_MAX_PER_HOST,
            now_epoch_days: 20_500,
        }
    }
}

/// Canonicalized, multi-provider RRF-fused external L2 hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L2FusedHit {
    pub canonical_url: String,
    pub host: String,
    pub doc_key_hash: u64,
    pub score_q16: ScoreQ16,
    pub raw_rrf_q16: ScoreQ16,
    pub fresh_q16: ScoreQ16,
    pub provider_count: usize,
    pub providers: Vec<String>,
    pub best_rank_1based: u32,
    pub title: String,
    pub snippet: String,
    pub updated_epoch_days: u16,
    pub scope_tag: String,
}

fn extract_canonical_host(canonical_url: &str) -> String {
    let after_scheme = canonical_url
        .split_once("://")
        .map_or(canonical_url, |(_, rest)| rest);
    let authority = after_scheme
        .split('/')
        .next()
        .unwrap_or(after_scheme)
        .trim();
    if let Some(after_bracket) = authority.strip_prefix('[')
        && let Some((v6, _)) = after_bracket.split_once(']')
    {
        return format!("[{v6}]");
    }
    authority
        .split_once(':')
        .map_or(authority, |(h, _)| h)
        .to_owned()
}

/// Canonicalizes, per-provider deduplicates, and fuses raw external JSON provider hits via
/// Q0.16 Weighted Reciprocal Rank Fusion (`#![forbid(unsafe_code)]`, `RandomState`-free ordering).
#[must_use]
pub fn fuse_l2_provider_hits(raw_hits: &[L2RawHit], cfg: &L2FusionConfig) -> Vec<L2FusedHit> {
    if raw_hits.is_empty() || cfg.top_k == 0 {
        return Vec::new();
    }

    struct UrlBucket {
        host: String,
        per_provider: BTreeMap<String, (u32, u32)>,
        best_meta_key: (u32, u32),
        title: String,
        snippet: String,
        updated_epoch_days: Option<u16>,
        scope_tag: String,
    }

    let mut buckets: BTreeMap<String, UrlBucket> = BTreeMap::new();

    for item in raw_hits {
        if item.rank_1based == 0 || item.provider_id.trim().is_empty() {
            continue;
        }
        let Ok(canonical_url) = canonicalize_http_url(item.url.trim()) else {
            continue;
        };
        let rank_q16 = rrf_rank_curve_q16(cfg.rrf_k, item.rank_1based);
        let term_q16 = apply_provider_weight_q16(item.provider_weight_q16, rank_q16);
        if term_q16 == 0 {
            continue;
        }

        let clean_provider = item.provider_id.trim().to_ascii_lowercase();
        let clean_title = item.title.trim();
        let clean_snippet = item.snippet.trim();
        let meta_priority = (term_q16, u32::MAX - item.rank_1based);

        let bucket = buckets
            .entry(canonical_url.clone())
            .or_insert_with(|| UrlBucket {
                host: extract_canonical_host(&canonical_url),
                per_provider: BTreeMap::new(),
                best_meta_key: (0, 0),
                title: String::new(),
                snippet: String::new(),
                updated_epoch_days: None,
                scope_tag: String::new(),
            });

        if bucket.per_provider.len() < MAX_L2_PROVIDERS
            || bucket.per_provider.contains_key(&clean_provider)
        {
            bucket
                .per_provider
                .entry(clean_provider)
                .and_modify(|(prev_term, prev_rank)| {
                    if term_q16 > *prev_term
                        || (term_q16 == *prev_term && item.rank_1based < *prev_rank)
                    {
                        *prev_term = term_q16;
                        *prev_rank = item.rank_1based;
                    }
                })
                .or_insert((term_q16, item.rank_1based));
        }

        if meta_priority >= bucket.best_meta_key {
            bucket.best_meta_key = meta_priority;
            if !clean_title.is_empty() {
                bucket.title = clean_title.to_owned();
            }
            if !clean_snippet.is_empty() && clean_snippet.len() >= bucket.snippet.len() / 2 {
                bucket.snippet = clean_snippet.to_owned();
            }
            if !item.domain_tag.trim().is_empty() {
                bucket.scope_tag = item.domain_tag.trim().to_owned();
            }
        } else {
            if bucket.title.is_empty() && !clean_title.is_empty() {
                bucket.title = clean_title.to_owned();
            }
            if bucket.snippet.is_empty() && !clean_snippet.is_empty() {
                bucket.snippet = clean_snippet.to_owned();
            }
            if bucket.scope_tag.is_empty() && !item.domain_tag.trim().is_empty() {
                bucket.scope_tag = item.domain_tag.trim().to_owned();
            }
        }

        if let Some(d) = item.published_epoch_days {
            bucket.updated_epoch_days = Some(bucket.updated_epoch_days.map_or(d, |cur| cur.max(d)));
        }
    }

    let mut fused: Vec<L2FusedHit> = Vec::with_capacity(buckets.len());
    for (canonical_url, b) in buckets {
        if b.per_provider.is_empty() {
            continue;
        }
        let mut terms = Vec::with_capacity(b.per_provider.len());
        let mut providers = Vec::with_capacity(b.per_provider.len());
        let mut best_rank = u32::MAX;
        for (pid, (term, r)) in &b.per_provider {
            terms.push(*term);
            providers.push(pid.clone());
            if *r < best_rank {
                best_rank = *r;
            }
        }
        let raw_rrf = fuse_provider_terms_q16_kernel(&terms);
        let score_q16 = apply_l2_trust_cap_q16(raw_rrf, cfg.trust_cap_q16);
        let updated_epoch_days = b.updated_epoch_days.unwrap_or(cfg.now_epoch_days);
        let fresh_q16 = freshness_score_q16(updated_epoch_days, cfg.now_epoch_days, 0, None);
        let doc_key_hash = canonicalize_url_key_hash(&canonical_url);
        let title = if b.title.is_empty() {
            canonical_url.clone()
        } else {
            b.title
        };
        let scope_tag = if b.scope_tag.is_empty() {
            "l2-web".to_owned()
        } else {
            b.scope_tag
        };

        fused.push(L2FusedHit {
            canonical_url,
            host: b.host,
            doc_key_hash,
            score_q16,
            raw_rrf_q16: ScoreQ16::new_clamped(raw_rrf),
            fresh_q16,
            provider_count: providers.len(),
            providers,
            best_rank_1based: best_rank,
            title,
            snippet: b.snippet,
            updated_epoch_days,
            scope_tag,
        });
    }

    fused.sort_by(|a, b| {
        b.score_q16
            .raw()
            .cmp(&a.score_q16.raw())
            .then_with(|| b.provider_count.cmp(&a.provider_count))
            .then_with(|| a.best_rank_1based.cmp(&b.best_rank_1based))
            .then_with(|| a.canonical_url.cmp(&b.canonical_url))
    });

    let max_host = cfg.max_per_host.max(1);
    let mut host_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut out = Vec::with_capacity(cfg.top_k.min(fused.len()));
    for hit in fused {
        let cnt = host_counts.entry(hit.host.clone()).or_insert(0);
        if *cnt >= max_host {
            continue;
        }
        *cnt += 1;
        out.push(hit);
        if out.len() >= cfg.top_k {
            break;
        }
    }
    out
}

/// Materializes fused L2 external hits into a P2-verified [`SearchResponse`] (`L2_META_GEN_ID`).
#[must_use]
pub fn l2_fused_to_search_response(
    fused_hits: &[L2FusedHit],
    elapsed_us: u64,
    has_identifiers: bool,
) -> SearchResponse {
    if fused_hits.is_empty() {
        return SearchResponse {
            hits: Vec::new(),
            live_candidate_count: 0,
            has_identifiers,
            should_fallback_to_l2: false,
            timings: SearchTimings {
                stage1_us: elapsed_us,
                stage2_us: 0,
                stage3_us: 0,
                total_us: elapsed_us,
            },
        };
    }

    let base_dummy_tb = [0xFFu8; 1];
    let num_docs = u32::try_from(fused_hits.len()).unwrap_or(u32::MAX);
    let bitset_bytes = vec![0u8; (fused_hits.len().div_ceil(8)).max(8)];
    let overlay = OverlayTombstones::new(
        L2_META_PACK_ID_HASH,
        vec![
            PackGenLayer {
                gen_id: 0,
                num_docs: 1,
                pack_tombstones: Some(CheckedSlice::new(&base_dummy_tb)),
            },
            PackGenLayer {
                gen_id: L2_META_GEN_ID,
                num_docs,
                pack_tombstones: Some(CheckedSlice::new(&bitset_bytes)),
            },
        ],
        None,
    )
    .expect("all-zero ephemeral L2 overlay layer valid");

    let mut hits = Vec::with_capacity(fused_hits.len());
    for (idx, fh) in fused_hits.iter().enumerate() {
        let local_doc_id = u32::try_from(idx).unwrap_or(0);
        let Some(live_doc) = overlay.admit(DocRef {
            gen_id: L2_META_GEN_ID,
            local_doc_id,
        }) else {
            continue;
        };
        let breadcrumb = format!(
            "L2-JSON[{} r#{}]",
            fh.providers.join("+"),
            fh.best_rank_1based
        );
        let body = (!fh.snippet.is_empty()).then(|| fh.snippet.clone());
        hits.push(SearchHit {
            pack_id_hash: L2_META_PACK_ID_HASH,
            doc: live_doc,
            doc_key_hash: fh.doc_key_hash,
            score_q16: fh.score_q16,
            dense_q16: ScoreQ16::ZERO,
            sparse_q16: fh.raw_rrf_q16,
            ident_q16: ScoreQ16::ZERO,
            fresh_q16: fh.fresh_q16,
            meta: DecodedDocMeta {
                url: fh.canonical_url.clone(),
                anchor: String::new(),
                title: fh.title.clone(),
                breadcrumb,
                doc_type: "web_json".to_owned(),
                scope_tag: fh.scope_tag.clone(),
                scope_tag_id: 1,
                updated_epoch_days: fh.updated_epoch_days,
                doc_key_hash: fh.doc_key_hash,
            },
            body,
        });
    }

    let count = hits.len();
    SearchResponse {
        hits,
        live_candidate_count: count,
        has_identifiers,
        should_fallback_to_l2: false,
        timings: SearchTimings {
            stage1_us: elapsed_us,
            stage2_us: 0,
            stage3_us: 0,
            total_us: elapsed_us,
        },
    }
}

/// Pure stack-verifiable local-provenance + URL-multiplicity selection kernel
/// (Kani Proof Obligation **P10c**).
pub fn select_local_and_l2_slots_kernel(
    candidates: &[(u64, bool)],
    top_k: usize,
    max_per_url: usize,
    suppress_l2_on_local_url_match: bool,
    out_selected: &mut [bool],
) -> usize {
    let n = if candidates.len() < out_selected.len() {
        candidates.len()
    } else {
        out_selected.len()
    };
    let mut k = 0usize;
    while k < out_selected.len() {
        out_selected[k] = false;
        k += 1;
    }
    if top_k == 0 || max_per_url == 0 || n == 0 {
        return 0;
    }

    let mut selected_count = 0usize;
    let mut i = 0usize;
    while i < n {
        if selected_count >= top_k {
            break;
        }
        let (key_i, is_local_i) = candidates[i];

        let mut blocked_by_local = false;
        if suppress_l2_on_local_url_match && !is_local_i {
            let mut j = 0usize;
            while j < n {
                if candidates[j].1 && candidates[j].0 == key_i {
                    blocked_by_local = true;
                    break;
                }
                j += 1;
            }
        }

        if !blocked_by_local {
            let mut prior_same_url = 0usize;
            let mut p = 0usize;
            while p < i {
                if out_selected[p] && candidates[p].0 == key_i {
                    prior_same_url += 1;
                }
                p += 1;
            }
            if prior_same_url < max_per_url {
                out_selected[i] = true;
                selected_count += 1;
            }
        }
        i += 1;
    }
    selected_count
}

/// Merges verified local L0/L1 search hits with external L2 JSON meta-search hits.
///
/// - Any L2 hit whose canonical URL (`doc_key_hash`) is already present in verified local L0/L1 hits
///   is suppressed so local offline `full_text` / workspace provenance always wins.
/// - Enforces `max_per_url` and `top_k` deterministically via [`select_local_and_l2_slots_kernel`].
#[must_use]
pub fn merge_local_and_l2_responses(
    local: SearchResponse,
    l2: SearchResponse,
    top_k: usize,
    max_per_url: usize,
) -> SearchResponse {
    if l2.hits.is_empty() {
        return local;
    }
    if local.hits.is_empty() {
        let mut out = l2;
        out.hits.truncate(top_k.max(1));
        return out;
    }

    let cap_k = top_k.max(1);
    let cap_url = max_per_url.max(1);

    let local_url_hashes: HashMap<u64, bool> =
        local.hits.iter().map(|h| (h.doc_key_hash, true)).collect();

    let mut combined: Vec<SearchHit> = Vec::with_capacity(local.hits.len() + l2.hits.len());
    combined.extend(local.hits);
    for h in l2.hits {
        if !local_url_hashes.contains_key(&h.doc_key_hash) {
            combined.push(h);
        }
    }

    combined.sort_by(|a, b| {
        let a_local = !is_l2_web_hit(a);
        let b_local = !is_l2_web_hit(b);
        b.score_q16
            .raw()
            .cmp(&a.score_q16.raw())
            .then_with(|| b_local.cmp(&a_local))
            .then_with(|| a.pack_id_hash.cmp(&b.pack_id_hash))
            .then_with(|| a.doc.get().local_doc_id.cmp(&b.doc.get().local_doc_id))
    });

    let pairs: Vec<(u64, bool)> = combined
        .iter()
        .map(|h| (h.doc_key_hash, !is_l2_web_hit(h)))
        .collect();
    let mut selected = vec![false; combined.len()];
    let _ = select_local_and_l2_slots_kernel(&pairs, cap_k, cap_url, true, &mut selected);

    let mut final_hits = Vec::with_capacity(cap_k);
    for (idx, h) in combined.into_iter().enumerate() {
        if selected[idx] {
            final_hits.push(h);
        }
    }

    SearchResponse {
        hits: final_hits,
        live_candidate_count: local
            .live_candidate_count
            .saturating_add(l2.live_candidate_count),
        has_identifiers: local.has_identifiers || l2.has_identifiers,
        should_fallback_to_l2: local.should_fallback_to_l2,
        timings: SearchTimings {
            stage1_us: local.timings.stage1_us.saturating_add(l2.timings.stage1_us),
            stage2_us: local.timings.stage2_us.saturating_add(l2.timings.stage2_us),
            stage3_us: local.timings.stage3_us.saturating_add(l2.timings.stage3_us),
            total_us: local.timings.total_us.saturating_add(l2.timings.total_us),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_mode_and_time_range_parsing_and_gate_semantics() {
        assert_eq!(L2Mode::parse("OFF"), Some(L2Mode::Off));
        assert_eq!(L2Mode::parse("auto"), Some(L2Mode::Auto));
        assert_eq!(L2Mode::parse("always"), Some(L2Mode::Always));
        assert_eq!(L2Mode::parse("bogus"), None);

        assert_eq!(L2TimeRange::parse("day"), Some(L2TimeRange::Day));
        assert_eq!(L2TimeRange::parse("pw"), Some(L2TimeRange::Week));
        assert_eq!(L2TimeRange::parse("month"), Some(L2TimeRange::Month));
        assert_eq!(L2TimeRange::parse("year"), Some(L2TimeRange::Year));
        assert_eq!(L2TimeRange::parse("any"), Some(L2TimeRange::Any));

        assert!(!should_dispatch_l2_kernel(
            L2Mode::Off,
            4,
            0,
            true,
            0,
            27_000,
            true
        ));
        assert!(!should_dispatch_l2_kernel(
            L2Mode::Auto,
            4,
            5,
            false,
            48_000,
            27_000,
            false
        ));
        assert!(should_dispatch_l2_kernel(
            L2Mode::Auto,
            4,
            5,
            false,
            20_000,
            27_000,
            false
        ));
        assert!(should_dispatch_l2_kernel(
            L2Mode::Auto,
            4,
            5,
            false,
            52_000,
            27_000,
            true
        ));
        assert!(is_local_top_stale(L2TimeRange::Week, 20_500, Some(20_490)));
        assert!(!is_local_top_stale(L2TimeRange::Week, 20_500, Some(20_495)));
    }

    #[test]
    fn rrf_consensus_fusion_canonicalization_and_local_provenance_priority() {
        let raw = vec![
            L2RawHit {
                provider_id: "wikipedia".to_owned(),
                provider_weight_q16: 65_536,
                rank_1based: 1,
                url: "HTTPS://EN.WIKIPEDIA.ORG:443/wiki/Reciprocal_rank_fusion#frag".to_owned(),
                title: "Reciprocal rank fusion".to_owned(),
                snippet: "Reciprocal rank fusion combines rankings from multiple IR systems."
                    .to_owned(),
                published_epoch_days: Some(20_500),
                domain_tag: "wiki".to_owned(),
            },
            L2RawHit {
                provider_id: "hn-algolia".to_owned(),
                provider_weight_q16: 65_536,
                rank_1based: 2,
                url: "https://en.wikipedia.org/wiki/Reciprocal_rank_fusion".to_owned(),
                title: "RRF on Wikipedia".to_owned(),
                snippet: "Consensus hit.".to_owned(),
                published_epoch_days: Some(20_499),
                domain_tag: "hn".to_owned(),
            },
            L2RawHit {
                provider_id: "crates-io".to_owned(),
                provider_weight_q16: 65_536,
                rank_1based: 1,
                url: "https://crates.io/crates/seark".to_owned(),
                title: "seark - crates.io".to_owned(),
                snippet: "Local-first hybrid search engine.".to_owned(),
                published_epoch_days: Some(20_500),
                domain_tag: "crates-io".to_owned(),
            },
            L2RawHit {
                provider_id: "bad".to_owned(),
                provider_weight_q16: 65_536,
                rank_1based: 1,
                url: "https://evil.example:8443/ssrf".to_owned(),
                title: "Bad port".to_owned(),
                snippet: "Should never pass canonicalization.".to_owned(),
                published_epoch_days: None,
                domain_tag: "bad".to_owned(),
            },
        ];

        let cfg = L2FusionConfig::default();
        let fused = fuse_l2_provider_hits(&raw, &cfg);
        assert_eq!(fused.len(), 2);
        assert_eq!(
            fused[0].canonical_url,
            "https://en.wikipedia.org/wiki/Reciprocal_rank_fusion"
        );
        assert_eq!(fused[0].provider_count, 2);
        assert!(fused[0].score_q16 > fused[1].score_q16);
        assert!(fused[0].score_q16.raw() <= DEFAULT_L2_TRUST_CAP_Q16);

        let mut reversed = raw.clone();
        reversed.reverse();
        let fused_rev = fuse_l2_provider_hits(&reversed, &cfg);
        assert_eq!(fused, fused_rev);

        let l2_resp = l2_fused_to_search_response(&fused, 12_345, false);
        assert_eq!(l2_resp.hits.len(), 2);
        assert!(is_l2_web_hit(&l2_resp.hits[0]));

        static BS: [u8; 8] = [0u8; 8];
        let ov = OverlayTombstones::new(
            0x9999,
            vec![PackGenLayer {
                gen_id: 0,
                num_docs: 4,
                pack_tombstones: Some(CheckedSlice::new(&BS)),
            }],
            None,
        )
        .unwrap();
        let local_doc = ov
            .admit(DocRef {
                gen_id: 0,
                local_doc_id: 0,
            })
            .unwrap();
        let local_url = "https://crates.io/crates/seark".to_owned();
        let local_hash = canonicalize_url_key_hash(&local_url);
        let local_resp = SearchResponse {
            hits: vec![SearchHit {
                pack_id_hash: 0x9999,
                doc: local_doc,
                doc_key_hash: local_hash,
                score_q16: ScoreQ16::new_clamped(40_000),
                dense_q16: ScoreQ16::new_clamped(40_000),
                sparse_q16: ScoreQ16::new_clamped(40_000),
                ident_q16: ScoreQ16::ZERO,
                fresh_q16: ScoreQ16::ONE,
                meta: DecodedDocMeta {
                    url: local_url,
                    anchor: String::new(),
                    title: "Verified Local seark Pack".to_owned(),
                    breadcrumb: "seark".to_owned(),
                    doc_type: "crate".to_owned(),
                    scope_tag: "seark".to_owned(),
                    scope_tag_id: 1,
                    updated_epoch_days: 20_500,
                    doc_key_hash: local_hash,
                },
                body: Some("Verified full_text body from signed .srk".to_owned()),
            }],
            live_candidate_count: 1,
            has_identifiers: false,
            should_fallback_to_l2: false,
            timings: SearchTimings::default(),
        };

        let merged = merge_local_and_l2_responses(local_resp, l2_resp, 5, 2);
        assert_eq!(merged.hits.len(), 2);
        let crates_hits: Vec<&SearchHit> = merged
            .hits
            .iter()
            .filter(|h| h.meta.url == "https://crates.io/crates/seark")
            .collect();
        assert_eq!(crates_hits.len(), 1);
        assert!(!is_l2_web_hit(crates_hits[0]));
        assert_eq!(crates_hits[0].meta.title, "Verified Local seark Pack");
    }
}

// ============================================================================
// Kani Formal Verification Harnesses — Proof Obligation P10 (L2 Gate, RRF & Merge)
// ============================================================================
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// P10a: Exhaustively proves strict offline/zero-telemetry gating when `L2Mode::Off` or
    /// zero providers are configured, and local-shield non-leakage when `L2Mode::Auto` has
    /// sufficient, fresh local L0/L1 confidence.
    #[kani::proof]
    fn prove_p10a_l2_dispatch_gate_strict_offline_and_confidence_soundness() {
        let mode_idx: u8 = kani::any();
        kani::assume(mode_idx < 3);
        let mode = match mode_idx {
            0 => L2Mode::Off,
            1 => L2Mode::Auto,
            _ => L2Mode::Always,
        };

        let tr_idx: u8 = kani::any();
        kani::assume(tr_idx < 5);
        let time_range = match tr_idx {
            0 => L2TimeRange::Any,
            1 => L2TimeRange::Day,
            2 => L2TimeRange::Week,
            3 => L2TimeRange::Month,
            _ => L2TimeRange::Year,
        };

        let providers: usize = kani::any();
        let local_cands: usize = kani::any();
        let local_fallback: bool = kani::any();
        let top1_q16: u32 = kani::any();
        let floor_q16: u32 = kani::any();
        let now_days: u16 = kani::any();
        let hit_days: Option<u16> = kani::any();

        let stale = is_local_top_stale(time_range, now_days, hit_days);
        if time_range == L2TimeRange::Any {
            assert!(!stale);
        }

        let dispatch = should_dispatch_l2_kernel(
            mode,
            providers,
            local_cands,
            local_fallback,
            top1_q16,
            floor_q16,
            stale,
        );

        if mode == L2Mode::Off || providers == 0 {
            assert!(!dispatch);
        }

        if mode == L2Mode::Auto
            && providers > 0
            && local_cands > 0
            && !local_fallback
            && top1_q16 >= floor_q16
            && !stale
        {
            assert!(!dispatch);
        }

        if mode == L2Mode::Always && providers > 0 {
            assert!(dispatch);
        }
    }

    /// P10b: Proves across the full 32-bit `[0, 65_536]^4` provider-term hypercube that
    /// `fuse_provider_terms_q16_kernel` and `apply_l2_trust_cap_q16` never overflow, stay bounded
    /// in `[0, 65_536]` and `<= trust_cap`, are strictly permutation-invariant (commutative),
    /// monotonically non-decreasing in every provider's score, and reward multi-provider consensus,
    /// while `rrf_rank_curve_q16` is monotonically non-increasing in rank.
    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_p10b_rrf_rank_curve_and_consensus_fusion_bounded_monotonic_commutative() {
        let r1: u8 = kani::any();
        let r2: u8 = kani::any();
        kani::assume(r1 >= 1 && r1 <= r2 && r2 <= 16);
        let c1 = rrf_rank_curve_q16(DEFAULT_L2_RRF_K, u32::from(r1));
        let c2 = rrf_rank_curve_q16(DEFAULT_L2_RRF_K, u32::from(r2));
        assert!(c1.raw() <= ScoreQ16::MAX_RAW);
        assert!(c1.raw() >= c2.raw());
        assert_eq!(rrf_rank_curve_q16(DEFAULT_L2_RRF_K, 0), ScoreQ16::ZERO);
        assert_eq!(rrf_rank_curve_q16(DEFAULT_L2_RRF_K, 1), ScoreQ16::ONE);

        let t0: u32 = kani::any();
        let t1: u32 = kani::any();
        let t2: u32 = kani::any();
        let t3: u32 = kani::any();
        let t0_boost: u32 = kani::any();
        kani::assume(t0 <= ScoreQ16::MAX_RAW);
        kani::assume(t1 <= ScoreQ16::MAX_RAW);
        kani::assume(t2 <= ScoreQ16::MAX_RAW);
        kani::assume(t3 <= ScoreQ16::MAX_RAW);
        kani::assume(t0_boost >= t0 && t0_boost <= ScoreQ16::MAX_RAW);

        let f_abcd = fuse_provider_terms_q16_kernel(&[t0, t1, t2, t3]);
        let f_cadb = fuse_provider_terms_q16_kernel(&[t2, t0, t3, t1]);
        let f_boost = fuse_provider_terms_q16_kernel(&[t0_boost, t1, t2, t3]);

        assert!(f_abcd <= ScoreQ16::MAX_RAW);
        assert_eq!(f_abcd, f_cadb);
        assert!(f_boost >= f_abcd);

        let single = fuse_provider_terms_q16_kernel(&[t0]);
        let pair = fuse_provider_terms_q16_kernel(&[t0, t1]);
        assert!(pair >= single);
        if t0 >= 4 && t1 >= 4 {
            assert!(pair > single);
        }

        let capped_default = apply_l2_trust_cap_q16(f_abcd, DEFAULT_L2_TRUST_CAP_Q16);
        assert!(capped_default.raw() <= DEFAULT_L2_TRUST_CAP_Q16);
        let capped_full = apply_l2_trust_cap_q16(f_abcd, ScoreQ16::MAX_RAW);
        assert_eq!(capped_full.raw(), f_abcd);
    }

    /// P10c: Proves across all 64-bit canonical URL hash collisions between verified local hits
    /// and external L2 hits that `select_local_and_l2_slots_kernel` never exceeds `top_k`,
    /// never exceeds `max_per_url`, and never admits an untrusted L2 duplicate for a URL
    /// already backed by verified local L0/L1 provenance.
    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_p10c_local_supersedes_l2_dedup_conservation_kernel() {
        let keys: [u64; 4] = kani::any();
        let locals: [bool; 4] = kani::any();
        let top_k: usize = kani::any();
        let max_per_url: usize = kani::any();
        kani::assume(top_k <= 4 && max_per_url <= 4);

        let cands = [
            (keys[0], locals[0]),
            (keys[1], locals[1]),
            (keys[2], locals[2]),
            (keys[3], locals[3]),
        ];
        let mut sel = [false; 4];
        let count = select_local_and_l2_slots_kernel(&cands, top_k, max_per_url, true, &mut sel);

        assert!(count <= top_k);
        if top_k == 0 || max_per_url == 0 {
            assert_eq!(count, 0);
        }

        let mut actual_sel = 0usize;
        let mut i = 0usize;
        while i < 4 {
            if sel[i] {
                actual_sel += 1;
                if !locals[i] {
                    let mut j = 0usize;
                    while j < 4 {
                        assert!(!(locals[j] && keys[j] == keys[i]));
                        j += 1;
                    }
                }
                let mut same_url = 0usize;
                let mut m = 0usize;
                while m < 4 {
                    if sel[m] && keys[m] == keys[i] {
                        same_url += 1;
                    }
                    m += 1;
                }
                assert!(same_url <= max_per_url);
            }
            i += 1;
        }
        assert_eq!(actual_sel, count);
    }
}
