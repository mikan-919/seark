// SPDX-License-Identifier: MIT OR Apache-2.0
//! Q0.16 fixed-point score fusion, freshness decay, L2 fallback predicate,
//! Stage 3 zero-decompression URL deduplication, and Kani P4 proofs.

use std::collections::HashMap;

use crate::tombstone::LiveDocRef;

/// Default maximum number of results kept per canonical URL (`doc_key_hash`).
pub const DEFAULT_MAX_PER_URL: usize = 2;

/// Q0.16 fixed-point score in `[0, 65_536]` representing `[0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScoreQ16(u32);

impl ScoreQ16 {
    pub const ZERO: Self = Self(0);
    pub const MAX_RAW: u32 = 65_536;
    pub const ONE: Self = Self(65_536);

    #[inline]
    pub const fn new_clamped(v: u32) -> Self {
        if v > Self::MAX_RAW {
            Self(Self::MAX_RAW)
        } else {
            Self(v)
        }
    }

    #[inline]
    pub const fn try_new(v: u32) -> Option<Self> {
        if v <= Self::MAX_RAW {
            Some(Self(v))
        } else {
            None
        }
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Normalized Q0.16 fusion weights satisfying `alpha + beta + gamma + delta == 65_536`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusionWeightsQ16 {
    alpha: u32,
    beta: u32,
    gamma: u32,
    delta: u32,
}

impl FusionWeightsQ16 {
    /// Pure Impact-BM25F/BM25+ lexical query weights: 0.00 dense, 1.00 sparse, 0.00 ident, 0.00 fresh.
    pub const BM25_ONLY: Self = Self {
        alpha: 0,
        beta: 65_536,
        gamma: 0,
        delta: 0,
    };

    /// Natural-language query weights: 0.250 dense, 0.700 Impact-BM25F+, 0.000 ident, 0.050 fresh.
    pub const NATURAL_QUERY: Self = Self {
        alpha: 16_384,
        beta: 45_875,
        gamma: 0,
        delta: 3_277,
    };

    /// Identifier-bearing query weights: 0.100 dense, 0.450 Impact-BM25F+, 0.400 ident, 0.050 fresh.
    pub const IDENT_QUERY: Self = Self {
        alpha: 6_554,
        beta: 29_491,
        gamma: 26_214,
        delta: 3_277,
    };

    #[inline]
    pub const fn try_new(alpha: u32, beta: u32, gamma: u32, delta: u32) -> Option<Self> {
        let sum = (alpha as u64) + (beta as u64) + (gamma as u64) + (delta as u64);
        if sum == ScoreQ16::MAX_RAW as u64 {
            Some(Self {
                alpha,
                beta,
                gamma,
                delta,
            })
        } else {
            None
        }
    }

    #[inline]
    pub const fn select(has_identifiers: bool) -> Self {
        if has_identifiers {
            Self::IDENT_QUERY
        } else {
            Self::NATURAL_QUERY
        }
    }

    #[inline]
    pub const fn alpha(self) -> u32 {
        self.alpha
    }

    #[inline]
    pub const fn beta(self) -> u32 {
        self.beta
    }

    #[inline]
    pub const fn gamma(self) -> u32 {
        self.gamma
    }

    #[inline]
    pub const fn delta(self) -> u32 {
        self.delta
    }
}

/// Fuses four Q0.16 scores using normalized Q0.16 weights (`u64` inner product `>> 16`).
#[inline]
pub const fn fuse_scores_q16(
    w: FusionWeightsQ16,
    s_dense: ScoreQ16,
    s_sp: ScoreQ16,
    s_id: ScoreQ16,
    s_fresh: ScoreQ16,
) -> ScoreQ16 {
    let acc: u64 = (w.alpha as u64) * (s_dense.raw() as u64)
        + (w.beta as u64) * (s_sp.raw() as u64)
        + (w.gamma as u64) * (s_id.raw() as u64)
        + (w.delta as u64) * (s_fresh.raw() as u64);
    ScoreQ16::new_clamped((acc >> 16) as u32)
}

/// Normalizes a raw sparse dot product against a theoretical maximum into Q0.16.
#[inline]
pub const fn normalize_sparse_q16(raw_dot: u64, theoretical_max: u64) -> ScoreQ16 {
    if theoretical_max == 0 {
        return if raw_dot == 0 {
            ScoreQ16::ZERO
        } else {
            ScoreQ16::ONE
        };
    }
    if raw_dot >= theoretical_max {
        return ScoreQ16::ONE;
    }
    if theoretical_max <= (u64::MAX >> 16) {
        return ScoreQ16(((raw_dot << 16) / theoretical_max) as u32);
    }
    let scaled = ((raw_dot as u128) * (ScoreQ16::MAX_RAW as u128)) / (theoretical_max as u128);
    ScoreQ16::new_clamped(scaled as u32)
}

/// Computes freshness score in Q0.16 with optional preferred-scope saturation.
///
/// If `preferred_scope_tag_id == Some(tag)` with `tag != 0` and
/// `doc_scope_tag_id == tag`, returns `ScoreQ16::ONE`.
/// Otherwise decays linearly by 64 Q0.16 units per elapsed day.
#[inline]
pub const fn freshness_score_q16(
    updated_epoch_days: u16,
    now_epoch_days: u16,
    doc_scope_tag_id: u16,
    preferred_scope_tag_id: Option<u16>,
) -> ScoreQ16 {
    if let Some(tag) = preferred_scope_tag_id
        && tag != 0
        && doc_scope_tag_id == tag
    {
        return ScoreQ16::ONE;
    }
    let delta_days = now_epoch_days.saturating_sub(updated_epoch_days) as u32;
    let raw_decay = delta_days.saturating_mul(64);
    let decay = if raw_decay > ScoreQ16::MAX_RAW {
        ScoreQ16::MAX_RAW
    } else {
        raw_decay
    };
    ScoreQ16(ScoreQ16::MAX_RAW - decay)
}

/// Hard and preferred scope tag filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScopeFilter {
    pub hard_scope_tag_id: Option<u16>,
    pub preferred_scope_tag_id: Option<u16>,
}

impl ScopeFilter {
    #[inline]
    pub const fn matches_hard(self, doc_scope_tag_id: u16) -> bool {
        match self.hard_scope_tag_id {
            Some(required) => doc_scope_tag_id == required,
            None => true,
        }
    }
}

/// Section 4.2 L2 fallback predicate.
#[inline]
pub const fn should_fallback_to_l2(
    live_candidate_count: usize,
    top1_dense: ScoreQ16,
    top1_sparse: ScoreQ16,
    top1_ident: ScoreQ16,
) -> bool {
    live_candidate_count == 0
        || (top1_dense.raw() < 22_938 && top1_sparse.raw() < 16_384 && top1_ident.raw() < 32_768)
}

/// Scored candidate for Stage 3 zero-decompression ranking & deduplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScoredCandidate {
    pub pack_id_hash: u64,
    pub doc: LiveDocRef,
    pub doc_key_hash: u64,
    pub scope_tag_id: u16,
    pub score_q16: ScoreQ16,
    pub dense_q16: ScoreQ16,
    pub sparse_q16: ScoreQ16,
    pub ident_q16: ScoreQ16,
    pub fresh_q16: ScoreQ16,
    /// Exact 64-bit Impact-BM25F+ dot product used to break Q0.16 quantization ties cleanly.
    pub sparse_raw: u64,
}

/// Sorts deterministically by `score_q16` DESC, then `sparse_raw` DESC, then
/// `(pack_id_hash, gen_id, local_doc_id)` ASC, keeps at most `max_per_url`
/// occurrences per `doc_key_hash`, and truncates to `top_k`.
pub fn dedup_top_k_by_url(
    mut candidates: Vec<ScoredCandidate>,
    top_k: usize,
    max_per_url: usize,
) -> Vec<ScoredCandidate> {
    if top_k == 0 || max_per_url == 0 || candidates.is_empty() {
        return Vec::new();
    }

    candidates.sort_by(|a, b| {
        let da = a.doc.get();
        let db = b.doc.get();
        b.score_q16
            .cmp(&a.score_q16)
            .then_with(|| b.sparse_raw.cmp(&a.sparse_raw))
            .then_with(|| {
                (a.pack_id_hash, da.gen_id, da.local_doc_id).cmp(&(
                    b.pack_id_hash,
                    db.gen_id,
                    db.local_doc_id,
                ))
            })
    });

    let mut counts: HashMap<u64, usize> = HashMap::new();
    let mut out = Vec::with_capacity(top_k.min(candidates.len()));

    for cand in candidates {
        let count = counts.entry(cand.doc_key_hash).or_insert(0);
        if *count < max_per_url {
            *count += 1;
            out.push(cand);
            if out.len() == top_k {
                break;
            }
        }
    }

    out
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn prove_p4_score_fusion_bounded() {
        // 1) Exact 32-bit x constant multiplication proof over full [0, 65_536]^4 for both
        //    canonical Q0.16 weight profiles (`NATURAL_QUERY` and `IDENT_QUERY`).
        //    Constant multipliers translate to shift-adders in CBMC (zero multiplier SAT blowup!).
        let d: u32 = kani::any();
        let sp: u32 = kani::any();
        let id: u32 = kani::any();
        let fr: u32 = kani::any();
        kani::assume(d <= ScoreQ16::MAX_RAW);
        kani::assume(sp <= ScoreQ16::MAX_RAW);
        kani::assume(id <= ScoreQ16::MAX_RAW);
        kani::assume(fr <= ScoreQ16::MAX_RAW);

        for w in [
            FusionWeightsQ16::BM25_ONLY,
            FusionWeightsQ16::NATURAL_QUERY,
            FusionWeightsQ16::IDENT_QUERY,
        ] {
            let out = fuse_scores_q16(
                w,
                ScoreQ16::new_clamped(d),
                ScoreQ16::new_clamped(sp),
                ScoreQ16::new_clamped(id),
                ScoreQ16::new_clamped(fr),
            );
            assert!(out.raw() <= ScoreQ16::MAX_RAW);
        }

        // 2) Symbolic weight x symbolic score proof on 4-bit dyadic grid (`k * 4096`, `0..=16`)
        //    covering both boundary endpoints `0` and `65_536` (`16 * 4096 = 65_536`).
        let a4: u8 = kani::any();
        let b4: u8 = kani::any();
        let c4: u8 = kani::any();
        let d4: u8 = kani::any();
        let sd4: u8 = kani::any();
        let ssp4: u8 = kani::any();
        let sid4: u8 = kani::any();
        let sfr4: u8 = kani::any();
        kani::assume(a4 <= 16 && b4 <= 16 && c4 <= 16 && d4 <= 16);
        kani::assume(sd4 <= 16 && ssp4 <= 16 && sid4 <= 16 && sfr4 <= 16);
        if let Some(w_sym) = FusionWeightsQ16::try_new(
            u32::from(a4) << 12,
            u32::from(b4) << 12,
            u32::from(c4) << 12,
            u32::from(d4) << 12,
        ) {
            let out = fuse_scores_q16(
                w_sym,
                ScoreQ16::new_clamped(u32::from(sd4) << 12),
                ScoreQ16::new_clamped(u32::from(ssp4) << 12),
                ScoreQ16::new_clamped(u32::from(sid4) << 12),
                ScoreQ16::new_clamped(u32::from(sfr4) << 12),
            );
            assert!(out.raw() <= ScoreQ16::MAX_RAW);
        }
    }

    #[kani::proof]
    fn prove_p4_freshness_and_sparse_norm_bounded() {
        let updated: u16 = kani::any();
        let now: u16 = kani::any();
        let doc_tag: u16 = kani::any();
        let pref_tag: Option<u16> = kani::any();
        let fresh = freshness_score_q16(updated, now, doc_tag, pref_tag);
        assert!(fresh.raw() <= ScoreQ16::MAX_RAW);

        // 5-bit symbolic operands `[0, 31]` keep restoring-division CNF tiny while exercising
        // zero-denominator, saturation (`raw >= max`), and interior fractional branches.
        let raw_dot: u8 = kani::any();
        let max_dot: u8 = kani::any();
        kani::assume(raw_dot <= 31 && max_dot <= 31);
        let sparse = normalize_sparse_q16(u64::from(raw_dot), u64::from(max_dot));
        assert!(sparse.raw() <= ScoreQ16::MAX_RAW);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tombstone::DocRef;

    fn make_cand(
        pack: u64,
        gen_id: u16,
        local_doc_id: u32,
        url_hash: u64,
        score: u32,
    ) -> ScoredCandidate {
        ScoredCandidate {
            pack_id_hash: pack,
            doc: LiveDocRef::from_unchecked_for_test(DocRef {
                gen_id,
                local_doc_id,
            }),
            doc_key_hash: url_hash,
            scope_tag_id: 0,
            score_q16: ScoreQ16::new_clamped(score),
            dense_q16: ScoreQ16::ZERO,
            sparse_q16: ScoreQ16::ZERO,
            ident_q16: ScoreQ16::ZERO,
            fresh_q16: ScoreQ16::ZERO,
            sparse_raw: 0,
        }
    }

    #[test]
    fn weights_sum_to_one() {
        assert_eq!(
            FusionWeightsQ16::BM25_ONLY.alpha()
                + FusionWeightsQ16::BM25_ONLY.beta()
                + FusionWeightsQ16::BM25_ONLY.gamma()
                + FusionWeightsQ16::BM25_ONLY.delta(),
            ScoreQ16::MAX_RAW
        );
        assert_eq!(
            FusionWeightsQ16::NATURAL_QUERY.alpha()
                + FusionWeightsQ16::NATURAL_QUERY.beta()
                + FusionWeightsQ16::NATURAL_QUERY.gamma()
                + FusionWeightsQ16::NATURAL_QUERY.delta(),
            ScoreQ16::MAX_RAW
        );
        assert_eq!(
            FusionWeightsQ16::IDENT_QUERY.alpha()
                + FusionWeightsQ16::IDENT_QUERY.beta()
                + FusionWeightsQ16::IDENT_QUERY.gamma()
                + FusionWeightsQ16::IDENT_QUERY.delta(),
            ScoreQ16::MAX_RAW
        );
        assert!(FusionWeightsQ16::try_new(1, 2, 3, 4).is_none());
        assert_eq!(
            FusionWeightsQ16::select(true),
            FusionWeightsQ16::IDENT_QUERY
        );
        assert_eq!(
            FusionWeightsQ16::select(false),
            FusionWeightsQ16::NATURAL_QUERY
        );
    }

    #[test]
    fn fuse_extremes() {
        let w = FusionWeightsQ16::NATURAL_QUERY;
        assert_eq!(
            fuse_scores_q16(
                w,
                ScoreQ16::ZERO,
                ScoreQ16::ZERO,
                ScoreQ16::ZERO,
                ScoreQ16::ZERO
            ),
            ScoreQ16::ZERO
        );
        assert_eq!(
            fuse_scores_q16(
                w,
                ScoreQ16::ONE,
                ScoreQ16::ONE,
                ScoreQ16::ONE,
                ScoreQ16::ONE
            ),
            ScoreQ16::ONE
        );
    }

    #[test]
    fn sparse_norm_and_freshness() {
        assert_eq!(normalize_sparse_q16(0, 0), ScoreQ16::ZERO);
        assert_eq!(normalize_sparse_q16(10, 0), ScoreQ16::ONE);
        assert_eq!(normalize_sparse_q16(50, 100), ScoreQ16(32_768));
        assert_eq!(normalize_sparse_q16(200, 100), ScoreQ16::ONE);

        // Preferred scope saturates to ONE even when very stale.
        assert_eq!(freshness_score_q16(0, 10_000, 7, Some(7)), ScoreQ16::ONE);
        // Tag 0 never saturates.
        assert_eq!(
            freshness_score_q16(0, 10, 0, Some(0)),
            ScoreQ16(65_536 - 640)
        );
        // Clamp decay at 1024 days.
        assert_eq!(freshness_score_q16(0, 2000, 1, None), ScoreQ16::ZERO);
        // Future updated_epoch_days saturates delta to 0.
        assert_eq!(freshness_score_q16(100, 90, 1, None), ScoreQ16::ONE);
    }

    #[test]
    fn scope_filter_and_fallback() {
        let sf = ScopeFilter {
            hard_scope_tag_id: Some(42),
            preferred_scope_tag_id: None,
        };
        assert!(sf.matches_hard(42));
        assert!(!sf.matches_hard(7));
        assert!(ScopeFilter::default().matches_hard(99));

        assert!(should_fallback_to_l2(
            0,
            ScoreQ16::ONE,
            ScoreQ16::ONE,
            ScoreQ16::ONE
        ));
        assert!(should_fallback_to_l2(
            5,
            ScoreQ16(22_937),
            ScoreQ16(16_383),
            ScoreQ16(32_767)
        ));
        assert!(!should_fallback_to_l2(
            5,
            ScoreQ16(22_938),
            ScoreQ16(0),
            ScoreQ16(0)
        ));
    }

    #[test]
    fn dedup_deterministic_and_bounded() {
        let cands = vec![
            make_cand(2, 0, 1, 100, 50_000),
            make_cand(1, 0, 2, 100, 50_000),
            make_cand(1, 0, 1, 100, 50_000),
            make_cand(1, 0, 3, 200, 60_000),
            make_cand(1, 0, 4, 300, 40_000),
        ];
        let out = dedup_top_k_by_url(cands, 4, DEFAULT_MAX_PER_URL);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].doc_key_hash, 200);
        // Same score 50_000: ordered by (pack, gen_id, local_doc_id) ASC.
        assert_eq!(
            out[1].doc.get(),
            DocRef {
                gen_id: 0,
                local_doc_id: 1
            }
        );
        assert_eq!(
            out[2].doc.get(),
            DocRef {
                gen_id: 0,
                local_doc_id: 2
            }
        );
        // Third occurrence of URL hash 100 dropped; 300 kept.
        assert_eq!(out[3].doc_key_hash, 300);
    }
}
