// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic token-budget context packer, low-confidence `0`-token passthrough gate,
//! per-session delivered-chunk deduplicator, and Kani Proof Obligation **P7** harnesses
//! (`#![forbid(unsafe_code)]`, `std`-only).

use crate::l1_engine::{SearchHit, SearchResponse};

/// Default Q0.16 confidence floor (`~0.412`) used when `passthrough` is enabled
/// without an explicit `min_score_q16`.
pub const DEFAULT_PASSTHROUGH_MIN_SCORE_Q16: u32 = 27_000;

/// Default bounded per-session ring capacity for `dedup_session` seen-chunk tracking.
pub const DEFAULT_SESSION_SEEN_DOCS_CAPACITY: usize = 512;

/// Estimates BPE (`cl100k_base` / `o200k_base`) token count deterministically without
/// external vocabulary files.
///
/// Monotonic with respect to byte prefix length: for any `0 <= a <= b <= bytes.len()`,
/// `estimate_tokens_bytes(&bytes[..a]) <= estimate_tokens_bytes(&bytes[..b])`.
#[inline]
#[must_use]
pub const fn estimate_tokens_bytes(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    // Every ASCII alnum/space byte contributes weight 4 (4/16 = 0.25 tok/byte = 4 bytes/tok);
    // ASCII punctuation/symbols contribute weight 8 (8/16 = 0.50 tok/byte = 2 bytes/tok);
    // UTF-8 leading non-ASCII bytes (0xC0..=0xFF) contribute weight 21 (21/16 = 1.3125 tok/char),
    // while UTF-8 continuation bytes (0x80..=0xBF) contribute 0 so multi-byte characters are
    // counted monotonically and ceiling division reduces to a 1-cycle `>> 4` shift (zero SAT blowup).
    let mut weight_sixteenths: usize = 0;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let w = if b < 0x80 {
            if b.is_ascii_alphanumeric() || b == b' ' {
                4
            } else {
                8
            }
        } else if (b & 0xC0) == 0x80 {
            // UTF-8 continuation byte.
            0
        } else {
            // Non-ASCII UTF-8 leading byte.
            21
        };
        weight_sixteenths = weight_sixteenths.saturating_add(w);
        i += 1;
    }
    let est = weight_sixteenths.saturating_add(15) >> 4;
    if est == 0 { 1 } else { est }
}

/// Estimates BPE token count for a UTF-8 string.
#[inline]
#[must_use]
pub const fn estimate_tokens(text: &str) -> usize {
    estimate_tokens_bytes(text.as_bytes())
}

/// Truncates `text` on a valid UTF-8 character boundary so that
/// `estimate_tokens(out) <= max_tokens` holds strictly.
#[must_use]
pub fn truncate_to_token_budget(text: &str, max_tokens: usize) -> (&str, usize) {
    if max_tokens == 0 || text.is_empty() {
        return ("", 0);
    }
    let full = estimate_tokens(text);
    if full <= max_tokens {
        return (text, full);
    }

    // Binary search over valid char boundary indices leveraging monotonicity of `estimate_tokens_bytes`.
    let bytes = text.as_bytes();
    let mut lo = 0usize;
    let mut hi = bytes.len();
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        // Snap `mid` down to a valid UTF-8 char boundary (`> lo` if possible).
        let mut boundary = mid;
        while boundary > lo && !text.is_char_boundary(boundary) {
            boundary -= 1;
        }
        if boundary == lo {
            // Advance past the current multi-byte char starting at `lo`.
            let mut next_b = lo + 1;
            while next_b < hi && !text.is_char_boundary(next_b) {
                next_b += 1;
            }
            if estimate_tokens_bytes(&bytes[..next_b]) <= max_tokens {
                lo = next_b;
            } else {
                break;
            }
            continue;
        }
        if estimate_tokens_bytes(&bytes[..boundary]) <= max_tokens {
            lo = boundary;
        } else {
            hi = boundary - 1;
            while hi > lo && !text.is_char_boundary(hi) {
                hi -= 1;
            }
        }
    }

    let slice = &text[..lo];
    (slice, estimate_tokens(slice))
}

/// Pure stack-verifiable slot budget allocator (Kani Proof Obligation **P7**).
///
/// Given `budget_tokens`, `passthrough_triggered`, and an array of `(header_tokens, max_body_tokens)`,
/// writes `(admitted, allocated_body_tokens)` into `out_allocs` and returns `total_used_tokens`.
///
/// Invariants proven by Kani P7:
/// 1. `passthrough_triggered == true` => returns `0` and every `out_allocs[i] == (false, 0)`.
/// 2. `total_used_tokens <= budget_tokens` without arithmetic overflow.
/// 3. For every admitted slot `i`, `header_tokens + allocated_body_tokens` was subtracted from
///    `budget_tokens` and `allocated_body_tokens <= max_body_tokens`.
pub fn plan_token_budget_slots(
    budget_tokens: usize,
    passthrough_triggered: bool,
    candidates: &[(usize, usize)],
    out_allocs: &mut [(bool, usize)],
) -> usize {
    let n = if candidates.len() < out_allocs.len() {
        candidates.len()
    } else {
        out_allocs.len()
    };
    let mut k = 0usize;
    while k < out_allocs.len() {
        out_allocs[k] = (false, 0);
        k += 1;
    }

    if passthrough_triggered || budget_tokens == 0 {
        return 0;
    }

    let mut used = 0usize;
    let mut i = 0usize;
    while i < n {
        let remaining = budget_tokens - used;
        let (hdr_toks, body_toks) = candidates[i];
        if hdr_toks == 0 && body_toks == 0 {
            i += 1;
            continue;
        }
        if hdr_toks <= remaining {
            let after_hdr = remaining - hdr_toks;
            let body_grant = if body_toks <= after_hdr {
                body_toks
            } else {
                after_hdr
            };
            // Only admit an item that wanted a body if at least 1 body token fits (or it had no body).
            if body_toks == 0 || body_grant > 0 {
                out_allocs[i] = (true, body_grant);
                used += hdr_toks + body_grant;
            }
        }
        i += 1;
    }
    used
}

/// Bounded ring buffer tracking `(pack_id_hash, gen_id, local_doc_id)` chunks already
/// delivered in an MCP session so subsequent turns can skip redundant body re-injection.
#[derive(Clone, Debug)]
pub struct SessionSeenDocs {
    capacity: usize,
    ring: Vec<(u64, u16, u32)>,
    cursor: usize,
}

impl Default for SessionSeenDocs {
    fn default() -> Self {
        Self::new(DEFAULT_SESSION_SEEN_DOCS_CAPACITY)
    }
}

impl SessionSeenDocs {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            ring: Vec::with_capacity(cap.min(64)),
            cursor: 0,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.ring.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    #[must_use]
    pub fn contains(&self, pack_id_hash: u64, gen_id: u16, local_doc_id: u32) -> bool {
        self.ring
            .iter()
            .any(|&(p, g, d)| p == pack_id_hash && g == gen_id && d == local_doc_id)
    }

    /// Records a delivered document key in the bounded ring. Returns `true` if newly inserted,
    /// `false` if it was already present in this session.
    pub fn mark_delivered(&mut self, pack_id_hash: u64, gen_id: u16, local_doc_id: u32) -> bool {
        if self.contains(pack_id_hash, gen_id, local_doc_id) {
            return false;
        }
        let item = (pack_id_hash, gen_id, local_doc_id);
        if self.ring.len() < self.capacity {
            self.ring.push(item);
        } else {
            self.ring[self.cursor] = item;
            self.cursor = (self.cursor + 1) % self.capacity;
        }
        true
    }
}

/// Configuration for [`pack_search_hits`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BudgetPackConfig {
    /// Optional strict token ceiling across `packed_context` and hit snippets.
    pub budget_tokens: Option<usize>,
    /// If `true`, returns `0` tokens and `0` hits when L1 confidence falls below floor.
    pub passthrough: bool,
    /// Optional explicit Q0.16 score floor (`0..=65536`).
    pub min_score_q16: Option<u32>,
    /// If `true`, omits body text for chunks already delivered earlier in `seen_docs`.
    pub dedup_session: bool,
}

/// Budget-packed representation of an admitted search hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedSearchHit {
    pub hit: SearchHit,
    pub trimmed_body: Option<String>,
    pub already_seen_in_session: bool,
    pub allocated_tokens: usize,
}

/// Result of applying [`pack_search_hits`] to an L1 [`SearchResponse`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetPackOutcome {
    pub passthrough_triggered: bool,
    pub packed_tokens: usize,
    pub skipped_seen_docs: usize,
    pub packed_context: String,
    pub hits: Vec<PackedSearchHit>,
}

/// Evaluates whether low-confidence passthrough should suppress noisy injection.
#[inline]
#[must_use]
pub fn should_trigger_passthrough(
    resp: &SearchResponse,
    passthrough: bool,
    min_score_q16: Option<u32>,
) -> bool {
    let Some(top) = resp.hits.first() else {
        return passthrough || min_score_q16.is_some();
    };
    if let Some(floor) = min_score_q16
        && top.score_q16.raw() < floor
    {
        return true;
    }
    if passthrough {
        let floor = min_score_q16.unwrap_or(DEFAULT_PASSTHROUGH_MIN_SCORE_Q16);
        if resp.should_fallback_to_l2 || top.score_q16.raw() < floor {
            return true;
        }
    }
    false
}

/// Packs L1 [`SearchResponse`] hits within an optional strict token budget, enforcing
/// P7 budget bounds, optional low-confidence `0`-token passthrough, and per-session
/// seen-chunk delta deduplication.
pub fn pack_search_hits(
    resp: &SearchResponse,
    cfg: &BudgetPackConfig,
    mut seen_docs: Option<&mut SessionSeenDocs>,
) -> BudgetPackOutcome {
    let min_floor = cfg.min_score_q16;
    let passthrough_triggered = should_trigger_passthrough(resp, cfg.passthrough, min_floor);
    if passthrough_triggered {
        return BudgetPackOutcome {
            passthrough_triggered: true,
            packed_tokens: 0,
            skipped_seen_docs: 0,
            packed_context: String::new(),
            hits: Vec::new(),
        };
    }

    let filtered: Vec<&SearchHit> = resp
        .hits
        .iter()
        .filter(|h| min_floor.is_none_or(|f| h.score_q16.raw() >= f))
        .collect();

    let mut headers: Vec<String> = Vec::with_capacity(filtered.len());
    let mut candidate_costs: Vec<(usize, usize)> = Vec::with_capacity(filtered.len());
    let mut already_seen_flags: Vec<bool> = Vec::with_capacity(filtered.len());
    let mut skipped_seen_docs = 0usize;

    for (idx, h) in filtered.iter().enumerate() {
        let dref = h.doc.get();
        let was_seen = cfg.dedup_session
            && seen_docs
                .as_deref()
                .is_some_and(|s| s.contains(h.pack_id_hash, dref.gen_id, dref.local_doc_id));
        if was_seen {
            skipped_seen_docs += 1;
        }
        already_seen_flags.push(was_seen);

        let full_url = if h.meta.anchor.is_empty() {
            h.meta.url.clone()
        } else {
            format!("{}#{}", h.meta.url, h.meta.anchor)
        };
        let hdr_line = if was_seen {
            format!("[{}] {} ({full_url}) [seen]\n", idx + 1, h.meta.title)
        } else {
            format!("[{}] {} ({full_url})\n", idx + 1, h.meta.title)
        };
        let hdr_toks = estimate_tokens(&hdr_line);
        let body_toks = if was_seen {
            0
        } else {
            h.body.as_deref().map_or(0, |b| estimate_tokens(b) + 1)
        };
        headers.push(hdr_line);
        candidate_costs.push((hdr_toks, body_toks));
    }

    let effective_budget = cfg.budget_tokens.unwrap_or(usize::MAX / 4);
    let mut allocs = vec![(false, 0usize); filtered.len()];
    let _planned = plan_token_budget_slots(effective_budget, false, &candidate_costs, &mut allocs);

    let mut packed_context = String::new();
    let mut out_hits = Vec::with_capacity(filtered.len());
    let mut running_tokens = 0usize;

    for (idx, h) in filtered.iter().enumerate() {
        let (admitted, body_grant) = allocs[idx];
        if !admitted {
            continue;
        }
        let hdr = &headers[idx];
        let hdr_toks = candidate_costs[idx].0;
        let rem_for_item = effective_budget.saturating_sub(running_tokens);
        if hdr_toks > rem_for_item {
            break;
        }
        packed_context.push_str(hdr);
        let mut item_toks = hdr_toks;

        let trimmed_body = if already_seen_flags[idx] {
            None
        } else if let Some(ref raw_body) = h.body {
            let body_cap = body_grant.min(rem_for_item - hdr_toks).saturating_sub(1);
            if cfg.budget_tokens.is_none() {
                packed_context.push_str(raw_body);
                packed_context.push('\n');
                item_toks += estimate_tokens(raw_body) + 1;
                Some(raw_body.clone())
            } else if body_cap > 0 {
                let (sliced, s_toks) = truncate_to_token_budget(raw_body, body_cap);
                if !sliced.is_empty() {
                    packed_context.push_str(sliced);
                    packed_context.push('\n');
                    item_toks += s_toks + 1;
                }
                Some(sliced.to_owned())
            } else {
                None
            }
        } else {
            None
        };

        if !already_seen_flags[idx]
            && let Some(ref mut s) = seen_docs
        {
            let dref = h.doc.get();
            s.mark_delivered(h.pack_id_hash, dref.gen_id, dref.local_doc_id);
        }

        running_tokens = running_tokens.saturating_add(item_toks);
        out_hits.push(PackedSearchHit {
            hit: (*h).clone(),
            trimmed_body,
            already_seen_in_session: already_seen_flags[idx],
            allocated_tokens: item_toks,
        });
    }

    // Final exact verification cap on `packed_context` so `estimate_tokens(&packed_context) <= budget`
    // holds even across line-join boundaries.
    if let Some(b) = cfg.budget_tokens
        && estimate_tokens(&packed_context) > b
    {
        let (trimmed, _) = truncate_to_token_budget(&packed_context, b);
        packed_context = trimmed.to_owned();
    }
    let packed_tokens = estimate_tokens(&packed_context);

    BudgetPackOutcome {
        passthrough_triggered: false,
        packed_tokens,
        skipped_seen_docs,
        packed_context,
        hits: out_hits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::ScoreQ16;
    use crate::l1_engine::SearchTimings;
    use crate::section_codec::DecodedDocMeta;
    use crate::tombstone::{DocRef, OverlayTombstones, PackGenLayer};

    fn dummy_hit(doc_id: u32, score: u32, title: &str, body: &str) -> SearchHit {
        static BS: [u8; 64] = [0u8; 64];
        let ov = OverlayTombstones::new(
            1,
            vec![PackGenLayer {
                gen_id: 0,
                num_docs: 16,
                pack_tombstones: Some(crate::checked_slice::CheckedSlice::new(&BS)),
            }],
            None,
        )
        .unwrap();
        let live = ov
            .admit(DocRef {
                gen_id: 0,
                local_doc_id: doc_id,
            })
            .unwrap();
        SearchHit {
            pack_id_hash: 0x1234,
            doc: live,
            doc_key_hash: u64::from(doc_id),
            score_q16: ScoreQ16::new_clamped(score),
            dense_q16: ScoreQ16::new_clamped(score),
            sparse_q16: ScoreQ16::new_clamped(score),
            ident_q16: ScoreQ16::ZERO,
            fresh_q16: ScoreQ16::ONE,
            meta: DecodedDocMeta {
                url: format!("https://doc.rust-lang.org/std/item{doc_id}.html"),
                anchor: "method.test".to_owned(),
                title: title.to_owned(),
                breadcrumb: "std".to_owned(),
                doc_type: "method".to_owned(),
                scope_tag: "rust-std".to_owned(),
                scope_tag_id: 1,
                updated_epoch_days: 20_500,
                doc_key_hash: u64::from(doc_id),
            },
            body: Some(body.to_owned()),
        }
    }

    #[test]
    fn strict_token_budget_passthrough_and_session_dedup() {
        let low_resp = SearchResponse {
            hits: vec![dummy_hit(0, 9_000, "noise", "irrelevant text")],
            live_candidate_count: 1,
            has_identifiers: false,
            should_fallback_to_l2: true,
            timings: SearchTimings::default(),
        };
        let pt = pack_search_hits(
            &low_resp,
            &BudgetPackConfig {
                budget_tokens: Some(128),
                passthrough: true,
                min_score_q16: None,
                dedup_session: false,
            },
            None,
        );
        assert!(pt.passthrough_triggered);
        assert_eq!(pt.packed_tokens, 0);
        assert!(pt.packed_context.is_empty());
        assert!(pt.hits.is_empty());

        let long_body = "pub fn retain<F>(&mut self, f: F) where F: FnMut(&T) -> bool — Retains only elements matching predicate in place. ".repeat(12);
        let good_resp = SearchResponse {
            hits: vec![
                dummy_hit(1, 52_000, "std::vec::Vec::retain", &long_body),
                dummy_hit(2, 44_000, "std::vec::Vec::retain_mut", &long_body),
            ],
            live_candidate_count: 2,
            has_identifiers: true,
            should_fallback_to_l2: false,
            timings: SearchTimings::default(),
        };

        let mut seen = SessionSeenDocs::new(16);
        let turn1 = pack_search_hits(
            &good_resp,
            &BudgetPackConfig {
                budget_tokens: Some(90),
                passthrough: true,
                min_score_q16: None,
                dedup_session: true,
            },
            Some(&mut seen),
        );
        assert!(!turn1.passthrough_triggered);
        assert!(turn1.packed_tokens <= 90, "got {}", turn1.packed_tokens);
        assert_eq!(turn1.skipped_seen_docs, 0);
        assert!(!turn1.hits.is_empty());

        // Turn 2 with identical query: previously delivered chunk body is suppressed!
        let turn2 = pack_search_hits(
            &good_resp,
            &BudgetPackConfig {
                budget_tokens: Some(90),
                passthrough: true,
                min_score_q16: None,
                dedup_session: true,
            },
            Some(&mut seen),
        );
        assert!(turn2.skipped_seen_docs >= 1);
        assert!(turn2.hits[0].already_seen_in_session);
        assert!(turn2.hits[0].trimmed_body.is_none());
        assert!(turn2.packed_tokens <= 90);
    }

    #[test]
    fn utf8_japanese_truncation_never_splits_codepoints_or_exceeds_budget() {
        let ja = "ベクタのキャパシティを再確保せずに要素をリテインする pub fn retain(&mut self)";
        for budget in 0..=40 {
            let (s, toks) = truncate_to_token_budget(ja, budget);
            assert!(toks <= budget, "budget={budget}, toks={toks}, s={s}");
        }
    }
}

// ============================================================================
// Kani Formal Verification Harnesses — Proof Obligation P7 (Token Budget & Passthrough)
// ============================================================================
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(5)]
    fn prove_p7_budget_slot_planner_never_exceeds_budget_or_overflows() {
        let budget: usize = kani::any();
        kani::assume(budget <= 1_000_000);
        let passthrough: bool = kani::any();

        let h0: usize = kani::any();
        let b0: usize = kani::any();
        let h1: usize = kani::any();
        let b1: usize = kani::any();
        let h2: usize = kani::any();
        let b2: usize = kani::any();
        kani::assume(h0 <= 500_000 && b0 <= 500_000);
        kani::assume(h1 <= 500_000 && b1 <= 500_000);
        kani::assume(h2 <= 500_000 && b2 <= 500_000);

        let cands = [(h0, b0), (h1, b1), (h2, b2)];
        let mut allocs = [(false, 0usize); 3];
        let used = plan_token_budget_slots(budget, passthrough, &cands, &mut allocs);

        assert!(used <= budget);
        if passthrough || budget == 0 {
            assert_eq!(used, 0);
            assert!(!allocs[0].0 && !allocs[1].0 && !allocs[2].0);
        } else {
            let mut sum = 0usize;
            let mut idx = 0usize;
            while idx < 3 {
                if allocs[idx].0 {
                    assert!(allocs[idx].1 <= cands[idx].1);
                    sum += cands[idx].0 + allocs[idx].1;
                } else {
                    assert_eq!(allocs[idx].1, 0);
                }
                idx += 1;
            }
            assert_eq!(sum, used);
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_p7_token_estimator_prefix_monotonicity() {
        let buf: [u8; 4] = kani::any();
        let a: usize = kani::any();
        let b: usize = kani::any();
        kani::assume(a <= b && b <= 4);

        let ea = estimate_tokens_bytes(&buf[..a]);
        let eb = estimate_tokens_bytes(&buf[..b]);
        assert!(ea <= eb);
        if a == 0 {
            assert_eq!(ea, 0);
        }
    }
}
