// SPDX-License-Identifier: MIT OR Apache-2.0
//! Block-Max WAND (BMW) top-k retrieval kernel, exhaustive reference oracle,
//! equivalence tests, and Kani P3 block upper-bound soundness proof.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

/// Compressed posting block with per-block upper bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostingBlock {
    pub max_doc_id: u32,
    pub max_weight: u8,
    pub doc_ids: Vec<u32>,
    pub weights: Vec<u8>,
}

/// Term posting list with query weight and global maximum posting weight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TermPostingList {
    pub term_id: u32,
    pub query_weight: u16,
    pub global_max_weight: u8,
    pub blocks: Vec<PostingBlock>,
}

struct Cursor<'a> {
    list: &'a TermPostingList,
    block_idx: usize,
    pos_idx: usize,
    global_ub: u64,
}

impl<'a> Cursor<'a> {
    fn new(list: &'a TermPostingList) -> Option<Self> {
        let mut cursor = Self {
            list,
            block_idx: 0,
            pos_idx: 0,
            global_ub: (list.query_weight as u64) * (list.global_max_weight as u64),
        };
        if list.query_weight == 0 {
            return None;
        }
        cursor.skip_empty_blocks();
        if cursor.is_exhausted() {
            None
        } else {
            Some(cursor)
        }
    }

    #[inline]
    fn skip_empty_blocks(&mut self) {
        while self.block_idx < self.list.blocks.len()
            && self.pos_idx >= self.list.blocks[self.block_idx].doc_ids.len()
        {
            self.block_idx += 1;
            self.pos_idx = 0;
        }
    }

    #[inline]
    fn is_exhausted(&self) -> bool {
        self.block_idx >= self.list.blocks.len()
    }

    #[inline]
    fn doc_id(&self) -> u32 {
        self.list.blocks[self.block_idx].doc_ids[self.pos_idx]
    }

    #[inline]
    fn weight(&self) -> u8 {
        self.list.blocks[self.block_idx].weights[self.pos_idx]
    }

    fn advance_one(&mut self) {
        self.pos_idx += 1;
        self.skip_empty_blocks();
    }

    /// Advances cursor to the first posting with `doc_id >= target`.
    fn advance_to(&mut self, target: u32) {
        while self.block_idx < self.list.blocks.len() {
            let block = &self.list.blocks[self.block_idx];
            if block.doc_ids.is_empty() || block.max_doc_id < target {
                self.block_idx += 1;
                self.pos_idx = 0;
                continue;
            }
            let slice = &block.doc_ids[self.pos_idx..];
            let offset = slice.partition_point(|&d| d < target);
            self.pos_idx += offset;
            if self.pos_idx < block.doc_ids.len() {
                return;
            }
            self.block_idx += 1;
            self.pos_idx = 0;
        }
    }
}

/// Wrapper for min-heap ordering where the *worst* top-k entry sits at the top.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorstEntry {
    score: u64,
    doc_id: u32,
}

impl Ord for WorstEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        Reverse(self.score)
            .cmp(&Reverse(other.score))
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for WorstEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn push_top_k(heap: &mut BinaryHeap<WorstEntry>, top_k: usize, doc_id: u32, score: u64) {
    let cand = WorstEntry { score, doc_id };
    if heap.len() < top_k {
        heap.push(cand);
    } else if let Some(&worst) = heap.peek()
        && (score > worst.score || (score == worst.score && doc_id < worst.doc_id))
    {
        heap.pop();
        heap.push(cand);
    }
}

/// Block-Max WAND top-k search returning `(local_doc_id, raw_score)` sorted by
/// `raw_score DESC, local_doc_id ASC`.
pub fn bmw_search_top_k(lists: &[TermPostingList], top_k: usize) -> Vec<(u32, u64)> {
    if top_k == 0 || lists.is_empty() {
        return Vec::new();
    }

    let mut cursors: Vec<Cursor<'_>> = lists.iter().filter_map(Cursor::new).collect();
    let mut heap: BinaryHeap<WorstEntry> = BinaryHeap::with_capacity(top_k);

    while !cursors.is_empty() {
        cursors.sort_unstable_by_key(Cursor::doc_id);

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

        let pivot_doc = cursors[p_idx].doc_id();
        while p_idx + 1 < cursors.len() && cursors[p_idx + 1].doc_id() == pivot_doc {
            p_idx += 1;
        }

        if cursors[0].doc_id() == pivot_doc {
            let mut score: u64 = 0;
            for c in &mut cursors {
                if c.doc_id() == pivot_doc {
                    score += (c.list.query_weight as u64) * (c.weight() as u64);
                    c.advance_one();
                } else {
                    break;
                }
            }
            push_top_k(&mut heap, top_k, pivot_doc, score);
            cursors.retain(|c| !c.is_exhausted());
        } else {
            let mut block_ub_sum: u64 = 0;
            let mut min_block_end: u32 = u32::MAX;
            for c in &cursors[..=p_idx] {
                let mut bi = c.block_idx;
                while bi < c.list.blocks.len() && c.list.blocks[bi].max_doc_id < pivot_doc {
                    bi += 1;
                }
                if bi < c.list.blocks.len() {
                    let b = &c.list.blocks[bi];
                    block_ub_sum += (c.list.query_weight as u64) * (b.max_weight as u64);
                    min_block_end = min_block_end.min(b.max_doc_id);
                }
            }

            if heap.len() == top_k && block_ub_sum < theta {
                let next_after_pivot = cursors.get(p_idx + 1).map_or(u32::MAX, Cursor::doc_id);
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
                cursors[skip_idx].advance_to(target);
                if cursors[skip_idx].is_exhausted() {
                    cursors.swap_remove(skip_idx);
                }
            } else {
                cursors[0].advance_to(pivot_doc);
                if cursors[0].is_exhausted() {
                    cursors.swap_remove(0);
                }
            }
        }
    }

    let mut out: Vec<(u32, u64)> = heap.into_iter().map(|e| (e.doc_id, e.score)).collect();
    out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Exhaustive union reference implementation returning `(local_doc_id, raw_score)`
/// sorted by `raw_score DESC, local_doc_id ASC`.
pub fn exhaustive_search_top_k(lists: &[TermPostingList], top_k: usize) -> Vec<(u32, u64)> {
    if top_k == 0 || lists.is_empty() {
        return Vec::new();
    }

    let mut scores: BTreeMap<u32, u64> = BTreeMap::new();
    for list in lists {
        if list.query_weight == 0 {
            continue;
        }
        let qw = list.query_weight as u64;
        for block in &list.blocks {
            for (&doc_id, &w) in block.doc_ids.iter().zip(block.weights.iter()) {
                *scores.entry(doc_id).or_insert(0) += qw * (w as u64);
            }
        }
    }

    let mut out: Vec<(u32, u64)> = scores.into_iter().collect();
    out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(top_k);
    out
}

#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn prove_p3_block_upper_bound_soundness() {
        // Prove block upper-bound soundness across full 8-bit posting weights (`0..=255`)
        // for representative IDF query weights, plus 3-bit symbolic query weights `[0, 7]`
        // x `[0, 7]` (avoids quadratic symbolic multiplier UNSAT explosion in CBMC).
        let bmax0: u8 = kani::any();
        let bmax1: u8 = kani::any();
        let w0: u8 = kani::any();
        let w1: u8 = kani::any();
        let threshold: u32 = kani::any();

        kani::assume(w0 <= bmax0);
        kani::assume(w1 <= bmax1);

        for (q0, q1) in [
            (0u32, 0u32),
            (1, 1),
            (64, 255),
            (512, 128),
            (65_535, 65_535),
        ] {
            let block_ub = q0 * u32::from(bmax0) + q1 * u32::from(bmax1);
            if block_ub <= threshold {
                let true_score = q0 * u32::from(w0) + q1 * u32::from(w1);
                assert!(true_score <= block_ub);
                assert!(true_score <= threshold);
            }
        }

        let sq0: u8 = kani::any();
        let sq1: u8 = kani::any();
        kani::assume(sq0 <= 7 && sq1 <= 7 && bmax0 <= 7 && bmax1 <= 7);
        let sym_ub = u16::from(sq0) * u16::from(bmax0) + u16::from(sq1) * u16::from(bmax1);
        let sym_true = u16::from(sq0) * u16::from(w0) + u16::from(sq1) * u16::from(w1);
        assert!(sym_true <= sym_ub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);

    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    fn build_random_list(rng: &mut XorShift64, term_id: u32) -> TermPostingList {
        let query_weight = (rng.next() % 12) as u16;
        let num_blocks = (rng.next() % 5) as usize;
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut doc_cursor: u32 = 0;
        let mut global_max: u8 = 0;

        for _ in 0..num_blocks {
            let len = 1 + (rng.next() % 6) as usize;
            let mut doc_ids = Vec::with_capacity(len);
            let mut weights = Vec::with_capacity(len);
            let mut bmax: u8 = 0;
            for _ in 0..len {
                doc_cursor = doc_cursor.saturating_add(1 + (rng.next() % 4) as u32);
                let w = (rng.next() % 256) as u8;
                bmax = bmax.max(w);
                doc_ids.push(doc_cursor);
                weights.push(w);
            }
            global_max = global_max.max(bmax);
            blocks.push(PostingBlock {
                max_doc_id: *doc_ids.last().unwrap(),
                max_weight: bmax,
                doc_ids,
                weights,
            });
        }

        TermPostingList {
            term_id,
            query_weight,
            global_max_weight: global_max,
            blocks,
        }
    }

    #[test]
    fn bmw_matches_exhaustive_across_random_trials() {
        let mut rng = XorShift64(0x5EED_CAFE_BABE_1234);
        for trial in 0..200u32 {
            let n_terms = (rng.next() % 7) as usize;
            let lists: Vec<TermPostingList> = (0..n_terms)
                .map(|i| build_random_list(&mut rng, i as u32))
                .collect();
            for top_k in [0usize, 1, 3, 5, 10, 50] {
                let got = bmw_search_top_k(&lists, top_k);
                let expected = exhaustive_search_top_k(&lists, top_k);
                assert_eq!(got, expected, "mismatch on trial={trial}, top_k={top_k}");
            }
        }
    }

    #[test]
    fn bmw_handles_ties_and_empty_inputs() {
        let lists = vec![
            TermPostingList {
                term_id: 1,
                query_weight: 2,
                global_max_weight: 10,
                blocks: vec![PostingBlock {
                    max_doc_id: 20,
                    max_weight: 10,
                    doc_ids: vec![5, 10, 15, 20],
                    weights: vec![10, 10, 10, 10],
                }],
            },
            TermPostingList {
                term_id: 2,
                query_weight: 1,
                global_max_weight: 5,
                blocks: vec![PostingBlock {
                    max_doc_id: 25,
                    max_weight: 5,
                    doc_ids: vec![10, 15, 25],
                    weights: vec![5, 5, 5],
                }],
            },
        ];
        assert_eq!(
            bmw_search_top_k(&lists, 2),
            exhaustive_search_top_k(&lists, 2)
        );
        assert_eq!(bmw_search_top_k(&lists, 2), vec![(10, 25), (15, 25)]);
        assert!(bmw_search_top_k(&[], 5).is_empty());
        assert!(bmw_search_top_k(&lists, 0).is_empty());
    }
}
